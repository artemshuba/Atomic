// atomic-feature: path_tracing.realtime_preview

import Metal

/// Produces the live path-traced preview image: it drives ``MetalPathTracerCoordinator`` (hardware
/// MetalRT or the compute fallback), applies the requested MetalFX temporal/spatial upscaler, and blits
/// the result into the drawable target. It also owns the PT-specific *chrome depth prelude*
/// (``encodeChromeDepthPrelude(...)``): PT does not render through the forward pass, so — unlike
/// raster — it gets neither a depth buffer nor the viewport grid "for free"; the driver rasterizes a
/// depth-only pre-pass into its own depth texture and draws the grid over the traced image. Extracted
/// from `MetalRenderer.renderPathTracerPreview` so the renderer facade no longer holds any PT-specific
/// encoding inline (it keeps only drawable acquisition, the shared editor-chrome composite, and
/// present). Behavior-preserving.
final class MetalPathTracerPreviewDriver {
    private let device: MTLDevice
    private let coordinator: MetalPathTracerCoordinator
    private let temporalUpscaler: MetalTemporalUpscaler
    private let temporalDenoisedUpscaler: MetalTemporalDenoisedUpscaler
    private let spatialUpscaler: MetalSpatialUpscaler
    private let forwardPass: MetalForwardRenderPass
    private let exposureHint: MetalTemporalExposure
    private var displayPipeline: MTLRenderPipelineState?
    /// Worker-owned mode snapshot. A mode transition invalidates both independent MetalFX histories
    /// before the next encode, avoiding stale reprojection when switching plain ↔ neural at one size.
    private var lastUpscalerMode: RendererUpscalerMode?
    /// Depth target for the chrome prelude, cached across frames and reallocated on drawable resize
    /// (moved from `MetalRenderer.pathTracerDepthTexture`).
    private var chromeDepthTexture: MTLTexture?

    init(
        device: MTLDevice,
        coordinator: MetalPathTracerCoordinator,
        temporalUpscaler: MetalTemporalUpscaler,
        temporalDenoisedUpscaler: MetalTemporalDenoisedUpscaler,
        spatialUpscaler: MetalSpatialUpscaler,
        forwardPass: MetalForwardRenderPass
    ) {
        self.device = device
        self.coordinator = coordinator
        self.temporalUpscaler = temporalUpscaler
        self.temporalDenoisedUpscaler = temporalDenoisedUpscaler
        self.spatialUpscaler = spatialUpscaler
        self.forwardPass = forwardPass
        self.exposureHint = MetalTemporalExposure(device: device)
    }

    func configureDisplay(library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        displayPipeline = try MetalPipelineFactory.makePathTracerDisplayPipelineState(
            device: device, library: library, colorPixelFormat: colorPixelFormat)
    }

    /// Called after CPU encoding drains. Submitted commands retain their immutable exposure hints.
    func resetPresentationResources() { exposureHint.reset() }

    /// Sub-pixel jitter offset the megakernel applied for `sampleIndex`, fed to the MetalFX temporal
    /// scaler so it can resolve sub-pixel detail. Mirrors `preview_pixel_jitter`/`preview_halton` in
    /// `PathTracerSampling.h` exactly (Halton base 2/3, centered on the pixel) — keep the two in sync.
    /// (Moved from `MetalRenderer` in the item-4 cleanup; the preview driver is its only render-path
    /// caller.)
    static func jitterOffset(sampleIndex: Int) -> SIMD2<Float> {
        guard sampleIndex > 0 else { return .zero }
        func halton(_ index: Int, _ base: Int) -> Float {
            var result: Float = 0
            var fraction = 1 / Float(base)
            var value = index
            while value > 0 {
                result += Float(value % base) * fraction
                value /= base
                fraction /= Float(base)
            }
            return result
        }
        return SIMD2<Float>(halton(sampleIndex, 2) - 0.5, halton(sampleIndex, 3) - 0.5)
    }

    /// Immutable per-frame inputs for the preview (snapshotted from the renderer's live settings).
    struct Input {
        var backend: RayTracingBackend
        var pathTracerSettings: RendererPathTracerSettings
        var exposure: Float
        var toneMappingMode: RendererToneMappingMode
        var requestedWidth: Int
        var requestedHeight: Int
        var frameSlot: Int
        var clearColor: MTLClearColor
        /// The host's environment cube, shown and gathered behind a procedural-sky or cubemap background.
        var environmentCube: MetalPathTracerPass.EnvironmentCube? = nil
    }

    /// Ray-traces `snapshot`, upscales, and blits the composited color into `targetTexture` using
    /// `downsamplePipeline`. Returns false when tracing produces no image or the final encoder is
    /// unavailable; clearing the target alone is never a successful traced frame.
    func encode(
        snapshot: SceneRenderSnapshot,
        input: Input,
        downsamplePipeline: MTLRenderPipelineState,
        targetTexture: MTLTexture,
        resourceCache: MetalResourceCache,
        commandBuffer cmd: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Bool {
        // `pathTracerSettings` is snapshotted on MainActor with the rest of Input. Apply it only
        // here, on the same serial render worker that reads the coordinator/pass below; applying it
        // synchronously in MetalRenderer's public setter races an in-flight worker encode. Resolve
        // device-level MetalFX availability before tracing so SVGF is not skipped when neither
        // temporal implementation can run.
        var passSettings = input.pathTracerSettings
        passSettings.upscalerMode = Self.passUpscalerMode(
            requested: input.pathTracerSettings.upscalerMode,
            neuralSupported: MetalTemporalDenoisedUpscaler.supportsDevice(device),
            plainTemporalSupported: MetalTemporalUpscaler.supportsDevice(device)
        )
        coordinator.setQualitySettings(passSettings)
        coordinator.setEnvironmentCube(input.environmentCube)
        resetTemporalHistoriesIfModeChanged(to: input.pathTracerSettings.upscalerMode)
        stats.pathTracerRequestedUpscaler = input.pathTracerSettings.upscalerMode
        stats.pathTracerAppliedUpscaler = .native
        stats.pathTracerPresentationWidth = input.requestedWidth
        stats.pathTracerPresentationHeight = input.requestedHeight

        let defersDisplayTransform = input.pathTracerSettings.upscalerMode.usesTemporalReconstruction
        let exposureTexture: MTLTexture?
        if defersDisplayTransform {
            guard displayPipeline != nil, let hint = exposureHint.texture(exposureEV: input.exposure) else { return false }
            exposureTexture = hint
        } else {
            exposureTexture = nil
        }

        let backend = input.backend
        let metalRTAccelerationFrame = coordinator.prepareMetalRTAccelerationIfNeeded(
            for: backend,
            snapshot: snapshot,
            commandBuffer: cmd,
            stats: &stats
        )
        var gpuPreviewFrame: MetalPathTracerFrame?
        if let metalRTAccelerationFrame {
            let metalRTFrame = coordinator.renderMetalRTFrame(
                snapshot: snapshot,
                requestedWidth: input.requestedWidth,
                requestedHeight: input.requestedHeight,
                exposure: input.exposure,
                toneMappingMode: input.toneMappingMode,
                frameSlot: input.frameSlot,
                commandBuffer: cmd,
                resourceCache: resourceCache,
                accelerationFrame: metalRTAccelerationFrame,
                stats: &stats,
                defersDisplayTransform: defersDisplayTransform
            )
            if metalRTFrame != nil {
                stats.pathTracerResolvedBackend = .hardware
            }
            gpuPreviewFrame = metalRTFrame
        }

        if gpuPreviewFrame == nil, coordinator.shouldUseComputeFallback(for: backend) {
            let computeFrame = coordinator.renderGPUFrame(
                snapshot: snapshot,
                requestedWidth: input.requestedWidth,
                requestedHeight: input.requestedHeight,
                exposure: input.exposure,
                toneMappingMode: input.toneMappingMode,
                frameSlot: input.frameSlot,
                commandBuffer: cmd,
                resourceCache: resourceCache,
                stats: &stats,
                defersDisplayTransform: defersDisplayTransform
            )
            if computeFrame != nil {
                stats.pathTracerResolvedBackend = .compute
            }
            gpuPreviewFrame = computeFrame
        }

        guard gpuPreviewFrame != nil else { return false }
        var sourceTexture: MTLTexture?
        var sourceWidth: Int
        var sourceHeight: Int
        if let gpuPreviewFrame {
            sourceTexture = gpuPreviewFrame.texture
            sourceWidth = gpuPreviewFrame.width
            sourceHeight = gpuPreviewFrame.height
        } else {
            sourceTexture = nil
            sourceWidth = 1
            sourceHeight = 1
        }

        if let texture = sourceTexture, let gpuPreviewFrame,
           input.pathTracerSettings.upscalerMode == .temporalDenoised,
           let motionAOV = gpuPreviewFrame.motionTexture,
           let depthAOV = gpuPreviewFrame.depthTexture,
           let diffuseAOV = gpuPreviewFrame.diffuseAlbedoTexture,
           let specularAOV = gpuPreviewFrame.specularAlbedoTexture,
           let roughnessAOV = gpuPreviewFrame.roughnessTexture,
           let upscaledFrame = temporalDenoisedUpscaler.encode(
               colorTexture: texture,
               depthTexture: depthAOV,
               motionTexture: motionAOV,
               normalTexture: gpuPreviewFrame.attributesTexture,
               diffuseAlbedoTexture: diffuseAOV,
               specularAlbedoTexture: specularAOV,
               roughnessTexture: roughnessAOV,
               sourceWidth: sourceWidth,
               sourceHeight: sourceHeight,
               outputWidth: input.requestedWidth,
               outputHeight: input.requestedHeight,
               jitterOffset: Self.jitterOffset(sampleIndex: Int(gpuPreviewFrame.jitterIndex)),
               motionVectorScale: SIMD2<Float>(1, 1),
               resetHistory: gpuPreviewFrame.resetHistory,
               depthReversed: false,
               worldToViewMatrix: snapshot.camera.viewMatrix.metalSIMD,
               viewToClipMatrix: snapshot.camera.projectionMatrix.metalSIMD,
               mode: input.pathTracerSettings.upscalerMode,
               commandBuffer: cmd,
               exposureTexture: exposureTexture
        ) {
            sourceTexture = upscaledFrame.texture
            sourceWidth = upscaledFrame.width
            sourceHeight = upscaledFrame.height
            stats.pathTracerAppliedUpscaler = .temporalDenoised
        } else if let texture = sourceTexture, let gpuPreviewFrame,
           input.pathTracerSettings.upscalerMode.usesTemporalReconstruction,
           let motionAOV = gpuPreviewFrame.motionTexture,
           let depthAOV = gpuPreviewFrame.depthTexture,
           let upscaledFrame = temporalUpscaler.encode(
               colorTexture: texture,
               depthTexture: depthAOV,
               motionTexture: motionAOV,
               sourceWidth: sourceWidth,
               sourceHeight: sourceHeight,
               outputWidth: input.requestedWidth,
               outputHeight: input.requestedHeight,
               jitterOffset: Self.jitterOffset(sampleIndex: Int(gpuPreviewFrame.jitterIndex)),
               motionVectorScale: SIMD2<Float>(1, 1),
               resetHistory: gpuPreviewFrame.resetHistory,
               depthReversed: false,
               mode: .temporal,
               commandBuffer: cmd,
               exposureTexture: exposureTexture
        ) {
            // Plain temporal is both a direct mode and the pre-encode fallback when the neural scaler is
            // unsupported, lacks an AOV, or cannot be created. Applied stats make that fallback visible.
            sourceTexture = upscaledFrame.texture
            sourceWidth = upscaledFrame.width
            sourceHeight = upscaledFrame.height
            stats.pathTracerAppliedUpscaler = .temporal
        } else if let texture = sourceTexture,
           let upscaledFrame = spatialUpscaler.encodeSpatialUpscale(
               sourceTexture: texture,
               sourceWidth: sourceWidth,
               sourceHeight: sourceHeight,
               outputWidth: input.requestedWidth,
               outputHeight: input.requestedHeight,
               mode: input.pathTracerSettings.upscalerMode,
               commandBuffer: cmd
        ) {
            sourceTexture = upscaledFrame.texture
            sourceWidth = upscaledFrame.width
            sourceHeight = upscaledFrame.height
            stats.pathTracerAppliedUpscaler = input.pathTracerSettings.upscalerMode
        }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = targetTexture
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = input.clearColor

        guard let encoder = cmd.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }

        if let sourceTexture {
            encoder.setFragmentTexture(sourceTexture, index: 0)
            if defersDisplayTransform, let displayPipeline {
                encoder.setRenderPipelineState(displayPipeline)
                var display = SIMD4<Float>(input.exposure, Float(input.toneMappingMode.rawValue),
                    1 / Float(sourceWidth), 1 / Float(sourceHeight))
                encoder.setFragmentBytes(&display, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            } else {
                encoder.setRenderPipelineState(downsamplePipeline)
                var uniforms = GPUDownsampleUniforms(
                    sourceTexelSize: SIMD2<Float>(1 / Float(sourceWidth), 1 / Float(sourceHeight)), factor: 1)
                encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUDownsampleUniforms>.stride, index: 0)
            }
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            stats.drawCallCount = 1
        } else {
            stats.drawCallCount = 0
        }
        encoder.endEncoding()
        return true
    }

    private func resetTemporalHistoriesIfModeChanged(to mode: RendererUpscalerMode) {
        guard Self.shouldResetTemporalHistories(previous: lastUpscalerMode, next: mode) else { return }
        temporalUpscaler.reset()
        temporalDenoisedUpscaler.reset()
        lastUpscalerMode = mode
    }

    static func shouldResetTemporalHistories(
        previous: RendererUpscalerMode?,
        next: RendererUpscalerMode
    ) -> Bool {
        previous != next
    }

    /// Selects the reconstruction semantics used while tracing. The UI/request remains unchanged for
    /// stats and the encode/fallback chain, but the pass must not suppress its SVGF fallback when the
    /// device supports neither temporal MetalFX implementation.
    static func passUpscalerMode(
        requested: RendererUpscalerMode,
        neuralSupported: Bool,
        plainTemporalSupported: Bool
    ) -> RendererUpscalerMode {
        switch requested {
        case .temporalDenoised:
            if neuralSupported { return .temporalDenoised }
            return plainTemporalSupported ? .temporal : .native
        case .temporal:
            return plainTemporalSupported ? .temporal : .native
        case .native, .spatial:
            return requested
        }
    }

    /// The PT-specific chrome depth prelude (phase 2 of the old inline preview): rasterizes a
    /// depth-only pre-pass of the scene into the driver's cached depth texture — so editor chrome
    /// (grid, gizmos, selection) depth-tests against the same rasterized depth the raster path uses,
    /// instead of ray-hit-reconstructed depth (which z-fought the grid and wobbled per sample) — then
    /// draws the viewport grid over the already-blitted traced image. Returns the depth texture for
    /// the caller's shared `encodeEditorChrome` composite; nil for invalid size, a missing depth
    /// pipeline/target, or failure to encode required depth/grid work.
    ///
    /// Kept separate from ``encode(...)`` (not folded into one call) so the headless test seam
    /// (`renderPathTracerPreviewImageForTesting`) keeps exercising image production without chrome.
    /// `@MainActor` because `encodeDepthPrepass` still is — the chrome prelude runs on main until
    /// preview submission moves to the render worker (image production stays nonisolated).
    @MainActor
    func encodeChromeDepthPrelude(
        chromeSnapshot: RenderFrameSnapshot,
        frameUniforms: inout GPUFrameUniforms,
        viewportGrid: RendererViewportGridSettings?,
        depthOnlyPipeline: MTLRenderPipelineState?,
        depthOnlyCutoutPipeline: MTLRenderPipelineState? = nil,
        drawableTexture: MTLTexture,
        drawableSize: CGSize,
        frameSlot: Int,
        commandBuffer cmd: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> MTLTexture? {
        guard let depthTexture = updateChromeDepthTexture(to: drawableSize),
              let depthOnlyPipeline else { return nil }
        let depthDescriptor = MTLRenderPassDescriptor()
        depthDescriptor.depthAttachment.texture = depthTexture
        depthDescriptor.depthAttachment.loadAction = .clear
        depthDescriptor.depthAttachment.storeAction = .store
        depthDescriptor.depthAttachment.clearDepth = 1.0
        guard let depthEncoder = cmd.makeRenderCommandEncoder(descriptor: depthDescriptor) else { return nil }
        forwardPass.encodeDepthPrepass(
            snapshot: chromeSnapshot,
            frameUniforms: &frameUniforms,
            pipeline: depthOnlyPipeline,
            cutoutPipeline: depthOnlyCutoutPipeline,
            viewportSize: drawableSize,
            encoder: depthEncoder,
            stats: &stats,
            frameSlot: frameSlot
        )
        depthEncoder.endEncoding()

        // Only open the grid encoder when the grid will actually draw into it: this encoder loads and
        // stores both attachments, so a no-draw pass is pure overhead and ends without GPU work.
        if forwardPass.viewportGridOverlayWouldDraw(settings: viewportGrid, frameUniforms: frameUniforms) {
            let gridDescriptor = MTLRenderPassDescriptor()
            gridDescriptor.colorAttachments[0].texture = drawableTexture
            gridDescriptor.colorAttachments[0].loadAction = .load
            gridDescriptor.colorAttachments[0].storeAction = .store
            gridDescriptor.depthAttachment.texture = depthTexture
            gridDescriptor.depthAttachment.loadAction = .load
            gridDescriptor.depthAttachment.storeAction = .store
            if let gridEncoder = cmd.makeRenderCommandEncoder(descriptor: gridDescriptor) {
                // The editor ground grid is coplanar with floor meshes at y=0. A separate-pass depth
                // test cannot resolve coplanar surfaces, so apply a slope-scaled polygon offset that
                // pushes the grid behind coplanar geometry (the standard editor-grid technique). The
                // slope scale covers grazing angles toward the horizon, where the depth gradient — and
                // the z-fighting — is largest. Raster avoids this entirely by drawing the grid before
                // opaque geometry in one pass (painter's order), which the path-tracer composite
                // cannot reuse. Bias is tunable.
                gridEncoder.setDepthBias(8.0, slopeScale: 2.0, clamp: 0.0)
                forwardPass.drawViewportGridOverlayIfNeeded(
                    settings: viewportGrid,
                    frameUniforms: frameUniforms,
                    encoder: gridEncoder
                )
                gridEncoder.endEncoding()
            } else { return nil }
        }

        return depthTexture
    }

    @discardableResult
    private func updateChromeDepthTexture(to size: CGSize) -> MTLTexture? {
        guard size.width > 0, size.height > 0 else {
            chromeDepthTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0 else {
            chromeDepthTexture = nil
            return nil
        }
        guard chromeDepthTexture?.width != width || chromeDepthTexture?.height != height else {
            return chromeDepthTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget]
        chromeDepthTexture = device.makeTexture(descriptor: descriptor)
        return chromeDepthTexture
    }
}
