import Metal

/// Produces the live path-traced preview image: it drives ``MetalPathTracerCoordinator`` (hardware
/// MetalRT or the compute fallback), applies the requested MetalFX temporal/spatial upscaler, and blits
/// the result into the drawable target. Extracted from `MetalRenderer.renderPathTracerPreview` so the
/// renderer facade no longer holds the ray-traced-image production inline (it keeps only drawable
/// acquisition, the editor-chrome composite, and present). Behavior-preserving.
@MainActor
final class MetalPathTracerPreviewDriver {
    private let coordinator: MetalPathTracerCoordinator
    private let temporalUpscaler: MetalTemporalUpscaler
    private let spatialUpscaler: MetalSpatialUpscaler

    init(
        coordinator: MetalPathTracerCoordinator,
        temporalUpscaler: MetalTemporalUpscaler,
        spatialUpscaler: MetalSpatialUpscaler
    ) {
        self.coordinator = coordinator
        self.temporalUpscaler = temporalUpscaler
        self.spatialUpscaler = spatialUpscaler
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
    }

    /// Ray-traces `snapshot`, upscales, and blits the composited color into `targetTexture` using
    /// `downsamplePipeline`. Updates the path-tracer stats. Returns `false` only if the blit encoder
    /// could not be created (the caller then commits and bails, matching the prior inline behavior).
    func encode(
        snapshot: SceneRenderSnapshot,
        input: Input,
        downsamplePipeline: MTLRenderPipelineState,
        targetTexture: MTLTexture,
        resourceCache: MetalResourceCache,
        commandBuffer cmd: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Bool {
        stats.pathTracerRequestedUpscaler = input.pathTracerSettings.upscalerMode
        stats.pathTracerAppliedUpscaler = .native
        stats.pathTracerPresentationWidth = input.requestedWidth
        stats.pathTracerPresentationHeight = input.requestedHeight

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
                stats: &stats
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
                stats: &stats
            )
            if computeFrame != nil {
                stats.pathTracerResolvedBackend = .compute
            }
            gpuPreviewFrame = computeFrame
        }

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
           input.pathTracerSettings.upscalerMode == .temporal,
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
               jitterOffset: MetalRenderer.pathTracerJitterOffset(sampleIndex: Int(gpuPreviewFrame.jitterIndex)),
               motionVectorScale: SIMD2<Float>(1, 1),
               resetHistory: gpuPreviewFrame.resetHistory,
               depthReversed: false,
               mode: input.pathTracerSettings.upscalerMode,
               commandBuffer: cmd
        ) {
            // MetalFX denoised temporal: reproject history via the motion AOV + denoise + upscale. Camera
            // motion stays clean because the scaler reprojects instead of resetting to 1 spp.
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
            encoder.setRenderPipelineState(downsamplePipeline)
            encoder.setFragmentTexture(sourceTexture, index: 0)
            var uniforms = GPUDownsampleUniforms(
                sourceTexelSize: SIMD2<Float>(1 / Float(sourceWidth), 1 / Float(sourceHeight)),
                factor: 1
            )
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUDownsampleUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            stats.drawCallCount = 1
        } else {
            stats.drawCallCount = 0
        }
        encoder.endEncoding()
        return true
    }
}
