// atomic-feature: path_tracing.progressive_stills

import Foundation
import Metal
import QuartzCore

/// Isolated to ``RenderActor``: the still path tracer owns non-`Sendable` Metal resources and runs its
/// per-sample GPU submissions off the main thread, in step with the live preview's actor isolation.
@RenderActor
final class MetalPathTracerStillImageRenderer {
    private let device: MTLDevice
    private let queue: MTLCommandQueue

    init(device: MTLDevice, queue: MTLCommandQueue) {
        self.device = device
        self.queue = queue
    }

    func renderImage(
        snapshot: SceneRenderSnapshot,
        backend: RayTracingBackend,
        targetWidth: Int,
        targetHeight: Int,
        supersampleFactor: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        qualitySettings: RendererPathTracerSettings,
        library: MTLLibrary,
        resourceCache: MetalResourceCache,
        onSampleProgress: (@MainActor (PathTracerStillProgress) -> Bool)? = nil
    ) async -> RenderedImage? {
        guard let session = PathTracerStillSession(
            device: device,
            queue: queue,
            snapshot: snapshot,
            backend: backend,
            targetWidth: targetWidth,
            targetHeight: targetHeight,
            supersampleFactor: supersampleFactor,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            qualitySettings: qualitySettings,
            library: library,
            resourceCache: resourceCache
        ) else {
            return nil
        }

        // Progressive accumulation to the sampling budget — one sample per command buffer, the same
        // cadence the live preview uses (`MetalPathTracerPass` accumulates across submissions). The
        // still previously encoded exactly one sample and ignored the budget, which left
        // `.fixedSamples`/`.convergeTo` stills at 1 spp noise. The cap bounds `.timeBudget` runs.
        while session.wantsMoreSamples {
            switch session.accumulateSample() {
            case .accumulated:
                if let onSampleProgress,
                   await onSampleProgress(session.progress) == false {
                    // Caller cancelled between samples — yield the partial (current-accumulation)
                    // image, or nil if not even one sample landed.
                    return session.makeImage()
                }
            case .failed:
                return nil
            }
        }

        return session.makeImage()
    }
}

/// Beauty post-process for the path-traced still. Bundles the shared
/// raster post pass together with the resolved post uniforms so ``PathTracerStillSession`` can run the
/// same bloom + color-grade + vignette composite a raster still gets over the accumulated HDR frame,
/// before readback. Created only when a still opts into post processing (`nil` otherwise, keeping the
/// default still tone-map-only and byte-identical). The pass is a dedicated instance configured for the
/// `rgba16Float` accumulation format and owned by the render actor's session, so it never races the
/// renderer's live/raster post pass. Reuses ``MetalRasterPostProcessPass`` — no second post
/// implementation.
struct PathTracerStillPostProcess {
    /// A dedicated post pass configured for the still's `rgba16Float` accumulation target.
    let pass: MetalRasterPostProcessPass
    /// Bloom + color-grade + vignette controls, packed from the renderer's live `bloom`/`colorGrading`
    /// settings. AO is disabled (a still has no raster depth) and the deferred view transform is off
    /// (the accumulation is already tone-mapped).
    let uniforms: GPURasterPostUniforms
    /// Whether the renderer's bloom uses the multi-pass mip chain (else the inline fixed kernel).
    let usesMipChain: Bool
}

/// Resumable per-sample path-tracer still render. Owns the pass, acceleration structure, and
/// accumulation state so a caller can drive one sample at a time — yielding the run loop between
/// samples without any new threading in the engine (the GPU wait stays per-sample, exactly the cadence
/// the one-shot `renderImage` loop uses). Accumulation semantics (seeds, order, convergence clock,
/// hardware→compute fallback, 4096 safety cap) are identical to the one-shot path.
///
/// Isolated to ``RenderActor``: its stored `MetalPathTracerPass`/acceleration state is non-`Sendable`,
/// and the per-sample GPU submissions run off the main thread. The caller drives it with `await`.
@RenderActor
final class PathTracerStillSession {
    /// Result of accumulating one sample.
    enum SampleOutcome {
        /// A sample landed; ``progress`` and the accumulation image advanced.
        case accumulated
        /// The GPU submission failed; the session cannot continue.
        case failed
    }

    private(set) var failure: RenderFailure?
    private let completionPolicy: MetalCommandCompletionPolicy

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let snapshot: SceneRenderSnapshot
    private let renderWidth: Int
    private let renderHeight: Int
    private let targetWidth: Int
    private let targetHeight: Int
    private let factor: Int
    private let exposure: Float
    private let toneMappingMode: RendererToneMappingMode
    private let qualitySettings: RendererPathTracerSettings
    private let resourceCache: MetalResourceCache
    private let pass: MetalPathTracerPass
    /// Beauty post-process, or `nil` for a tone-map-only still (the default). When set,
    /// ``makeImage()`` runs the shared raster post composite over the accumulated HDR frame.
    private let postProcess: PathTracerStillPostProcess?
    /// Lazily-allocated `rgba16Float` composite target for the post pass, reused across `makeImage()`
    /// calls (a progressive still reads back its partial image repeatedly).
    private var postProcessTarget: MTLTexture?

    private let builder: MetalRTAccelerationStructureBuilder?
    private var usesHardware: Bool
    private var accelerationFrame: MetalRTAccelerationStructureFrame?

    private var stats = RendererStats()
    private var frame: MetalPathTracerFrame?
    private var convergenceStartedAt: CFTimeInterval?
    private static let safetySampleCap = 4096

    init?(
        device: MTLDevice,
        queue: MTLCommandQueue,
        snapshot: SceneRenderSnapshot,
        backend: RayTracingBackend,
        targetWidth: Int,
        targetHeight: Int,
        supersampleFactor: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        qualitySettings: RendererPathTracerSettings,
        library: MTLLibrary,
        resourceCache: MetalResourceCache,
        postProcess: PathTracerStillPostProcess? = nil,
        environmentCube: MetalPathTracerPass.EnvironmentCube? = nil,
        completionPolicy: MetalCommandCompletionPolicy = .init()
    ) {
        let factor = max(1, min(supersampleFactor, 4))
        let renderWidth = max(1, targetWidth) * factor
        let renderHeight = max(1, targetHeight) * factor

        // A still traces whole samples with every light, whatever the live preview's pacing and light
        // sampling: it is timed by its sample count, not by the display.
        var stillSettings = qualitySettings
        stillSettings.frameBudgetMilliseconds = nil
        stillSettings.reducesResolutionWhileMoving = false
        stillSettings.analyticLightSampling = .everyLight
        let pass = MetalPathTracerPass(
            device: device,
            maximumDimension: max(renderWidth, renderHeight),
            frameSlotCount: 1,
            qualitySettings: stillSettings,
            buildsMaterialTextureAtlasSynchronously: true,
            keepsResolveDenoiseAfterEarlySamples: true
        )
        do {
            try pass.configure(library: library)
        } catch {
            return nil
        }
        pass.setEnvironmentCube(environmentCube)

        self.device = device
        self.queue = queue
        self.snapshot = snapshot
        self.renderWidth = renderWidth
        self.renderHeight = renderHeight
        self.targetWidth = max(1, targetWidth)
        self.targetHeight = max(1, targetHeight)
        self.factor = factor
        self.exposure = exposure
        self.toneMappingMode = toneMappingMode
        self.qualitySettings = qualitySettings
        self.resourceCache = resourceCache
        self.pass = pass
        self.postProcess = postProcess
        self.completionPolicy = completionPolicy

        // Hardware MetalRT when the backend allows it and the device supports it; the acceleration
        // structure is built once (first submission) and reused for every sample. A hardware refusal
        // before the first accumulated sample falls back to the compute kernel, matching the live
        // preview's backend resolution.
        self.builder = backend == .compute ? nil : MetalRTAccelerationStructureBuilder(device: device)
        self.usesHardware = builder?.isSupported == true
    }

    /// Samples accumulated so far.
    var sampleCount: Int { stats.pathTracerSampleCount }

    /// Progress after the most recent sample.
    var progress: PathTracerStillProgress {
        let target: Int?
        switch qualitySettings.samplingBudget {
        case .timeBudget:
            target = nil
        case let .fixedSamples(samples):
            target = max(1, samples)
        case let .convergeTo(samples):
            target = max(1, samples)
        }
        return PathTracerStillProgress(sampleCount: stats.pathTracerSampleCount, targetSamples: target)
    }

    /// Whether the sampling budget still wants another sample (and the safety cap is not reached).
    var wantsMoreSamples: Bool {
        guard failure == nil, stats.pathTracerSampleCount < Self.safetySampleCap else { return false }
        guard stats.pathTracerSampleCount >= 1 else { return true }
        // Convergence clock elapsed since the first sample landed, mirroring the live path's
        // `pathTracerConvergenceStartedAt` semantics for `.timeBudget`.
        let elapsedMilliseconds = convergenceStartedAt.map { (CACurrentMediaTime() - $0) * 1000 }
        return qualitySettings.samplingBudget.wantsMoreSamples(
            sampleCount: stats.pathTracerSampleCount,
            convergenceElapsedMilliseconds: elapsedMilliseconds
        )
    }

    /// Accumulates one path-tracer sample into the shared texture (one command buffer, one GPU wait).
    func accumulateSample() -> SampleOutcome {
        guard failure == nil else { return .failed }
        guard !Task.isCancelled else {
            reject(RenderFailure(stage: "path tracer still cancellation", message: "Render task was cancelled."))
            return .failed
        }
        var accumulated = false
        defer {
            if !accumulated, failure == nil {
                reject(RenderFailure(stage: "path tracer still sample", message: "Required pipeline, resource or encoder was unavailable."))
            }
        }
        guard let commandBuffer = queue.makeCommandBuffer() else {
            return .failed
        }
        if usesHardware, accelerationFrame == nil {
            accelerationFrame = builder?.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer)
            if accelerationFrame == nil {
                usesHardware = false
            }
        }
        let rendered: MetalPathTracerFrame?
        if usesHardware, let accelerationFrame {
            rendered = pass.renderMetalRT(
                snapshot: snapshot,
                requestedWidth: renderWidth,
                requestedHeight: renderHeight,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                accelerationFrame: accelerationFrame,
                stats: &stats
            )
        } else {
            rendered = pass.render(
                snapshot: snapshot,
                requestedWidth: renderWidth,
                requestedHeight: renderHeight,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                stats: &stats
            )
        }
        guard let rendered else {
            if usesHardware, frame == nil {
                // Hardware refused before any sample accumulated — drop the uncommitted buffer and
                // retry on the compute kernel.
                usesHardware = false
                accelerationFrame = nil
                let outcome = accumulateSample()
                accumulated = outcome == .accumulated
                return outcome
            }
            return .failed
        }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let cause = completionPolicy.failure(for: commandBuffer, stage: "path tracer still sample") {
            reject(cause)
            return .failed
        }
        guard !Task.isCancelled else {
            reject(RenderFailure(stage: "path tracer still cancellation", message: "Render task was cancelled."))
            return .failed
        }
        frame = rendered
        accumulated = true
        if convergenceStartedAt == nil {
            convergenceStartedAt = CACurrentMediaTime()
        }
        return .accumulated
    }

    /// Reads back the current accumulation and produces the display image, or `nil` if no sample
    /// landed yet (or readback failed). Safe to call after any number of accumulated samples.
    ///
    /// When the still opted into post processing, the accumulated HDR frame is first run
    /// through the shared raster post composite (bloom on emissives + color grade + vignette) on this
    /// same command buffer, and the composited result is read back instead of the raw tone-mapped
    /// accumulation. The frame is already tone-mapped (display-referred `[0,1]`) by the integrator —
    /// exactly like a raster still's scene color — so the composite runs with no deferred view
    /// transform, giving a PT still the same beauty a raster still gets. Post off (the default) reads
    /// the tone-mapped accumulation straight back, byte-identical to a still without post processing.
    func makeImage() -> RenderedImage? {
        guard failure == nil else { return nil }
        guard !Task.isCancelled else {
            reject(RenderFailure(stage: "path tracer still cancellation", message: "Render task was cancelled."))
            return nil
        }
        guard let frame else { return nil }
        var producedImage = false
        defer {
            if !producedImage, failure == nil {
                reject(RenderFailure(stage: "path tracer still readback", message: "Required post-process or readback resource/encoder was unavailable."))
            }
        }
        guard let commandBuffer = queue.makeCommandBuffer() else { return nil }

        let resolveTexture: MTLTexture
        if let postProcess {
            guard let postTarget = postProcessTargetTexture(width: frame.width, height: frame.height) else {
                return nil
            }
            let bloomTexture = postProcess.usesMipChain
                ? postProcess.pass.encodeBloomMipChain(
                    sceneColorTexture: frame.texture,
                    weightedOITTargets: nil,
                    drawableSize: CGSize(width: frame.width, height: frame.height),
                    postUniforms: postProcess.uniforms,
                    commandBuffer: commandBuffer)
                : nil
            // No OIT targets and no raster depth: the composite samples inert placeholders (empty OIT,
            // 1x1 depth), so the transparent compose and SSAO are no-ops — only bloom/grade/vignette apply.
            guard postProcess.pass.render(
                sceneColorTexture: frame.texture,
                drawableTexture: postTarget,
                depthTexture: nil,
                bloomTexture: bloomTexture,
                postUniforms: postProcess.uniforms,
                commandBuffer: commandBuffer
            ) else {
                return nil
            }
            resolveTexture = postTarget
        } else {
            resolveTexture = frame.texture
        }

        guard let readbackBuffer = MetalPathTracerStillImageRenderer.makeReadbackBuffer(for: resolveTexture, device: device) else {
            return nil
        }
        guard encodeReadback(from: resolveTexture, into: readbackBuffer, commandBuffer: commandBuffer) else { return nil }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let cause = completionPolicy.failure(for: commandBuffer, stage: "path tracer still readback") {
            reject(cause)
            return nil
        }
        guard !Task.isCancelled else {
            reject(RenderFailure(stage: "path tracer still cancellation", message: "Render task was cancelled."))
            return nil
        }

        let supersampled = MetalPathTracerStillImageRenderer.readRGBA16FloatImage(
            from: readbackBuffer,
            width: frame.width,
            height: frame.height
        )
        producedImage = true
        guard factor > 1 else {
            return supersampled
        }
        return MetalPathTracerStillImageRenderer.downsampleRGBA8(
            supersampled, width: targetWidth, height: targetHeight, factor: factor
        )
    }

    /// Lazily allocates (and reuses) the `rgba16Float` composite target for the beauty post pass. Sized
    /// to the accumulation (supersampled) resolution; the CPU downsample in ``makeImage()`` handles the
    /// final target size afterward, exactly as it does for the tone-map-only path.
    private func postProcessTargetTexture(width: Int, height: Int) -> MTLTexture? {
        if let postProcessTarget,
           postProcessTarget.width == width,
           postProcessTarget.height == height {
            return postProcessTarget
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        postProcessTarget = device.makeTexture(descriptor: descriptor)
        return postProcessTarget
    }

    private func reject(_ cause: RenderFailure) {
        failure = cause
        frame = nil
        stats.pathTracerSampleCount = 0
        pass.reset()
        builder?.reset()
        accelerationFrame = nil
    }

    private func encodeReadback(from texture: MTLTexture, into buffer: MTLBuffer, commandBuffer: MTLCommandBuffer) -> Bool {
        let bytesPerRow = texture.width * 4 * MemoryLayout<Half>.stride
        guard let blitEncoder = commandBuffer.makeBlitCommandEncoder() else { return false }
        blitEncoder.copy(
            from: texture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
            to: buffer,
            destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: bytesPerRow * texture.height
        )
        blitEncoder.endEncoding()
        return true
    }
}

extension MetalPathTracerStillImageRenderer {
    static func makeReadbackBuffer(for texture: MTLTexture, device: MTLDevice) -> MTLBuffer? {
        guard texture.pixelFormat == .rgba16Float else {
            return nil
        }
        let bytesPerRow = texture.width * 4 * MemoryLayout<Half>.stride
        return device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared)
    }

    static func readRGBA16FloatImage(from buffer: MTLBuffer, width: Int, height: Int) -> RenderedImage {
        let pixelCount = width * height
        let components = buffer.contents().bindMemory(to: Half.self, capacity: pixelCount * 4)
        var pixels = [UInt8](repeating: 255, count: pixelCount * 4)
        for index in 0..<pixelCount {
            let source = index * 4
            let target = index * 4
            pixels[target] = encodeSRGB(Float(components[source]))
            pixels[target + 1] = encodeSRGB(Float(components[source + 1]))
            pixels[target + 2] = encodeSRGB(Float(components[source + 2]))
            pixels[target + 3] = UInt8(min(max((Float(components[source + 3]) * 255).rounded(), 0), 255))
        }
        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }

    static func encodeSRGB(_ linear: Float) -> UInt8 {
        let clamped = min(max(linear, 0), 1)
        let value: Float
        if clamped <= 0.0031308 {
            value = clamped * 12.92
        } else {
            value = 1.055 * pow(clamped, 1 / 2.4) - 0.055
        }
        return UInt8(min(max((value * 255).rounded(), 0), 255))
    }

    static func downsampleRGBA8(_ image: RenderedImage, width: Int, height: Int, factor: Int) -> RenderedImage {
        guard factor > 1 else {
            return image
        }

        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                var red = 0
                var green = 0
                var blue = 0
                var alpha = 0
                for sampleY in 0..<factor {
                    for sampleX in 0..<factor {
                        let sourceX = x * factor + sampleX
                        let sourceY = y * factor + sampleY
                        let sourceIndex = (sourceY * image.width + sourceX) * 4
                        red += Int(image.rgba8Pixels[sourceIndex])
                        green += Int(image.rgba8Pixels[sourceIndex + 1])
                        blue += Int(image.rgba8Pixels[sourceIndex + 2])
                        alpha += Int(image.rgba8Pixels[sourceIndex + 3])
                    }
                }

                let sampleCount = factor * factor
                let targetIndex = (y * width + x) * 4
                pixels[targetIndex] = UInt8(red / sampleCount)
                pixels[targetIndex + 1] = UInt8(green / sampleCount)
                pixels[targetIndex + 2] = UInt8(blue / sampleCount)
                pixels[targetIndex + 3] = UInt8(alpha / sampleCount)
            }
        }

        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }
}
