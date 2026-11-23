import CoreGraphics
import Metal

@MainActor
final class MetalOffscreenImageRenderer {
    struct RenderTarget {
        var targetWidth: Int
        var targetHeight: Int
        var renderWidth: Int
        var renderHeight: Int
        var colorTexture: MTLTexture
        var depthTexture: MTLTexture
    }

    /// A still whose commands are encoded and not yet committed, and where its pixels land. Sendable
    /// because the main actor lets go of both objects when it commits, and the pixels are read after the
    /// GPU is done.
    struct EncodedStill: @unchecked Sendable {
        fileprivate let commandBuffer: MTLCommandBuffer
        fileprivate let targetTexture: MTLTexture
        fileprivate let width: Int
        fileprivate let height: Int
        fileprivate let colorPixelFormat: MTLPixelFormat
        fileprivate let measuresGPUTime: Bool
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue

    init(device: MTLDevice, queue: MTLCommandQueue) {
        self.device = device
        self.queue = queue
    }

    /// Renders a still and waits for it: ``encodeImage``, then a blocking wait and the readback. Holds the
    /// caller for the GPU's time, so only test seams use it.
    func renderImage(
        size: CGSize,
        options: RenderImageOptions,
        colorPixelFormat: MTLPixelFormat,
        downsamplePipeline: MTLRenderPipelineState,
        encodeContent: (_ commandBuffer: MTLCommandBuffer, _ target: RenderTarget) -> Bool
    ) -> RenderedImage? {
        guard let still = encodeImage(
            size: size,
            options: options,
            colorPixelFormat: colorPixelFormat,
            downsamplePipeline: downsamplePipeline,
            encodeContent: encodeContent
        ) else {
            return nil
        }

        still.commandBuffer.commit()
        still.commandBuffer.waitUntilCompleted()
        guard MetalCommandCompletionPolicy().failure(for: still.commandBuffer, stage: "raster still") == nil else {
            return nil
        }

        return Self.readImage(of: still)
    }

    /// Commits `still` and returns once the GPU is done with it, without holding the main actor. The
    /// commit happens before the first suspension, so whatever the caller encodes next runs after it.
    ///
    /// - Returns: what failed on the GPU, nil when nothing did.
    func execute(_ still: EncodedStill, completionPolicy: MetalCommandCompletionPolicy) async -> RenderFailure? {
        await withCheckedContinuation { continuation in
            still.commandBuffer.addCompletedHandler { completed in
                continuation.resume(returning: completionPolicy.failure(for: completed, stage: "raster still"))
            }
            still.commandBuffer.commit()
        }
    }

    /// The pixels of `still`, which ``execute(_:completionPolicy:)`` completed, copied off the main actor:
    /// a large export's pixels are a hundred megabytes.
    func image(of still: EncodedStill) async -> RenderedImage {
        await Task.detached(priority: .userInitiated) { Self.readImage(of: still) }.value
    }

    /// Encodes a still: content pass into a supersampled colour texture, optional raster post into a
    /// second texture of the same size, then a box downsample into the readback target. A render view
    /// (`renderViewSurface`) is committed here and returns nil.
    ///
    /// - Parameters:
    ///   - colorPixelFormat: the **readback target's** format. Also the intermediates' format unless
    ///     `contentPixelFormat` overrides it. Readback assumes 4 bytes/pixel here.
    ///   - contentPixelFormat: overrides the format of the two supersampled intermediates (content +
    ///     post-processed). The HDR offscreen path (``RendererHDROrderingMode/always``) passes
    ///     `rgba16Float` so the whole chain up to the downsample stays scene-referred/high-precision
    ///     and the 8-bit readback target is quantised exactly once. `nil` (every pre-existing caller)
    ///     keeps `colorPixelFormat` throughout — byte-identical.
    ///   - downsampleDitherAmplitude: forwarded to the downsample pass as
    ///     `GPUDownsampleUniforms.ditherAmplitude`. Non-zero only when the downsample performs the
    ///     path's last quantisation (i.e. with an HDR `contentPixelFormat`); `0` is byte-identical.
    func encodeImage(
        size: CGSize,
        options: RenderImageOptions,
        colorPixelFormat: MTLPixelFormat,
        downsamplePipeline: MTLRenderPipelineState,
        renderViewSurface: RenderViewSurface? = nil,
        contentPixelFormat: MTLPixelFormat? = nil,
        downsampleDitherAmplitude: Float = 0,
        willSubmitRenderView: ((MTLCommandBuffer) -> Void)? = nil,
        onFailure: (RenderFailure) -> Void = { _ in },
        encodeContent: (_ commandBuffer: MTLCommandBuffer, _ target: RenderTarget) -> Bool,
        encodePostProcessing: ((_ commandBuffer: MTLCommandBuffer, _ sourceTexture: MTLTexture, _ targetTexture: MTLTexture, _ depthTexture: MTLTexture) -> Bool)? = nil
    ) -> EncodedStill? {
        guard !Task.isCancelled else {
            onFailure(RenderFailure(stage: "raster still cancellation", message: "Render task was cancelled."))
            return nil
        }
        let targetWidth = max(1, Int(size.width.rounded()))
        let targetHeight = max(1, Int(size.height.rounded()))
        let factor = options.supersampleFactor
        let renderWidth = targetWidth * factor
        let renderHeight = targetHeight * factor

        // Interactive render views keep one private color/depth pair and present it directly through
        // the same command queue. They intentionally bypass supersampling, post processing, and CPU
        // readback; those are still-image concerns and would defeat the low-latency surface contract.
        if let renderViewSurface {
            guard factor == 1,
                  !options.includesPostProcessing,
                  renderViewSurface.device === device,
                  renderViewSurface.commandQueue === queue,
                  renderViewSurface.width == targetWidth,
                  renderViewSurface.height == targetHeight,
                  renderViewSurface.colorTexture.pixelFormat == colorPixelFormat,
                  renderViewSurface.canSubmitRender(),
                  let commandBuffer = queue.makeCommandBuffer() else {
                return nil
            }
            let target = RenderTarget(
                targetWidth: targetWidth,
                targetHeight: targetHeight,
                renderWidth: targetWidth,
                renderHeight: targetHeight,
                colorTexture: renderViewSurface.colorTexture,
                depthTexture: renderViewSurface.depthTexture
            )
            guard encodeContent(commandBuffer, target) else { return nil }
            commandBuffer.label = "Atomic Render View"
            // Install the owner's completion fence only after encoding succeeded. A failure before
            // this boundary leaves lease abandonment with the caller; this command always commits.
            willSubmitRenderView?(commandBuffer)
            commandBuffer.commit()
            renderViewSurface.markRenderSubmitted(commandBuffer: commandBuffer)
            return nil
        }

        // The intermediates may run at a higher-precision format than the readback target (HDR
        // ordering); the target itself always stays `colorPixelFormat` (4 bytes/pixel readback).
        let intermediateFormat = contentPixelFormat ?? colorPixelFormat
        guard let supersampledColor = makeColorTexture(
            width: renderWidth,
            height: renderHeight,
            format: intermediateFormat,
            storageMode: .private
        ),
              let depthTexture = makeDepthTexture(width: renderWidth, height: renderHeight),
              let postProcessedColor = options.includesPostProcessing
                ? makeColorTexture(
                    width: renderWidth,
                    height: renderHeight,
                    format: intermediateFormat,
                    storageMode: .private
                )
                : supersampledColor,
              let targetTexture = makeColorTexture(
                width: targetWidth,
                height: targetHeight,
                format: colorPixelFormat,
                storageMode: .shared
              ),
              let commandBuffer = queue.makeCommandBuffer() else {
            return nil
        }

        let target = RenderTarget(
            targetWidth: targetWidth,
            targetHeight: targetHeight,
            renderWidth: renderWidth,
            renderHeight: renderHeight,
            colorTexture: supersampledColor,
            depthTexture: depthTexture
        )

        guard encodeContent(commandBuffer, target) else {
            return nil
        }

        let downsampleSource: MTLTexture
        if options.includesPostProcessing {
            guard let encodePostProcessing,
                  encodePostProcessing(commandBuffer, supersampledColor, postProcessedColor, depthTexture) else {
                return nil
            }
            downsampleSource = postProcessedColor
        } else {
            downsampleSource = supersampledColor
        }

        guard
              encodeDownsample(
                sourceTexture: downsampleSource,
                targetTexture: targetTexture,
                renderWidth: renderWidth,
                renderHeight: renderHeight,
                supersampleFactor: factor,
                ditherAmplitude: downsampleDitherAmplitude,
                pipeline: downsamplePipeline,
                commandBuffer: commandBuffer
              ) else {
            return nil
        }

        return EncodedStill(
            commandBuffer: commandBuffer,
            targetTexture: targetTexture,
            width: targetWidth,
            height: targetHeight,
            colorPixelFormat: colorPixelFormat,
            measuresGPUTime: options.collectStats
        )
    }

    func makeRenderViewSurface(
        size: CGSize,
        colorPixelFormat: MTLPixelFormat,
        presentationPipeline: MTLRenderPipelineState
    ) -> RenderViewSurface? {
        let width = max(1, Int(size.width.rounded()))
        let height = max(1, Int(size.height.rounded()))
        guard let colorTexture = makeColorTexture(
            width: width,
            height: height,
            format: colorPixelFormat,
            storageMode: .private
        ), let depthTexture = makeDepthTexture(width: width, height: height) else {
            return nil
        }
        colorTexture.label = "Atomic Render View Color"
        depthTexture.label = "Atomic Render View Depth"
        return RenderViewSurface(
            width: width,
            height: height,
            device: device,
            commandQueue: queue,
            colorTexture: colorTexture,
            depthTexture: depthTexture,
            presentationPipeline: presentationPipeline
        )
    }

    private func makeColorTexture(
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        storageMode: MTLStorageMode
    ) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = storageMode
        descriptor.usage = [.renderTarget, .shaderRead]
        return device.makeTexture(descriptor: descriptor)
    }

    private func makeDepthTexture(width: Int, height: Int) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        return device.makeTexture(descriptor: descriptor)
    }

    private func encodeDownsample(
        sourceTexture: MTLTexture,
        targetTexture: MTLTexture,
        renderWidth: Int,
        renderHeight: Int,
        supersampleFactor: Int,
        ditherAmplitude: Float = 0,
        pipeline: MTLRenderPipelineState,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = targetTexture
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(sourceTexture, index: 0)
        var uniforms = GPUDownsampleUniforms(
            sourceTexelSize: SIMD2<Float>(1 / Float(renderWidth), 1 / Float(renderHeight)),
            factor: UInt32(supersampleFactor),
            ditherAmplitude: ditherAmplitude
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUDownsampleUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    /// The pixels of a completed still.
    nonisolated private static func readImage(of still: EncodedStill) -> RenderedImage {
        // The whole still render — content pass, optional raster post, and downsample — is encoded on
        // this single command buffer; readback below is a CPU `getBytes` on a `.shared` texture, not a
        // separate GPU buffer. So `gpuEndTime - gpuStartTime` is the render GPU time, comparable to the
        // live path's per-frame GPU time, and excludes readback noise. Only measured when requested.
        let gpuTimeSeconds: Double? = still.measuresGPUTime
            ? max(0, still.commandBuffer.gpuEndTime - still.commandBuffer.gpuStartTime)
            : nil

        let bytesPerRow = still.width * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * still.height)
        pixels.withUnsafeMutableBytes { buffer in
            guard let baseAddress = buffer.baseAddress else { return }
            still.targetTexture.getBytes(
                baseAddress,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, still.width, still.height),
                mipmapLevel: 0
            )
        }

        // The render target is BGRA; swizzle to RGBA so hosts get a canonical layout.
        if still.colorPixelFormat == .bgra8Unorm || still.colorPixelFormat == .bgra8Unorm_srgb {
            BGRAReadback.swapRedAndBlue(&pixels, width: still.width, height: still.height)
        }

        return RenderedImage(width: still.width, height: still.height, rgba8Pixels: pixels, gpuTimeSeconds: gpuTimeSeconds)
    }
}
