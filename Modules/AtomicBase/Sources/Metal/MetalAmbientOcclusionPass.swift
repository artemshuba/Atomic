// atomic-feature: environment.ambient_occlusion sweep

import Metal
import os

/// Dedicated screen-space ambient-occlusion passes (estimate + denoise).
///
/// **Estimate** — evaluates SSAO in a fullscreen pass at
/// `RendererAmbientOcclusionSettings.resolutionScale × native` instead of per full-resolution
/// post-composite fragment: the fragment runs the same `raster_ssao_factor` estimator the inline
/// path uses (pixel or world radius mode, selected by the packed `GPURasterPostUniforms`), sampling
/// the full-resolution resolved opaque depth, and writes a single-channel occlusion factor
/// (`1` = unoccluded) into an `r16Float` target. The post composite
/// (`MetalRasterPostProcessPass.render`) then reconstructs the full-resolution factor with a
/// depth-aware bilateral upsample.
///
/// AO is low-frequency, so a quarter of the fragment invocations is nearly lossless while the
/// paired-sample world estimator — otherwise resolution-bound at Retina drawable sizes — costs about
/// a quarter as much. The reduced pass reads the *full-resolution* depth (occlusion reach in pixels
/// is unchanged); only the number of estimator invocations shrinks.
///
/// **Denoise** — an optional depth-aware bilateral blur between the estimate and the composite
/// (`denoiseStrength > 0`). The estimators dither by design; this is the paired spatial filter that
/// keeps the dither from reaching the frame at high intensities.
final class MetalAmbientOcclusionPass: @unchecked Sendable {
    private let device: MTLDevice
    private let pipeline: MTLRenderPipelineState
    private let denoisePipeline: MTLRenderPipelineState
    private let temporalPipeline: MTLRenderPipelineState

    /// Ping-pong AO history for the temporal accumulation (pass-owned persistents, like the shadow
    /// pass's depth array). `historyValid` is false until the first accumulated frame after an
    /// (re)allocation — the shader then passes the current estimate through (feedback 0). All
    /// history state is touched only from the render worker's serial encode; `resetHistory` (main
    /// thread, frame assembly) communicates through the locked pending flag instead.
    private var historyTextures: [MTLTexture] = []
    private var historyIndex = 0
    private(set) var historyValid = false

    /// The most recently accumulated AO factor (r16Float, AO-target resolution), or `nil` before the
    /// first temporal frame. Test seam: lets a regression test measure the *accumulated* AO signal
    /// itself rather than its product with the lit color.
    var accumulatedTextureForTesting: MTLTexture? {
        historyValid && historyIndex < historyTextures.count ? historyTextures[historyIndex] : nil
    }
    private let pendingHistoryReset = OSAllocatedUnfairLock(initialState: false)

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        pipeline = try MetalPipelineFactory.makeAmbientOcclusionReducedPipelineState(device: device, library: library)
        denoisePipeline = try MetalPipelineFactory.makeAmbientOcclusionDenoisePipelineState(device: device, library: library)
        temporalPipeline = try MetalPipelineFactory.makeAmbientOcclusionTemporalPipelineState(device: device, library: library)
    }

    /// Invalidates the accumulated AO history (resize, TAA toggle) — the next temporal frame
    /// passes the current estimate through instead of blending stale data. Callable from frame
    /// assembly (main) while the worker encodes the previous frame: only the locked flag is
    /// touched here, the worker consumes it at its next `encodeTemporal`.
    func resetHistory() {
        pendingHistoryReset.withLock { $0 = true }
    }

    private func ensureHistory(width: Int, height: Int) -> Bool {
        if historyTextures.count == 2,
           historyTextures[0].width == width, historyTextures[0].height == height {
            return true
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: width, height: height, mipmapped: false)
        descriptor.usage = [.renderTarget, .shaderRead]
        descriptor.storageMode = .private
        guard let first = device.makeTexture(descriptor: descriptor),
              let second = device.makeTexture(descriptor: descriptor) else {
            historyTextures = []
            historyValid = false
            return false
        }
        first.label = "AO History A"
        second.label = "AO History B"
        historyTextures = [first, second]
        historyIndex = 0
        historyValid = false
        return true
    }

    /// Encodes the AO estimate into `target` (r16Float, occlusion factor) at the reduced size.
    /// `sceneDepth` is the full-resolution resolved opaque depth (must be shader-readable);
    /// `postUniforms` carries the AO enable/intensity/radius and world-mode projection terms — the
    /// same uniforms the inline post estimator reads.
    func encode(
        sceneDepth: MTLTexture,
        target: MTLTexture,
        postUniforms: GPURasterPostUniforms,
        commandBuffer: MTLCommandBuffer
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.label = "Reduced-Resolution SSAO"
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(sceneDepth, index: 0)
        var uniforms = postUniforms
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    /// Encodes the temporal accumulation: blends `current` with the reprojected pass-owned history
    /// (via `motion`, the full-resolution velocity target) into `target` AND into the other history
    /// slot for the next frame. Returns false when history storage is unavailable — the caller then
    /// treats the raw estimate as the temporal output. `feedback` is the history weight (≤ 0.98);
    /// the first frame after (re)allocation runs with 0 (pass-through) regardless.
    @discardableResult
    func encodeTemporal(
        current: MTLTexture,
        motion: MTLTexture,
        target: MTLTexture,
        feedback: Float,
        postUniforms: GPURasterPostUniforms,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        if pendingHistoryReset.withLock({ let pending = $0; $0 = false; return pending }) {
            historyValid = false
        }
        guard ensureHistory(width: current.width, height: current.height) else { return false }
        let readIndex = historyIndex
        let writeIndex = 1 - historyIndex

        var uniforms = postUniforms
        uniforms.aoUpsampleParams.w = historyValid ? min(max(feedback, 0), 0.98) : 0

        // One accumulation into the next history slot, blitted to the graph target (the graph owns
        // its transient; history is a pass-owned persistent the graph must not alias).
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = historyTextures[writeIndex]
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return false }
        encoder.label = "AO Temporal"
        encoder.setRenderPipelineState(temporalPipeline)
        encoder.setFragmentTexture(current, index: 0)
        encoder.setFragmentTexture(historyTextures[readIndex], index: 1)
        encoder.setFragmentTexture(motion, index: 2)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()

        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return false }
        blit.label = "AO Temporal → Graph"
        blit.copy(from: historyTextures[writeIndex], to: target)
        blit.endEncoding()

        historyIndex = writeIndex
        historyValid = true
        return true
    }

    /// Encodes the depth-aware bilateral blur from `source` into `target` (both r16Float, same
    /// size). `postUniforms.aoUpsampleParams` carries the filter contract (y = depth sigma,
    /// z = kernel radius in texels); `aoDepthParams` must match the estimate pass so both linearize
    /// depth identically.
    func encodeDenoise(
        source: MTLTexture,
        sceneDepth: MTLTexture,
        target: MTLTexture,
        postUniforms: GPURasterPostUniforms,
        commandBuffer: MTLCommandBuffer
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.label = "AO Denoise"
        encoder.setRenderPipelineState(denoisePipeline)
        encoder.setFragmentTexture(source, index: 0)
        encoder.setFragmentTexture(sceneDepth, index: 1)
        var uniforms = postUniforms
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
}
