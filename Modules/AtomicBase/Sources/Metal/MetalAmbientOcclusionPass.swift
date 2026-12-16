// atomic-feature: environment.ambient_occlusion sweep

import Metal
import os

/// Dedicated screen-space ambient-occlusion passes (estimate + denoise).
///
/// **Estimate** — evaluates SSAO at `RendererAmbientOcclusionSettings.resolutionScale × native`
/// instead of per full-resolution post-composite fragment: each thread runs the same
/// `raster_ssao_factor` estimator the inline path uses (pixel or world radius mode, selected by the
/// packed `GPURasterPostUniforms`), sampling the full-resolution resolved opaque depth, and writes a
/// single-channel occlusion factor (`1` = unoccluded) into an `r16Float` target. The post composite
/// (`MetalRasterPostProcessPass.render`) then reconstructs the full-resolution factor with a
/// depth-aware bilateral upsample.
///
/// AO is low-frequency, so a quarter of the invocations is nearly lossless while the paired-sample
/// world estimator — otherwise resolution-bound at Retina drawable sizes — costs about a quarter as
/// much. The reduced pass reads the *full-resolution* depth (occlusion reach in pixels is
/// unchanged); only the number of estimator invocations shrinks.
///
/// **Temporal** — on TAA frames, accumulates the estimate over a pass-owned history.
///
/// **Denoise** — an optional depth-aware bilateral blur between the estimate and the composite
/// (`denoiseStrength > 0`). The estimators dither by design; this is the paired spatial filter that
/// keeps the dither from reaching the frame at high intensities.
///
/// All three stages are compute dispatches. A frame encodes them back to back in one encoder
/// (`makeEncoder`): every render pass the GPU is handed costs the CPU a pass setup and a share of the
/// submission, and the chain used to take three passes and a copy.
final class MetalAmbientOcclusionPass: @unchecked Sendable {
    /// Threads per threadgroup for every stage: an 8×8 tile of AO texels.
    private static let threadgroupSize = MTLSize(width: 8, height: 8, depth: 1)
    /// Bytes of the tile a temporal threadgroup shares: a float for each texel of its 8×8 tile with a margin of one
    /// (`RASTER_AO_BOX_SIDE`), in the 16-byte steps Metal asks for.
    private static let temporalTileLength = (10 * 10 * MemoryLayout<Float>.stride + 15) / 16 * 16
    /// Bytes of the tile a denoise threadgroup shares: two floats for each texel of its 8×8 tile with the widest
    /// kernel's margin of three (`RASTER_AO_KERNEL_SIDE`).
    private static let denoiseTileLength = (14 * 14 * MemoryLayout<SIMD2<Float>>.stride + 15) / 16 * 16

    private let device: MTLDevice
    private let estimatePipeline: MTLComputePipelineState
    private let denoisePipeline: MTLComputePipelineState
    private let temporalPipeline: MTLComputePipelineState

    /// Ping-pong AO history for the temporal accumulation (pass-owned persistents, like the shadow
    /// pass's depth array). `historyValid` is false until the first accumulated frame after an
    /// (re)allocation — the shader then passes the current estimate through (feedback 0). All
    /// history state is touched only from the render worker's serial encode; `resetHistory` (main
    /// thread, frame assembly) communicates through the locked pending flag instead.
    private var historyTextures: [MTLTexture] = []
    private var historyIndex = 0
    private(set) var historyValid = false
    private let pendingHistoryReset = OSAllocatedUnfairLock(initialState: false)

    /// The most recently accumulated AO factor (r16Float, AO-target resolution), or `nil` before the
    /// first temporal frame. Test seam: lets a regression test measure the *accumulated* AO signal
    /// itself rather than its product with the lit color.
    var accumulatedTextureForTesting: MTLTexture? {
        historyValid && historyIndex < historyTextures.count ? historyTextures[historyIndex] : nil
    }

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        estimatePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "k_raster_ao_reduced")
        denoisePipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "k_raster_ao_denoise")
        temporalPipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "k_raster_ao_temporal")
    }

    /// Invalidates the accumulated AO history (resize, TAA toggle) — the next temporal frame
    /// passes the current estimate through instead of blending stale data. Callable from frame
    /// assembly (main) while the worker encodes the previous frame: only the locked flag is
    /// touched here, the worker consumes it at its next `encodeTemporal`.
    func resetHistory() {
        pendingHistoryReset.withLock { $0 = true }
    }

    /// The encoder a frame's AO stages share. Dispatches in it run in order, each seeing the
    /// previous one's writes.
    func makeEncoder(commandBuffer: MTLCommandBuffer) -> MTLComputeCommandEncoder? {
        let encoder = commandBuffer.makeComputeCommandEncoder()
        encoder?.label = "Ambient Occlusion"
        return encoder
    }

    /// Encodes the AO estimate into `target` (r16Float, occlusion factor, shader-writable) at the
    /// reduced size. `sceneDepth` is the full-resolution resolved opaque depth (must be
    /// shader-readable); `postUniforms` carries the AO enable/intensity/radius and world-mode
    /// projection terms — the same uniforms the inline post estimator reads.
    func encode(
        sceneDepth: MTLTexture,
        target: MTLTexture,
        postUniforms: GPURasterPostUniforms,
        encoder: MTLComputeCommandEncoder
    ) {
        var uniforms = postUniforms
        encoder.setComputePipelineState(estimatePipeline)
        encoder.setTexture(sceneDepth, index: 0)
        encoder.setTexture(target, index: 1)
        encoder.setBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        dispatch(encoder, over: target)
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
        encoder: MTLComputeCommandEncoder
    ) -> Bool {
        if pendingHistoryReset.withLock({ let pending = $0; $0 = false; return pending }) {
            historyValid = false
        }
        guard ensureHistory(width: current.width, height: current.height) else { return false }

        let readIndex = historyIndex
        let writeIndex = 1 - historyIndex
        var uniforms = postUniforms
        uniforms.aoUpsampleParams.w = historyValid ? min(max(feedback, 0), 0.98) : 0

        // The graph owns `target` as a transient; the history is a pass-owned persistent the graph
        // must not alias, so the dispatch writes both.
        encoder.setComputePipelineState(temporalPipeline)
        encoder.setTexture(current, index: 0)
        encoder.setTexture(historyTextures[readIndex], index: 1)
        encoder.setTexture(motion, index: 2)
        encoder.setTexture(historyTextures[writeIndex], index: 3)
        encoder.setTexture(target, index: 4)
        encoder.setBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        encoder.setThreadgroupMemoryLength(Self.temporalTileLength, index: 0)
        dispatchWholeGroups(encoder, over: target)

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
        encoder: MTLComputeCommandEncoder
    ) {
        var uniforms = postUniforms
        encoder.setComputePipelineState(denoisePipeline)
        encoder.setTexture(source, index: 0)
        encoder.setTexture(sceneDepth, index: 1)
        encoder.setTexture(target, index: 2)
        encoder.setBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        encoder.setThreadgroupMemoryLength(Self.denoiseTileLength, index: 0)
        dispatchWholeGroups(encoder, over: target)
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, over target: MTLTexture) {
        encoder.dispatchThreads(MTLSize(width: target.width, height: target.height, depth: 1),
                                threadsPerThreadgroup: Self.threadgroupSize)
    }

    /// Dispatches groups that all have every thread, past the target's edge too: each fills its part of the shared tile.
    private func dispatchWholeGroups(_ encoder: MTLComputeCommandEncoder, over target: MTLTexture) {
        let size = Self.threadgroupSize
        encoder.dispatchThreadgroups(MTLSize(width: (target.width + size.width - 1) / size.width,
                                             height: (target.height + size.height - 1) / size.height,
                                             depth: 1),
                                     threadsPerThreadgroup: size)
    }

    private func ensureHistory(width: Int, height: Int) -> Bool {
        if historyTextures.count == 2,
           historyTextures[0].width == width, historyTextures[0].height == height {
            return true
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite]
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
}
