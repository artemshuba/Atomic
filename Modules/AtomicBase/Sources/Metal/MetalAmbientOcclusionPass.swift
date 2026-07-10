import Metal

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
final class MetalAmbientOcclusionPass {
    private let pipeline: MTLRenderPipelineState
    private let denoisePipeline: MTLRenderPipelineState

    init(device: MTLDevice, library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeAmbientOcclusionReducedPipelineState(device: device, library: library)
        denoisePipeline = try MetalPipelineFactory.makeAmbientOcclusionDenoisePipelineState(device: device, library: library)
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
