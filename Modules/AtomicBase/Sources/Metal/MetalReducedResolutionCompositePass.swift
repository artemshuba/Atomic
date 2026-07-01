import Metal

/// GPU uniforms for ``MetalReducedResolutionCompositePass`` — mirrors the MSL
/// `ReducedResolutionCompositeUniforms`.
struct GPUReducedResolutionCompositeUniforms {
    /// x = mode (0 bilinear / 1 depth-aware), y = depthSigma, zw = reserved.
    var params: SIMD4<Float>
}

/// Composites a reduced-resolution **premultiplied** HDR source back to full resolution.
/// Reusable core: a host renders an expensive transparent/volumetric shell at `scale × native`
/// into an HDR side target, then composites it **source-over** into the full-resolution scene color before
/// tone mapping. `.depthAware` weights the reduced taps by full-resolution depth so the shell's edge
/// against opaque geometry stays crisp. Slice A delivers this composite core; routing flagged transparent
/// draws into the reduced target is a following slice.
final class MetalReducedResolutionCompositePass {
    private let pipeline: MTLRenderPipelineState

    init(device: MTLDevice, library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        pipeline = try MetalPipelineFactory.makeReducedResolutionCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat
        )
    }

    /// Composites `source` (reduced-res premultiplied HDR) over `target` at full resolution, source-over.
    /// `sourceDepth` / `fullDepth` are only read for `.depthAware` (pass any texture, e.g. 1×1, otherwise).
    func encode(
        source: MTLTexture,
        sourceDepth: MTLTexture,
        fullDepth: MTLTexture,
        target: MTLTexture,
        filter: RendererUpsampleFilter,
        depthSigma: Float,
        commandBuffer: MTLCommandBuffer
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(source, index: 0)
        encoder.setFragmentTexture(sourceDepth, index: 1)
        encoder.setFragmentTexture(fullDepth, index: 2)
        var uniforms = GPUReducedResolutionCompositeUniforms(
            params: SIMD4<Float>(filter == .depthAware ? 1 : 0, max(depthSigma, 1e-4), 0, 0)
        )
        encoder.setFragmentBytes(
            &uniforms,
            length: MemoryLayout<GPUReducedResolutionCompositeUniforms>.stride,
            index: 0
        )
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
}
