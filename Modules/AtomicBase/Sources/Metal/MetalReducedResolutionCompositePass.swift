import Metal

/// GPU uniforms for ``MetalReducedResolutionCompositePass`` — mirrors the MSL
/// `ReducedResolutionCompositeUniforms`.
struct GPUReducedResolutionCompositeUniforms {
    /// x = mode (0 bilinear / 1 depth-aware), y = depthSigma, z = output dither amplitude, w = reserved.
    var params: SIMD4<Float>
}

/// Composites a reduced-resolution **premultiplied** HDR source back to full resolution.
/// Reusable core: a host renders an expensive transparent/volumetric shell at `scale × native`
/// into an HDR side target, then composites it **source-over** into the full-resolution scene color before
/// tone mapping. `.depthAware` weights the reduced taps by full-resolution depth so the shell's edge
/// against opaque geometry stays crisp. Slice A delivers this composite core; routing flagged transparent
/// draws into the reduced target is a following slice.
final class MetalReducedResolutionCompositePass {
    private let device: MTLDevice
    private let library: MTLLibrary
    private var pipeline: MTLRenderPipelineState
    private var pipelineColorFormat: MTLPixelFormat

    init(device: MTLDevice, library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        self.device = device
        self.library = library
        pipeline = try MetalPipelineFactory.makeReducedResolutionCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat
        )
        pipelineColorFormat = colorPixelFormat
    }

    /// The composite writes into the full-resolution scene color, whose pixel format
    /// is the *configured* color format (`BGRA8Unorm_sRGB` in the live viewport), not the reduced
    /// source's `RGBA16Float` — binding a pipeline built for the wrong one trips Metal's
    /// pipeline/framebuffer format validation. Resolve the pipeline from the actual target's format,
    /// rebuilding (and re-caching) only when the format changes, so the live and offscreen paths both
    /// bind a format-matching pipeline.
    private func pipelineState(for colorFormat: MTLPixelFormat) -> MTLRenderPipelineState? {
        if pipelineColorFormat == colorFormat { return pipeline }
        guard let rebuilt = try? MetalPipelineFactory.makeReducedResolutionCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorFormat
        ) else { return nil }
        pipeline = rebuilt
        pipelineColorFormat = colorFormat
        return rebuilt
    }

    /// Test seam: the color format of the currently cached pipeline (the one the last `encode` bound).
    var pipelineColorFormatForTesting: MTLPixelFormat { pipelineColorFormat }

    /// Composites `source` (reduced-res premultiplied HDR) over `target` at full resolution, source-over.
    /// `sourceDepth` / `fullDepth` are only read for `.depthAware` (pass any texture, e.g. 1×1, otherwise).
    /// `clearsTarget` is for the final opaque upscale. RGB is replaced over black and alpha stays opaque.
    /// `ditherAmplitude` is for a source of more bits than the target; `.bilinear` only.
    func encode(
        source: MTLTexture,
        sourceDepth: MTLTexture,
        fullDepth: MTLTexture,
        target: MTLTexture,
        filter: RendererUpsampleFilter,
        depthSigma: Float,
        clearsTarget: Bool = false,
        ditherAmplitude: Float = 0,
        commandBuffer: MTLCommandBuffer
    ) {
        guard let pipeline = pipelineState(for: target.pixelFormat) else { return }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = clearsTarget ? .clear : .load
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(source, index: 0)
        encoder.setFragmentTexture(sourceDepth, index: 1)
        encoder.setFragmentTexture(fullDepth, index: 2)
        var uniforms = GPUReducedResolutionCompositeUniforms(
            params: SIMD4<Float>(filter == .depthAware ? 1 : 0, max(depthSigma, 1e-4), ditherAmplitude, 0)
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
