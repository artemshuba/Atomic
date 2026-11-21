// atomic-feature: materials.transparency
// atomic-feature: environment.post_processing sweep

import MetalKit

/// Raster post-processing and intermediate target manager.
///
/// Rendering/target allocation are nonisolated so the render worker can own post orchestration.
/// Callers must serialize access because the pass caches reusable textures.
final class MetalRasterPostProcessPass: @unchecked Sendable {
    struct WeightedOITTargets {
        var accumulationTexture: MTLTexture
        var revealageTexture: MTLTexture
    }

    private let device: MTLDevice
    private var bloomCompositePipeline: MTLRenderPipelineState?
    private var bloomPrefilterPipeline: MTLRenderPipelineState?
    private var bloomDownsamplePipeline: MTLRenderPipelineState?
    private var bloomUpsamplePipeline: MTLRenderPipelineState?
    /// HDR ordering: the weighted-OIT HDR compose pipeline (`f_weighted_oit_compose`), folding
    /// the transparent layer into the HDR scene color *before* the TAA resolve. Lazily built on the
    /// first HDR frame, cached per target format; the display-referred path never builds it.
    private var oitComposePipeline: MTLRenderPipelineState?
    private var oitComposePipelineColorFormat: MTLPixelFormat = .invalid
    /// Composite pipeline matched to a target format other than the configured one. The HDR offscreen
    /// still path (``RendererHDROrderingMode/always``) composites into an `rgba16Float` intermediate
    /// that the supersample downsample then quantises, so the configured drawable-format pipeline would
    /// fail Metal's framebuffer-format validation there. Lazily built and cached; the configured format
    /// keeps using `bloomCompositePipeline` unchanged.
    private var formatMatchedCompositePipeline: MTLRenderPipelineState?
    private var formatMatchedCompositePipelineColorFormat: MTLPixelFormat = .invalid
    /// The format the configured `bloomCompositePipeline` was built for.
    private var configuredColorPixelFormat: MTLPixelFormat = .invalid
    private var library: MTLLibrary?
    private var sceneColorTexture: MTLTexture?
    private var refractionSourceTexture: MTLTexture?
    private var oitAccumulationTexture: MTLTexture?
    private var oitRevealageTexture: MTLTexture?
    private var bloomMipTextures: [MTLTexture] = []
    private var emptyOITAccumulationTexture: MTLTexture?
    private var emptyOITRevealageTexture: MTLTexture?
    private var emptyDepthTexture: MTLTexture?
    private var emptyBloomTexture: MTLTexture?
    private var emptyAmbientOcclusionTexture: MTLTexture?
    /// Debug-buffer-view pipelines, cached per (variant, colour format). Built lazily on first use:
    /// a frame that never selects a buffer view pays nothing, and the drawable format is only known
    /// at encode time.
    private var debugBufferViewPipelines: [DebugBufferViewPipelineKey: MTLRenderPipelineState] = [:]

    private struct DebugBufferViewPipelineKey: Hashable {
        let isLayered: Bool
        let colorFormat: MTLPixelFormat
    }

    init(device: MTLDevice) {
        self.device = device
    }

    var isReady: Bool { bloomCompositePipeline != nil }

    /// The final-composite pipeline for a target of `colorFormat`: the configured one when the format
    /// matches (the historical path), otherwise a lazily built, cached variant.
    private func compositePipeline(for colorFormat: MTLPixelFormat) -> MTLRenderPipelineState? {
        if colorFormat == configuredColorPixelFormat { return bloomCompositePipeline }
        if let formatMatchedCompositePipeline,
           formatMatchedCompositePipelineColorFormat == colorFormat {
            return formatMatchedCompositePipeline
        }
        guard let library,
              let variant = try? MetalPipelineFactory.makeRasterBloomCompositePipelineState(
                  device: device,
                  library: library,
                  colorPixelFormat: colorFormat
              ) else {
            // No variant: fail the encode rather than binding the configured pipeline into a
            // differently-formatted framebuffer, which Metal rejects outright.
            return nil
        }
        formatMatchedCompositePipeline = variant
        formatMatchedCompositePipelineColorFormat = colorFormat
        return variant
    }

    @MainActor
    func configure(library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        self.library = library
        configuredColorPixelFormat = colorPixelFormat
        bloomCompositePipeline = try MetalPipelineFactory.makeRasterBloomCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat
        )
        bloomPrefilterPipeline = try MetalPipelineFactory.makeBloomMipPipelineState(
            device: device, library: library, fragmentFunctionName: "f_bloom_prefilter", additiveBlending: false)
        bloomDownsamplePipeline = try MetalPipelineFactory.makeBloomMipPipelineState(
            device: device, library: library, fragmentFunctionName: "f_bloom_downsample", additiveBlending: false)
        bloomUpsamplePipeline = try MetalPipelineFactory.makeBloomMipPipelineState(
            device: device, library: library, fragmentFunctionName: "f_bloom_upsample", additiveBlending: true)
    }

    func reset() {
        sceneColorTexture = nil
        refractionSourceTexture = nil
        oitAccumulationTexture = nil
        oitRevealageTexture = nil
        bloomMipTextures = []
        emptyOITAccumulationTexture = nil
        emptyOITRevealageTexture = nil
        emptyDepthTexture = nil
        emptyBloomTexture = nil
        emptyAmbientOcclusionTexture = nil
    }

    func sceneColorTarget(to size: CGSize, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        guard size.width > 0, size.height > 0 else {
            sceneColorTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0 else {
            sceneColorTexture = nil
            return nil
        }

        guard sceneColorTexture?.width != width
            || sceneColorTexture?.height != height
            || sceneColorTexture?.pixelFormat != pixelFormat else {
            return sceneColorTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        sceneColorTexture = device.makeTexture(descriptor: descriptor)
        return sceneColorTexture
    }

    func refractionSourceTarget(to size: CGSize, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        guard size.width > 0, size.height > 0 else {
            refractionSourceTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0 else {
            refractionSourceTexture = nil
            return nil
        }

        guard refractionSourceTexture?.width != width
            || refractionSourceTexture?.height != height
            || refractionSourceTexture?.pixelFormat != pixelFormat else {
            return refractionSourceTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead]
        refractionSourceTexture = device.makeTexture(descriptor: descriptor)
        return refractionSourceTexture
    }

    func weightedOITTargets(to size: CGSize) -> WeightedOITTargets? {
        guard size.width > 0, size.height > 0 else {
            oitAccumulationTexture = nil
            oitRevealageTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0 else {
            oitAccumulationTexture = nil
            oitRevealageTexture = nil
            return nil
        }

        if oitAccumulationTexture?.width != width || oitAccumulationTexture?.height != height {
            oitAccumulationTexture = makeOITTexture(pixelFormat: .rgba16Float, width: width, height: height)
        }
        if oitRevealageTexture?.width != width || oitRevealageTexture?.height != height {
            oitRevealageTexture = makeOITTexture(pixelFormat: .r8Unorm, width: width, height: height)
        }

        guard let accumulationTexture = oitAccumulationTexture,
              let revealageTexture = oitRevealageTexture else {
            return nil
        }
        return WeightedOITTargets(
            accumulationTexture: accumulationTexture,
            revealageTexture: revealageTexture
        )
    }

    func makeWeightedOITRenderPassDescriptor(
        targets: WeightedOITTargets,
        depthTexture: MTLTexture
    ) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()

        descriptor.colorAttachments[0].texture = targets.accumulationTexture
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        descriptor.colorAttachments[1].texture = targets.revealageTexture
        descriptor.colorAttachments[1].loadAction = .clear
        descriptor.colorAttachments[1].storeAction = .store
        descriptor.colorAttachments[1].clearColor = MTLClearColor(red: 1, green: 1, blue: 1, alpha: 1)

        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .load
        descriptor.depthAttachment.storeAction = .store
        return descriptor
    }

    func copySceneColorToRefractionSource(
        sceneColorTexture: MTLTexture,
        refractionSourceTexture: MTLTexture,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard sceneColorTexture.width == refractionSourceTexture.width,
              sceneColorTexture.height == refractionSourceTexture.height,
              sceneColorTexture.pixelFormat == refractionSourceTexture.pixelFormat,
              let encoder = commandBuffer.makeBlitCommandEncoder() else {
            return false
        }

        encoder.copy(
            from: sceneColorTexture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: sceneColorTexture.width, height: sceneColorTexture.height, depth: 1),
            to: refractionSourceTexture,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        encoder.endEncoding()
        return true
    }

    // MARK: - Mip-chain bloom

    /// Allocates/reuses the half-res bloom mip chain for `size` (up to 6 levels, down to ≥8px).
    func bloomMipChain(to size: CGSize) -> [MTLTexture] {
        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 2, height > 2 else {
            bloomMipTextures = []
            return []
        }
        var dims: [(Int, Int)] = []
        var w = max(1, width / 2)
        var h = max(1, height / 2)
        while dims.count < 6 && w >= 8 && h >= 8 {
            dims.append((w, h))
            w = max(1, w / 2)
            h = max(1, h / 2)
        }
        if dims.isEmpty {
            dims.append((max(1, width / 2), max(1, height / 2)))
        }
        if bloomMipTextures.count == dims.count,
           zip(bloomMipTextures, dims).allSatisfy({ $0.width == $1.0 && $0.height == $1.1 }) {
            return bloomMipTextures
        }
        bloomMipTextures = dims.compactMap { makeBloomMip(width: $0.0, height: $0.1) }
        return bloomMipTextures.count == dims.count ? bloomMipTextures : []
    }

    private func makeBloomMip(width: Int, height: Int) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        return device.makeTexture(descriptor: descriptor)
    }

    /// Builds the wide, ring-free bloom into a half-res texture: prefilter (OIT-composite + bright-pass +
    /// downsample) into mip 0, a 13-tap downsample chain, then a tent upsample-accumulate back up.
    /// Returns the full-bloom texture (mip 0) for the composite, or nil when bloom mips are unavailable.
    func encodeBloomMipChain(
        sceneColorTexture: MTLTexture,
        weightedOITTargets: WeightedOITTargets?,
        drawableSize: CGSize,
        postUniforms: GPURasterPostUniforms,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture? {
        guard let prefilter = bloomPrefilterPipeline,
              let downsample = bloomDownsamplePipeline,
              let upsample = bloomUpsamplePipeline,
              let accumulation = weightedOITTargets?.accumulationTexture ?? emptyAccumulationTexture(),
              let revealage = weightedOITTargets?.revealageTexture ?? emptyRevealageTexture() else {
            return nil
        }
        let mips = bloomMipChain(to: drawableSize)
        guard !mips.isEmpty else { return nil }

        var uniforms = postUniforms
        let stride = MemoryLayout<GPURasterPostUniforms>.stride

        // Prefilter scene color -> mip 0.
        encodeFullscreen(into: mips[0], load: .dontCare, pipeline: prefilter, commandBuffer: commandBuffer) { encoder in
            encoder.setFragmentTexture(sceneColorTexture, index: 0)
            encoder.setFragmentTexture(accumulation, index: 1)
            encoder.setFragmentTexture(revealage, index: 2)
            encoder.setFragmentBytes(&uniforms, length: stride, index: 0)
        }
        // Downsample mip[i-1] -> mip[i].
        for i in 1..<mips.count {
            encodeFullscreen(into: mips[i], load: .dontCare, pipeline: downsample, commandBuffer: commandBuffer) { encoder in
                encoder.setFragmentTexture(mips[i - 1], index: 0)
                encoder.setFragmentBytes(&uniforms, length: stride, index: 0)
            }
        }
        // Upsample-accumulate mip[i+1] -> mip[i] (additive; preserves mip[i]'s downsampled content).
        for level in Swift.stride(from: mips.count - 2, through: 0, by: -1) {
            encodeFullscreen(into: mips[level], load: .load, pipeline: upsample, commandBuffer: commandBuffer) { encoder in
                encoder.setFragmentTexture(mips[level + 1], index: 0)
                encoder.setFragmentBytes(&uniforms, length: stride, index: 0)
            }
        }
        return mips[0]
    }

    private func encodeFullscreen(
        into target: MTLTexture,
        load: MTLLoadAction,
        pipeline: MTLRenderPipelineState,
        commandBuffer: MTLCommandBuffer,
        _ bind: (MTLRenderCommandEncoder) -> Void
    ) {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = load
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        bind(encoder)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    /// Composites bloom, optional screen-space AO, and color grading from `postUniforms` into the
    /// drawable.
    /// - Parameter postUniforms: Post controls; ``GPURasterPostUniforms/identity`` leaves the
    ///   composited image unchanged. Passed by value and uploaded with `setFragmentBytes` each frame.
    /// HDR ordering: composites the weighted-OIT transparent layer into the HDR scene color —
    /// *before* the TAA resolve, so temporal history covers transparents and the compose happens in
    /// scene-referred HDR ahead of the deferred tone map. The pipeline blends
    /// `source * 1 + destination * sourceAlpha` while the fragment outputs premultiplied
    /// `(transparent * (1 - revealage), revealage)`, which reproduces the classic
    /// `opaque * revealage + transparent * (1 - revealage)` compose exactly; uncovered pixels output
    /// `(0, 0, 0, 1)` and leave the scene color untouched. Encoded only on the HDR-ordering path.
    ///
    /// - Returns: `false` if the pipeline could not be built or encoding failed (the caller then
    ///   falls back to composing OIT in the final composite, as the display-referred path does).
    func encodeWeightedOITCompose(
        targets: WeightedOITTargets,
        into sceneColor: MTLTexture,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        if oitComposePipeline == nil || oitComposePipelineColorFormat != sceneColor.pixelFormat {
            guard let library,
                  let pipeline = try? MetalPipelineFactory.makeWeightedOITComposePipelineState(
                      device: device,
                      library: library,
                      colorPixelFormat: sceneColor.pixelFormat
                  ) else {
                return false
            }
            oitComposePipeline = pipeline
            oitComposePipelineColorFormat = sceneColor.pixelFormat
        }
        guard let oitComposePipeline else { return false }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = sceneColor
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        encoder.label = "Weighted OIT HDR Compose"
        encoder.setRenderPipelineState(oitComposePipeline)
        encoder.setFragmentTexture(targets.accumulationTexture, index: 0)
        encoder.setFragmentTexture(targets.revealageTexture, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    func render(
        sceneColorTexture: MTLTexture,
        drawableTexture: MTLTexture,
        weightedOITTargets: WeightedOITTargets? = nil,
        depthTexture: MTLTexture? = nil,
        bloomTexture: MTLTexture? = nil,
        ambientOcclusionTexture: MTLTexture? = nil,
        screenSpaceGITexture: MTLTexture? = nil,
        postUniforms: GPURasterPostUniforms,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let compositePipeline = compositePipeline(for: drawableTexture.pixelFormat) else {
            return false
        }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        guard let accumulationTexture = weightedOITTargets?.accumulationTexture ?? emptyAccumulationTexture(),
              let revealageTexture = weightedOITTargets?.revealageTexture ?? emptyRevealageTexture(),
              let depthTexture = depthTexture ?? emptyRasterDepthTexture() else {
            encoder.endEncoding()
            return false
        }

        encoder.setRenderPipelineState(compositePipeline)
        encoder.setFragmentTexture(sceneColorTexture, index: 0)
        encoder.setFragmentTexture(accumulationTexture, index: 1)
        encoder.setFragmentTexture(revealageTexture, index: 2)
        encoder.setFragmentTexture(depthTexture, index: 3)
        encoder.setFragmentTexture(bloomTexture ?? emptyBloom(), index: 4)
        encoder.setFragmentTexture(ambientOcclusionTexture ?? emptyAmbientOcclusion(), index: 5)
        // Read only under the SSGI occlusion handoff (`aoWorldParams.w`); otherwise any bound
        // texture satisfies the binding.
        encoder.setFragmentTexture(screenSpaceGITexture ?? emptyAmbientOcclusion(), index: 6)
        var uniforms = postUniforms
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    /// Overwrites `drawableTexture` with a visualization of `source` — the frame's velocity, SSGI
    /// injection, SSR, or ray-traced-shadow-mask target (see ``RendererDebugViewMode``).
    ///
    /// Runs after the composite (and after the render-scale upscale) so it presents at drawable
    /// resolution whatever the buffer's own size is, and before editor chrome, which stays visible.
    /// Returns `false` without encoding when the pipeline cannot be built, so the caller can report the
    /// view as unavailable instead of leaving a shaded frame that reads as buffer contents.
    @discardableResult
    func encodeDebugBufferView(
        mode: RendererDebugViewMode,
        source: MTLTexture,
        maxDisplayedMotionPixels: Float,
        drawableTexture: MTLTexture,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        let isLayered = mode == .rayTracedShadowMask
        let key = DebugBufferViewPipelineKey(isLayered: isLayered, colorFormat: drawableTexture.pixelFormat)
        let pipeline: MTLRenderPipelineState
        if let cached = debugBufferViewPipelines[key] {
            pipeline = cached
        } else {
            guard let library,
                  let built = try? MetalPipelineFactory.makeDebugBufferViewPipelineState(
                      device: device,
                      library: library,
                      fragmentFunctionName: isLayered ? "f_debug_buffer_view_array" : "f_debug_buffer_view",
                      colorPixelFormat: drawableTexture.pixelFormat
                  ) else { return false }
            debugBufferViewPipelines[key] = built
            pipeline = built
        }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .dontCare
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(source, index: 0)
        // x = shader mode (0 = signed motion vectors, 1 = radiance), y = motion scale, z = array layer.
        var params = SIMD4<Float>(mode == .velocity ? 0 : 1, maxDisplayedMotionPixels, 0, 0)
        encoder.setFragmentBytes(&params, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    private func makeOITTexture(pixelFormat: MTLPixelFormat, width: Int, height: Int) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        return device.makeTexture(descriptor: descriptor)
    }

    private func emptyAccumulationTexture() -> MTLTexture? {
        if let emptyOITAccumulationTexture {
            return emptyOITAccumulationTexture
        }
        emptyOITAccumulationTexture = makeOITTexture(pixelFormat: .rgba16Float, width: 1, height: 1)
        return emptyOITAccumulationTexture
    }

    private func emptyRevealageTexture() -> MTLTexture? {
        if let emptyOITRevealageTexture {
            return emptyOITRevealageTexture
        }
        emptyOITRevealageTexture = makeOITTexture(pixelFormat: .r8Unorm, width: 1, height: 1)
        return emptyOITRevealageTexture
    }

    /// A 1x1 placeholder bound to the composite's bloom slot when mip-chain bloom is inactive (the
    /// fixed-kernel branch never samples it, but the binding must be present).
    private func emptyBloom() -> MTLTexture? {
        if let emptyBloomTexture {
            return emptyBloomTexture
        }
        emptyBloomTexture = makeBloomMip(width: 1, height: 1)
        return emptyBloomTexture
    }

    /// A 1x1 placeholder bound to the composite's AO slot when the reduced-resolution AO pass is
    /// inactive (the inline-AO branch never samples it, but the binding must be present).
    private func emptyAmbientOcclusion() -> MTLTexture? {
        if let emptyAmbientOcclusionTexture {
            return emptyAmbientOcclusionTexture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead]
        emptyAmbientOcclusionTexture = device.makeTexture(descriptor: descriptor)
        return emptyAmbientOcclusionTexture
    }

    private func emptyRasterDepthTexture() -> MTLTexture? {
        if let emptyDepthTexture {
            return emptyDepthTexture
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead]
        emptyDepthTexture = device.makeTexture(descriptor: descriptor)
        return emptyDepthTexture
    }
}
