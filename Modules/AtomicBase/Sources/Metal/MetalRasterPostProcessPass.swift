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
    private var sceneColorTexture: MTLTexture?
    private var refractionSourceTexture: MTLTexture?
    private var oitAccumulationTexture: MTLTexture?
    private var oitRevealageTexture: MTLTexture?
    private var emptyOITAccumulationTexture: MTLTexture?
    private var emptyOITRevealageTexture: MTLTexture?
    private var emptyDepthTexture: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    var isReady: Bool { bloomCompositePipeline != nil }

    @MainActor
    func configure(library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        bloomCompositePipeline = try MetalPipelineFactory.makeRasterBloomCompositePipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorPixelFormat
        )
    }

    func reset() {
        sceneColorTexture = nil
        refractionSourceTexture = nil
        oitAccumulationTexture = nil
        oitRevealageTexture = nil
        emptyOITAccumulationTexture = nil
        emptyOITRevealageTexture = nil
        emptyDepthTexture = nil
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

    /// Composites bloom, optional screen-space AO, and color grading from `postUniforms` into the
    /// drawable.
    /// - Parameter postUniforms: Post controls; ``GPURasterPostUniforms/identity`` leaves the
    ///   composited image unchanged. Passed by value and uploaded with `setFragmentBytes` each frame.
    func render(
        sceneColorTexture: MTLTexture,
        drawableTexture: MTLTexture,
        weightedOITTargets: WeightedOITTargets? = nil,
        depthTexture: MTLTexture? = nil,
        postUniforms: GPURasterPostUniforms,
        commandBuffer: MTLCommandBuffer
    ) -> Bool {
        guard let bloomCompositePipeline else { return false }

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

        encoder.setRenderPipelineState(bloomCompositePipeline)
        encoder.setFragmentTexture(sceneColorTexture, index: 0)
        encoder.setFragmentTexture(accumulationTexture, index: 1)
        encoder.setFragmentTexture(revealageTexture, index: 2)
        encoder.setFragmentTexture(depthTexture, index: 3)
        var uniforms = postUniforms
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPURasterPostUniforms>.stride, index: 0)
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
