import MetalKit

@MainActor
final class MetalRasterPostProcessPass {
    private let device: MTLDevice
    private var bloomCompositePipeline: MTLRenderPipelineState?
    private var sceneColorTexture: MTLTexture?
    private var refractionSourceTexture: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    var isReady: Bool { bloomCompositePipeline != nil }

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

    func render(
        sceneColorTexture: MTLTexture,
        drawableTexture: MTLTexture,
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
        encoder.setRenderPipelineState(bloomCompositePipeline)
        encoder.setFragmentTexture(sceneColorTexture, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }
}
