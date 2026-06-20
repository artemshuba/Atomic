import MetalKit

@MainActor
final class MetalRasterPostProcessPass {
    private let device: MTLDevice
    private var bloomCompositePipeline: MTLRenderPipelineState?
    private var sceneColorTexture: MTLTexture?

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
