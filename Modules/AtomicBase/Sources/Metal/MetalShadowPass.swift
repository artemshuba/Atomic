import Metal

@MainActor
final class MetalShadowPass {
    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private(set) var depthTexture: MTLTexture?

    init(device: MTLDevice) {
        self.device = device
    }

    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
    }

    func updateMapSize(_ mapSize: Int) {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: mapSize,
            height: mapSize,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        depthTexture = device.makeTexture(descriptor: descriptor)
    }

    func makeFrame(from submission: SceneRenderSubmission) -> MetalShadowFrame {
        // The first directional light casts; its frustum is fit to the bounds of the shadow
        // casters. Cascaded maps (Milestone 14) will instead fit a chain of frusta to slices of
        // the camera frustum, reusing `DirectionalShadowFitting.fit` per cascade.
        guard let lightIndex = submission.lights.firstIndex(where: { $0.type == .directional }),
              let sceneBounds = shadowSceneBounds(from: submission.shadowItems),
              let lightViewProjection = DirectionalShadowFitting.fit(
                  worldPoints: sceneBounds.corners,
                  lightDirection: submission.lights[lightIndex].direction
              )
        else {
            return MetalShadowFrame(lightViewProjection: .identity(), isEnabled: false, lightIndex: 0)
        }

        return MetalShadowFrame(lightViewProjection: lightViewProjection, isEnabled: true, lightIndex: lightIndex)
    }

    func render(
        submission: SceneRenderSubmission,
        frameUniforms: GPUFrameUniforms,
        settings: RendererShadowSettings,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline,
              let depthState,
              let depthTexture
        else { return }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .store
        descriptor.depthAttachment.clearDepth = 1.0

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(settings.mapSize),
            height: Double(settings.mapSize),
            znear: 0,
            zfar: 1
        ))

        var shadowFrameUniforms = frameUniforms
        encoder.setVertexBytes(&shadowFrameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        for item in submission.shadowItems where castsShadow(item) {
            drawShadowMesh(item: item, encoder: encoder, resourceCache: resourceCache, stats: &stats)
        }

        encoder.endEncoding()
    }

    private func drawShadowMesh(
        item: RenderItem,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        encoder.setCullMode(.none)
        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)

        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: buffers.indexCount,
                indexType: .uint16,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0
            )
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
    }

    private func shadowSceneBounds(from items: [RenderItem]) -> AxisAlignedBoundingBox? {
        let points = items
            .filter(castsShadow)
            .compactMap(\.worldBounds)
            .flatMap(\.corners)
        return AxisAlignedBoundingBox.enclosing(points: points)
    }

    private func castsShadow(_ item: RenderItem) -> Bool {
        switch item.material {
        case let material as BasicMaterial:
            return material.lightingEnabled && !material.isEmissive
        case let material as TextureMaterial:
            return material.lightingEnabled
        case nil:
            return true
        default:
            return true
        }
    }

}
