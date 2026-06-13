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
        guard let lightIndex = submission.lights.firstIndex(where: { $0.type == .directional }),
              let sceneBounds = shadowSceneBounds(from: submission.shadowItems)
        else {
            return MetalShadowFrame(lightViewProjection: .identity(), isEnabled: false, lightIndex: 0)
        }

        let directionalLight = submission.lights[lightIndex]
        let lightDirection = sanitizedLightDirection(directionalLight.direction)
        let sceneCenter = sceneBounds.center
        let sceneSize = sceneBounds.max - sceneBounds.min
        let sceneRadius = max(sceneSize.length() * 0.5, 1.0)
        let eye = sceneCenter - lightDirection * max(sceneRadius * 2.5, 6.0)
        let up = abs(Vector3.dot(lightDirection, Vector3(0, 1, 0))) > 0.92
            ? Vector3(0, 0, 1)
            : Vector3(0, 1, 0)
        let lightView = Matrix4x4.lookAt(eye: eye, target: sceneCenter, up: up)
        let lightSpaceBounds = sceneBounds.transformed(by: lightView)
        let padding = max(sceneRadius * 0.08, 0.25)

        let left = lightSpaceBounds.min.x - padding
        let right = lightSpaceBounds.max.x + padding
        let bottom = lightSpaceBounds.min.y - padding
        let top = lightSpaceBounds.max.y + padding
        let nearDistance = max(0.01, -lightSpaceBounds.max.z - padding)
        let farDistance = max(nearDistance + 1.0, -lightSpaceBounds.min.z + padding)

        let lightProjection = orthographicProjection(
            left: left,
            right: right,
            bottom: bottom,
            top: top,
            near: nearDistance,
            far: farDistance
        )

        return MetalShadowFrame(lightViewProjection: lightProjection * lightView, isEnabled: true, lightIndex: lightIndex)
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

    private func sanitizedLightDirection(_ direction: Vector3) -> Vector3 {
        let normalized = direction.normalized()
        return normalized.length() > 0.0001 ? normalized : Vector3(0, -1, 0)
    }

    private func orthographicProjection(
        left: Float,
        right: Float,
        bottom: Float,
        top: Float,
        near: Float,
        far: Float
    ) -> Matrix4x4 {
        let safeWidth = max(right - left, 0.001)
        let safeHeight = max(top - bottom, 0.001)
        let safeDepth = max(far - near, 0.001)

        return Matrix4x4([
            2 / safeWidth, 0, 0, -(right + left) / safeWidth,
            0, 2 / safeHeight, 0, -(top + bottom) / safeHeight,
            0, 0, -1 / safeDepth, -near / safeDepth,
            0, 0, 0, 1
        ])
    }
}
