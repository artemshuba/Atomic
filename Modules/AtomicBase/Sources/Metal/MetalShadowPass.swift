import Metal
import simd

/// Directional shadow pass with live and snapshot-backed entry points.
///
/// Snapshot-backed frame construction and rendering are nonisolated so shadow command encoding can
/// run on the render worker after frame capture. Live submission entry points remain `@MainActor`.
final class MetalShadowPass: @unchecked Sendable {
    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    /// A 2D array depth texture — one slice per cascade.
    private(set) var depthTexture: MTLTexture?
    private var mapSize = 0
    private var cascadeCount = 1

    /// Logarithmic/uniform split blend for cascade distances (1 = fully logarithmic). A moderate
    /// blend packs some resolution near the camera while keeping the cascades close enough in size
    /// that the density step at a seam stays small (the shader also cross-fades across seams).
    private static let splitLambda: Float = 0.5

    init(device: MTLDevice) {
        self.device = device
    }

    @MainActor
    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
    }

    func updateMapSize(_ mapSize: Int, cascadeCount: Int) {
        self.mapSize = mapSize
        self.cascadeCount = max(1, min(RendererShadowSettings.maxCascades, cascadeCount))

        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .depth32Float
        descriptor.width = mapSize
        descriptor.height = mapSize
        descriptor.arrayLength = self.cascadeCount
        descriptor.mipmapLevelCount = 1
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        depthTexture = device.makeTexture(descriptor: descriptor)
    }

    /// Builds the cascaded shadow frame: splits the camera frustum (clamped to the scene) into
    /// cascades and fits a stabilized light frustum to each, reusing `DirectionalShadowFitting`.
    /// Index of the directional light that casts the cascaded shadow: the first directional that
    /// opts in via `castsShadows`, else the first directional at all. The fallback keeps existing
    /// single-sun scenes (which never set the flag) working, while letting a scene with several
    /// directional lights choose which one casts — consistent with how point/spot honor `castsShadows`.
    static func directionalShadowCasterIndex(in lights: [RenderLight]) -> Int? {
        lights.firstIndex(where: { $0.type == .directional && $0.castsShadows })
            ?? lights.firstIndex(where: { $0.type == .directional })
    }

    @MainActor
    func makeFrame(from submission: SceneRenderSubmission, camera: CameraComponent) -> MetalShadowFrame {
        guard let lightIndex = Self.directionalShadowCasterIndex(in: submission.lights),
              let sceneBounds = shadowSceneBounds(from: submission.shadowItems)
        else {
            return .disabled
        }
        let lightDirection = submission.lights[lightIndex].direction

        let view = camera.viewMatrix
        let inverseView = view.inverse
        let inverseViewProjection = (camera.projectionMatrix * view).inverse
        let cameraPosition = transformPoint(Vector3(0, 0, 0), by: inverseView)
        let cameraForward = transformDirection(Vector3(0, 0, -1), by: inverseView).normalized()

        let cameraNear = max(camera.near, 0.001)
        let cameraFar = max(camera.far, cameraNear + 1)

        // Clamp the shadow far distance to the scene so cascades stay tight to real geometry
        // (the camera far plane can sit far beyond anything that casts).
        var sceneFar = cameraNear
        for corner in sceneBounds.corners {
            sceneFar = max(sceneFar, Vector3.dot(corner - cameraPosition, cameraForward))
        }
        let shadowFar = min(cameraFar, max(sceneFar + 0.5, cameraNear + 1))

        let count = max(1, min(RendererShadowSettings.maxCascades, cascadeCount))
        let splits = DirectionalShadowFitting.cascadeSplitDistances(
            near: cameraNear, far: shadowFar, count: count, lambda: Self.splitLambda
        )
        let frustumCorners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: inverseViewProjection)

        var cascadeViewProjections: [Matrix4x4] = []
        var cascadeSplitDepths: [Float] = []
        var cascadeTexelWorldSizes: [Float] = []
        var sliceNear = cameraNear
        for index in 0..<count {
            let sliceFar = splits[index]
            let sliceCorners = DirectionalShadowFitting.frustumSliceCorners(
                frustumCorners: frustumCorners, near: cameraNear, far: cameraFar,
                sliceNear: sliceNear, sliceFar: sliceFar
            )
            let fit = DirectionalShadowFitting.fitStableCascade(
                sliceCorners: sliceCorners, casterBounds: sceneBounds,
                lightDirection: lightDirection, mapSize: mapSize
            )
            cascadeViewProjections.append(fit?.viewProjection ?? .identity())
            cascadeTexelWorldSizes.append(fit?.worldUnitsPerTexel ?? 1)
            cascadeSplitDepths.append(sliceFar)
            sliceNear = sliceFar
        }

        return MetalShadowFrame(
            cascadeViewProjections: cascadeViewProjections,
            cascadeSplitDepths: cascadeSplitDepths,
            cascadeTexelWorldSizes: cascadeTexelWorldSizes,
            cameraForward: cameraForward,
            isEnabled: true,
            lightIndex: lightIndex
        )
    }

    func makeFrame(from snapshot: RenderFrameSnapshot) -> MetalShadowFrame {
        guard let lightIndex = Self.directionalShadowCasterIndex(in: snapshot.lights),
              let sceneBounds = shadowSceneBounds(from: snapshot.shadowItems)
        else {
            return .disabled
        }
        let lightDirection = snapshot.lights[lightIndex].direction

        let camera = snapshot.camera
        let inverseViewProjection = camera.viewProjectionMatrix.inverse
        let cameraPosition = camera.position
        let cameraForward = camera.forward.normalized()

        let cameraNear = max(camera.nearClip, 0.001)
        let cameraFar = max(camera.farClip, cameraNear + 1)

        var sceneFar = cameraNear
        for corner in sceneBounds.corners {
            sceneFar = max(sceneFar, Vector3.dot(corner - cameraPosition, cameraForward))
        }
        let shadowFar = min(cameraFar, max(sceneFar + 0.5, cameraNear + 1))

        let count = max(1, min(RendererShadowSettings.maxCascades, cascadeCount))
        let splits = DirectionalShadowFitting.cascadeSplitDistances(
            near: cameraNear, far: shadowFar, count: count, lambda: Self.splitLambda
        )
        let frustumCorners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: inverseViewProjection)

        var cascadeViewProjections: [Matrix4x4] = []
        var cascadeSplitDepths: [Float] = []
        var cascadeTexelWorldSizes: [Float] = []
        var sliceNear = cameraNear
        for index in 0..<count {
            let sliceFar = splits[index]
            let sliceCorners = DirectionalShadowFitting.frustumSliceCorners(
                frustumCorners: frustumCorners, near: cameraNear, far: cameraFar,
                sliceNear: sliceNear, sliceFar: sliceFar
            )
            let fit = DirectionalShadowFitting.fitStableCascade(
                sliceCorners: sliceCorners, casterBounds: sceneBounds,
                lightDirection: lightDirection, mapSize: mapSize
            )
            cascadeViewProjections.append(fit?.viewProjection ?? .identity())
            cascadeTexelWorldSizes.append(fit?.worldUnitsPerTexel ?? 1)
            cascadeSplitDepths.append(sliceFar)
            sliceNear = sliceFar
        }

        return MetalShadowFrame(
            cascadeViewProjections: cascadeViewProjections,
            cascadeSplitDepths: cascadeSplitDepths,
            cascadeTexelWorldSizes: cascadeTexelWorldSizes,
            cameraForward: cameraForward,
            isEnabled: true,
            lightIndex: lightIndex
        )
    }

    @MainActor
    func render(
        submission: SceneRenderSubmission,
        shadowFrame: MetalShadowFrame,
        settings: RendererShadowSettings,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline,
              let depthState,
              let depthTexture
        else { return }

        // One depth-only pass per cascade, each rendering the casters into its array slice.
        for (cascade, cascadeViewProjection) in shadowFrame.cascadeViewProjections.enumerated() {
            guard cascade < depthTexture.arrayLength else { break }

            let descriptor = MTLRenderPassDescriptor()
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.slice = cascade
            descriptor.depthAttachment.loadAction = .clear
            descriptor.depthAttachment.storeAction = .store
            descriptor.depthAttachment.clearDepth = 1.0

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setFrontFacing(.counterClockwise)
            // Two-sided casting (no culling): thin geometry can detach shadows when only one face
            // casts. Acne is controlled by the depth/normal bias instead, kept small so it doesn't
            // leak light at concave joints.
            encoder.setCullMode(.none)
            encoder.setViewport(MTLViewport(
                originX: 0,
                originY: 0,
                width: Double(settings.mapSize),
                height: Double(settings.mapSize),
                znear: 0,
                zfar: 1
            ))

            var cascadeVP = cascadeViewProjection.metalSIMD
            encoder.setVertexBytes(&cascadeVP, length: MemoryLayout<simd_float4x4>.stride, index: 1)

            for item in submission.shadowItems where castsShadow(item) {
                drawShadowMesh(item: item, encoder: encoder, resourceCache: resourceCache, stats: &stats)
            }

            encoder.endEncoding()
        }
    }

    func render(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        settings: RendererShadowSettings,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline,
              let depthState,
              let depthTexture
        else { return }

        // One depth-only pass per cascade, each rendering the frozen caster snapshot into its array slice.
        for (cascade, cascadeViewProjection) in shadowFrame.cascadeViewProjections.enumerated() {
            guard cascade < depthTexture.arrayLength else { break }

            let descriptor = MTLRenderPassDescriptor()
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.slice = cascade
            descriptor.depthAttachment.loadAction = .clear
            descriptor.depthAttachment.storeAction = .store
            descriptor.depthAttachment.clearDepth = 1.0

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setFrontFacing(.counterClockwise)
            // Two-sided casting (no culling): thin geometry can detach shadows when only one face
            // casts. Acne is controlled by the depth/normal bias instead, kept small so it doesn't
            // leak light at concave joints.
            encoder.setCullMode(.none)
            encoder.setViewport(MTLViewport(
                originX: 0,
                originY: 0,
                width: Double(settings.mapSize),
                height: Double(settings.mapSize),
                znear: 0,
                zfar: 1
            ))

            var cascadeVP = cascadeViewProjection.metalSIMD
            encoder.setVertexBytes(&cascadeVP, length: MemoryLayout<simd_float4x4>.stride, index: 1)

            for item in snapshot.shadowItems where castsShadow(item) {
                drawShadowMesh(item: item, encoder: encoder, resourceCache: resourceCache, stats: &stats)
            }

            encoder.endEncoding()
        }
    }

    private func transformPoint(_ point: Vector3, by matrix: Matrix4x4) -> Vector3 {
        let p = matrix * Vector4(point.x, point.y, point.z, 1)
        return Vector3(p.x, p.y, p.z)
    }

    private func transformDirection(_ direction: Vector3, by matrix: Matrix4x4) -> Vector3 {
        let d = matrix * Vector4(direction.x, direction.y, direction.z, 0)
        return Vector3(d.x, d.y, d.z)
    }

    @MainActor
    private func drawShadowMesh(
        item: RenderItem,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        encoder.setCullMode(.none) // Two-sided: thin walls would peter-pan under front-face culling.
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
                indexType: .uint32,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0
            )
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
    }

    private func drawShadowMesh(
        item: RasterRenderItemSnapshot,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard item.vertexCount > 0 else { return }

        encoder.setCullMode(.none) // Two-sided: thin walls would peter-pan under front-face culling.
        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)

        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: buffers.indexCount,
                indexType: .uint32,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0
            )
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
    }

    @MainActor
    private func shadowSceneBounds(from items: [RenderItem]) -> AxisAlignedBoundingBox? {
        let points = items
            .filter(castsShadow)
            .compactMap(\.worldBounds)
            .flatMap(\.corners)
        return AxisAlignedBoundingBox.enclosing(points: points)
    }

    private func shadowSceneBounds(from items: [RasterRenderItemSnapshot]) -> AxisAlignedBoundingBox? {
        let points = items
            .filter(castsShadow)
            .compactMap(\.worldBounds)
            .flatMap(\.corners)
        return AxisAlignedBoundingBox.enclosing(points: points)
    }

    @MainActor
    private func castsShadow(_ item: RenderItem) -> Bool {
        if (item.material?.rasterTransmission ?? 0) > 0.001 {
            return false
        }
        switch item.material {
        case let material as BasicMaterial:
            return material.lightingEnabled && !material.isEmissive
        case let material as TextureMaterial:
            return material.lightingEnabled
        case let material as GridMaterial:
            return material.lightingEnabled
        case let material as ShaderMaterial:
            return material.fallbackLightingEnabled && !material.fallbackIsEmissive
        case _ as PortalBackdropMaterial:
            return false
        case nil:
            return true
        default:
            return true
        }
    }

    private func castsShadow(_ item: RasterRenderItemSnapshot) -> Bool {
        if item.material.rasterTransmission > 0.001 {
            return false
        }
        switch item.material {
        case .basic(let material):
            return material.lightingEnabled && !material.isEmissive
        case .texture(let material):
            return material.lightingEnabled
        case .grid(let material):
            return material.lightingEnabled
        case .shader(let material):
            return material.fallback.lightingEnabled && !material.fallback.isEmissive
        case .portalBackdrop:
            return false
        case .fallback:
            return true
        }
    }

}
