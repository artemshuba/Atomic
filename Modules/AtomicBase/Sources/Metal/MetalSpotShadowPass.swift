import Foundation
import Metal
import simd

/// Perspective shadow maps for shadow-casting spot lights. Each light renders the casters' depth
/// from its own perspective frustum (FOV = 2×outer cone) into one slice of a `depth2d_array`; the
/// forward pass projects fragments with the same view-projection and PCF-compares depth (see
/// `sample_spot_shadow`). This reuses the directional shadow's depth-only pipeline (`v_shadow`).
///
/// Snapshot-backed rendering is nonisolated for the render worker migration. The pass mutates its
/// depth array and latest slice matrices, so renderer code must serialize access.
final class MetalSpotShadowPass: @unchecked Sendable {
    /// A resolved shadow-casting spot light: where it is, where it points, and which slice it owns.
    struct Light {
        var position: Vector3
        var direction: Vector3
        var range: Float
        var outerConeAngle: Float
        var slice: Int
    }

    /// Maximum simultaneous spot-light shadows (one map slice each) — the configured budget, fixed
    /// at init because the depth array is allocated at this size and never above 4 (the shader's
    /// `FrameUniforms.spotShadowViewProj[4]`). See
    /// ``RendererShadowSettings/maxSpotShadowLights-swift.property`` for configuration and
    /// oversubscription behavior.
    let maxLights: Int

    private let device: MTLDevice
    private var mapSize: Int
    private var pipeline: MTLRenderPipelineState?
    /// Alpha-tested variant used only for masked casters.
    private var cutoutPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private(set) var depthArray: MTLTexture?

    /// When true, a slice is redrawn only when its light's pose, range, cone or the shadow-caster set
    /// changed since it was drawn, so static spot and area lights cost nothing per frame.
    var cacheStaticShadows = false
    /// What each slice currently holds, for the static-shadow cache.
    private var sliceContent: [SliceContent?]

    /// The inputs a slice's depth was drawn from. Two lights with equal inputs draw equal maps, so the
    /// light's identity is not needed.
    private struct SliceContent: Equatable {
        var position: Vector3
        var direction: Vector3
        var range: Float
        var outerConeAngle: Float
        var generation: UInt64
    }

    /// The per-slice perspective view-projections produced by the most recent `render`, indexed by
    /// slice (identity for unused slots). The renderer copies these into `FrameUniforms` so the
    /// forward pass can project fragments into each spot's map.
    private(set) var sliceViewProjections: [Matrix4x4] = []

    /// 1 / mapSize, so the shader can size its PCF kernel in texels.
    var texelSize: Float { 1.0 / Float(mapSize) }

    /// Map resolution, for host shadow diagnostics.
    var mapResolution: Int { mapSize }

    init(device: MTLDevice, mapSize: Int = 1024, maxLights: Int = RendererShadowSettings.maxSpotShadowLights) {
        self.device = device
        self.mapSize = mapSize
        self.maxLights = max(1, min(RendererShadowSettings.maxSpotShadowLights, maxLights))
        self.sliceContent = [SliceContent?](repeating: nil, count: self.maxLights)
    }

    /// A failed command cannot seed static-shadow reuse on the next successful frame.
    func invalidateCachedContents() {
        for index in sliceContent.indices { sliceContent[index] = nil }
    }

    func configure(library: MTLLibrary) throws {
        // The spot map is depth-only from a single perspective frustum — the directional shadow's
        // depth pipeline (`v_shadow`, depth32Float, no fragment shader) is exactly what it needs.
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        cutoutPipeline = try MetalPipelineFactory.makeShadowCutoutPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
    }

    /// Changes the map resolution (e.g. when the host switches quality preset). Drops the texture so
    /// `ensureTextures` reallocates at the new size on the next frame with a shadow-casting spot.
    func updateResolution(_ mapSize: Int) {
        guard mapSize != self.mapSize else { return }
        self.mapSize = mapSize
        depthArray = nil
        invalidateCachedContents()
    }

    /// Allocates the depth array on first use, so scenes with no shadow-casting spot light cost no
    /// shadow memory (the common case — lights default to non-casting).
    private func ensureTextures() {
        guard depthArray == nil else { return }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .depth32Float
        descriptor.width = mapSize
        descriptor.height = mapSize
        descriptor.arrayLength = maxLights
        descriptor.mipmapLevelCount = 1
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        depthArray = device.makeTexture(descriptor: descriptor)
    }

    @MainActor
    func render(
        submission: SceneRenderSubmission,
        lights: [Light],
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline, let depthState, !lights.isEmpty else {
            sliceViewProjections = []
            return
        }
        ensureTextures()
        guard let depthArray else { sliceViewProjections = []; return }

        var viewProjections = [Matrix4x4](repeating: .identity(), count: maxLights)

        for light in lights where light.slice >= 0 && light.slice < maxLights {
            let viewProjection = viewProjection(for: light)
            viewProjections[light.slice] = viewProjection
            // The spot pass has no static-shadow cache (unlike the point pass), so every active slice
            // re-renders every frame; the counter surfaces that cost instead of hiding it. If a spot
            // static-shadow cache is added later, guard this the same way the point pass does.
            stats.spotShadowRerenderCount += 1

            let descriptor = MTLRenderPassDescriptor()
            descriptor.depthAttachment.texture = depthArray
            descriptor.depthAttachment.slice = light.slice
            descriptor.depthAttachment.loadAction = .clear
            descriptor.depthAttachment.storeAction = .store
            descriptor.depthAttachment.clearDepth = 1.0

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setFrontFacing(.counterClockwise)
            encoder.setCullMode(.none) // Two-sided: thin walls would peter-pan under front-face culling.
            encoder.setViewport(MTLViewport(
                originX: 0, originY: 0, width: Double(mapSize), height: Double(mapSize), znear: 0, zfar: 1
            ))

            var lightViewProjection = viewProjection.metalSIMD
            encoder.setVertexBytes(&lightViewProjection, length: MemoryLayout<simd_float4x4>.stride, index: 1)
            var clipEquation = GPUSectionCutEquations(submission.clipPlane)
            encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)
            let hasClipPlane = submission.clipPlane != nil

            for item in submission.shadowItems where castsShadow(item) {
                drawMesh(
                    item: item,
                    participatesInClip: participatesInClip(item, hasClipPlane: hasClipPlane),
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
            }
            encoder.endEncoding()
        }

        sliceViewProjections = viewProjections
    }

    func render(
        snapshot: RenderFrameSnapshot,
        lights: [Light],
        casterGeneration: UInt64 = 0,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline, let depthState, !lights.isEmpty else {
            sliceViewProjections = []
            return
        }
        ensureTextures()
        guard let depthArray else { sliceViewProjections = []; return }

        var viewProjections = [Matrix4x4](repeating: .identity(), count: maxLights)

        for light in lights where light.slice >= 0 && light.slice < maxLights {
            let viewProjection = viewProjection(for: light)
            viewProjections[light.slice] = viewProjection
            let content = SliceContent(position: light.position, direction: light.direction, range: light.range,
                                       outerConeAngle: light.outerConeAngle, generation: casterGeneration)
            if cacheStaticShadows, sliceContent[light.slice] == content {
                continue
            }
            sliceContent[light.slice] = content
            // Counts real redraws: with the cache on, a static scene reaches here only on its first frame.
            stats.spotShadowRerenderCount += 1

            let descriptor = MTLRenderPassDescriptor()
            descriptor.depthAttachment.texture = depthArray
            descriptor.depthAttachment.slice = light.slice
            descriptor.depthAttachment.loadAction = .clear
            descriptor.depthAttachment.storeAction = .store
            descriptor.depthAttachment.clearDepth = 1.0

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setFrontFacing(.counterClockwise)
            encoder.setCullMode(.none) // Two-sided: thin walls would peter-pan under front-face culling.
            encoder.setViewport(MTLViewport(
                originX: 0, originY: 0, width: Double(mapSize), height: Double(mapSize), znear: 0, zfar: 1
            ))

            var lightViewProjection = viewProjection.metalSIMD
            encoder.setVertexBytes(&lightViewProjection, length: MemoryLayout<simd_float4x4>.stride, index: 1)
            var clipEquation = GPUSectionCutEquations(snapshot.clipPlane)
            encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)
            let hasClipPlane = snapshot.clipPlane != nil

            // Same caster rule as the directional and point passes (`RasterRenderItemHot.castsShadow`):
            // `MeshComponent.castsShadows` decides, and only transmissive surfaces and portal
            // backdrops are dropped. Emissive and unlit solids cast — a light-proxy mesh that should
            // not shadow its own light opts out with `castsShadows = false`.
            let shadowItems = snapshot.shadowItems
            // Masked casters swap to the alpha-tested pipeline; the tracker keeps an all-opaque slice
            // at its single original pipeline bind.
            var boundPipeline = ObjectIdentifier(pipeline)
            // One memo per encoder: a fresh slice encoder starts with nothing bound.
            var cutoutState = MetalAlphaCutoutEncoderState()
            for item in shadowItems.hot where item.castsShadow {
                selectPipeline(
                    for: item,
                    cold: shadowItems.cold,
                    opaquePipeline: pipeline,
                    boundPipeline: &boundPipeline,
                    cutoutState: &cutoutState,
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
                drawMesh(
                    item: item,
                    cold: shadowItems.cold,
                    participatesInClip: participatesInClip(item, hasClipPlane: hasClipPlane),
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
            }
            encoder.endEncoding()
        }

        sliceViewProjections = viewProjections
    }

    /// A standard perspective view-projection looking from the spot along its axis. Rendering and
    /// sampling both use this exact matrix, so any orthonormal cone basis is fine.
    private func viewProjection(for light: Light) -> Matrix4x4 {
        let forward = safeForward(light.direction)
        let reference: Vector3 = abs(forward.y) < 0.999 ? Vector3(0, 1, 0) : Vector3(1, 0, 0)
        let right = Vector3.cross(reference, forward).normalized()
        let up = Vector3.cross(forward, right)

        let near: Float = 0.05
        let far = max(light.range, near + 0.1)
        // FOV spans the full cone; clamp away from a degenerate ~180° frustum.
        let fovY = min(max(2 * light.outerConeAngle, 0.2), 2.79)
        let projection = perspective(fovYRadians: fovY, aspect: 1, near: near, far: far)
        return projection * view(eye: light.position, right: right, up: up, forward: forward)
    }

    private func safeForward(_ direction: Vector3) -> Vector3 {
        let length = sqrt(Vector3.dot(direction, direction))
        return length > 0.0001 ? direction.normalized() : Vector3(0, -1, 0)
    }

    /// World→camera view matrix for a camera at `eye` whose world axes are `right` (screen +x),
    /// `up` (screen +y), and `forward` into the scene (camera looks down its own −Z).
    private func view(eye: Vector3, right: Vector3, up: Vector3, forward: Vector3) -> Matrix4x4 {
        Matrix4x4([
            right.x,    right.y,    right.z,    -Vector3.dot(right, eye),
            up.x,       up.y,       up.z,       -Vector3.dot(up, eye),
            -forward.x, -forward.y, -forward.z,  Vector3.dot(forward, eye),
            0,          0,          0,           1
        ])
    }

    /// Row-major perspective mapping `[near, far]` into Metal's `z ∈ [0, 1]` clip range.
    private func perspective(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> Matrix4x4 {
        let f = 1 / tan(fovYRadians / 2)
        let zRange = near - far
        return Matrix4x4([
            f / aspect, 0, 0, 0,
            0, f, 0, 0,
            0, 0, far / zRange, (far * near) / zRange,
            0, 0, -1, 0
        ])
    }

    /// The live-submission twin of `RasterRenderItemHot.castsShadow`, matching the directional and
    /// point passes: only transmissive surfaces and portal backdrops are dropped.
    @MainActor
    private func castsShadow(_ item: RenderItem) -> Bool {
        if (item.material?.rasterTransmission ?? 0) > 0.001 {
            return false
        }
        return !(item.material is PortalBackdropMaterial)
    }

    /// Whether a caster is cut by the plane: a plane exists, the item is not opted out, and it is not
    /// a background-layer mesh (background is excluded from the cut by default).
    private func participatesInClip(_ item: RenderItem, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
    }

    private func participatesInClip(_ item: RasterRenderItemHot, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
    }

    @MainActor
    private func drawMesh(
        item: RenderItem,
        participatesInClip: Bool,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        let transforms = item.copyTransforms

        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster draws each of its instances in turn.
        for transform in transforms {
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0
                )
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
        }
    }

    /// Selects the opaque or alpha-tested caster pipeline for one item (see `MetalShadowPass`).
    private func selectPipeline(
        for item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        opaquePipeline: MTLRenderPipelineState,
        boundPipeline: inout ObjectIdentifier,
        cutoutState: inout MetalAlphaCutoutEncoderState,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        var cutout: MetalAlphaCutoutBinding?
        if item.isAlphaCutout, cutoutPipeline != nil, cold.indices.contains(item.coldIndex) {
            cutout = MetalAlphaCutout.binding(
                for: cold[item.coldIndex].material,
                resourceCache: resourceCache,
                stats: &stats
            )
        }
        let pipelineForItem = cutout != nil ? (cutoutPipeline ?? opaquePipeline) : opaquePipeline
        if boundPipeline != ObjectIdentifier(pipelineForItem) {
            encoder.setRenderPipelineState(pipelineForItem)
            boundPipeline = ObjectIdentifier(pipelineForItem)
        }
        if let cutout {
            cutoutState.bind(cutout, on: encoder)
        }
    }

    private func drawMesh(
        item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        participatesInClip: Bool,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard item.vertexCount > 0 else { return }

        let transforms = cold.indices.contains(item.coldIndex)
            ? cold[item.coldIndex].copyTransforms(hot: item) : [(item.worldMatrix, item.normalMatrix)]

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster draws each of its instances in turn.
        for transform in transforms {
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0
                )
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
        }
    }
}
