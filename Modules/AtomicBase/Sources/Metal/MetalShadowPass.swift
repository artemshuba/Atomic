// atomic-feature: lighting.shadows

import Metal
import simd

/// Directional shadow pass with live and snapshot-backed entry points.
///
/// Snapshot-backed frame construction and rendering are nonisolated so shadow command encoding can
/// run on the render worker after frame capture. Live submission entry points remain `@MainActor`.
final class MetalShadowPass: @unchecked Sendable {
    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    /// Alpha-tested variant used only for masked casters; `nil` keeps them on the opaque pipeline.
    private var cutoutPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    /// A 2D array depth texture — one slice per cascade.
    private(set) var depthTexture: MTLTexture?
    private var mapSize = 0
    private(set) var cascadeCount = 1
    /// Caster draw-uniform records, slot-isolated like the forward ring so a cascade never rewrites a
    /// slot the GPU is still reading.
    private let drawUniformRing: MetalDrawUniformRing
    /// Reused across cascades and frames so run planning allocates nothing per cascade.
    private var instanceRuns: [RasterInstanceBatchRun] = []
    /// Per-cascade caster mask over the snapshot's shadow items, reused across cascades and frames.
    private var cascadeCasters: [Bool] = []
    /// When `false`, cascades encode one draw per caster instead of instanced runs — the
    /// pre-optimization behavior. Kept as a switch so a same-session interleaved A/B can measure the
    /// two encodings under identical load, and as a
    /// safety valve if a batching defect is ever suspected. Default `true`.
    var usesInstancedSubmission = true
    /// When `false`, every cascade draws every caster (the behavior before per-cascade culling). A
    /// test/diagnostic switch for parity and A/B checks; default `true`.
    var cullsCastersPerCascade = true

    /// Logarithmic/uniform split blend for cascade distances (1 = fully logarithmic). A moderate
    /// blend packs some resolution near the camera while keeping the cascades close enough in size
    /// that the density step at a seam stays small (the shader also cross-fades across seams).
    private static let splitLambda: Float = 0.5

    /// What the cascades keep between frames so that their texels keep their world size while the
    /// camera moves (`DirectionalShadowFitting.fitCascades`). Both frame builders run serially on the
    /// renderer's main actor, the live frame and an offscreen still alike; a still that follows a
    /// live view starts from that view's cascades, which only ever makes them larger than needed.
    private var cascadeHistory = DirectionalShadowFitting.CascadeHistory()

    init(device: MTLDevice, frameSlotCount: Int = MetalDrawUniformRing.defaultFrameSlotCount) {
        self.device = device
        self.drawUniformRing = MetalDrawUniformRing(device: device, frameSlotCount: frameSlotCount)
    }

    @MainActor
    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        cutoutPipeline = try MetalPipelineFactory.makeShadowCutoutPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
    }

    func updateMapSize(_ mapSize: Int, cascadeCount: Int) {
        self.mapSize = mapSize
        self.cascadeCount = max(1, min(RendererShadowSettings.maxCascades, cascadeCount))
        cascadeHistory = DirectionalShadowFitting.CascadeHistory()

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
    /// The directional light that owns the (single) cascaded shadow map this frame: the **strongest**
    /// shadow-casting directional by perceived power (`intensity × max color channel`), falling back
    /// to the first directional when none casts. Strongest-wins is deterministic and order-independent
    /// — with "first casting in submission order" a dim casting fill added after the sun silently
    /// stole the sun's shadows. Ties keep the earlier light, so a
    /// scene with equal-power casters stays stable frame to frame.
    static func directionalShadowCasterIndex(in lights: [RenderLight]) -> Int? {
        var strongestIndex: Int?
        var strongestPower = -Float.greatestFiniteMagnitude
        for (index, light) in lights.enumerated() where light.type == .directional && light.castsShadows {
            let power = light.intensity * max(light.color.x, max(light.color.y, light.color.z))
            if power > strongestPower {
                strongestPower = power
                strongestIndex = index
            }
        }
        return strongestIndex ?? lights.firstIndex(where: { $0.type == .directional })
    }

    /// Shadow-casting directionals submitted this frame. Only one can own the cascaded map (see
    /// ``directionalShadowCasterIndex(in:)``); the rest render **unshadowed**, so diagnostics surface
    /// this count for hosts to warn on.
    static func directionalShadowCasterCount(in lights: [RenderLight]) -> Int {
        lights.reduce(0) { $0 + ($1.type == .directional && $1.castsShadows ? 1 : 0) }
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
        // (the camera far plane can sit far beyond anything that casts), but far enough for the
        // shadows the casters throw onto the visible receivers behind them.
        let sceneFar = Self.coveredDepth(
            casterBounds: sceneBounds, receiverBounds: shadowReceiverBounds(from: submission.renderItems),
            lightDirection: lightDirection, inverseViewProjection: inverseViewProjection,
            cameraPosition: cameraPosition, cameraForward: cameraForward, cameraNear: cameraNear)

        let layout = DirectionalShadowFitting.fitCascades(
            inverseViewProjection: inverseViewProjection, cameraNear: cameraNear, cameraFar: cameraFar,
            reach: sceneFar, casterBounds: sceneBounds, lightDirection: lightDirection, mapSize: mapSize,
            count: max(1, min(RendererShadowSettings.maxCascades, cascadeCount)), lambda: Self.splitLambda,
            history: &cascadeHistory)

        return MetalShadowFrame(
            cascadeViewProjections: layout.viewProjections,
            cascadeSplitDepths: layout.splitDepths,
            cascadeTexelWorldSizes: layout.texelWorldSizes,
            cameraForward: cameraForward,
            isEnabled: true,
            lightIndex: lightIndex
        )
    }

    func makeFrame(from snapshot: RenderFrameSnapshot) -> MetalShadowFrame {
        guard let lightIndex = Self.directionalShadowCasterIndex(in: snapshot.lights),
              let sceneBounds = shadowSceneBounds(from: snapshot.shadowItems.hot)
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

        // Tight to the casters, but far enough for the shadows they throw onto visible receivers
        // (see `DirectionalShadowFitting.shadowReach`).
        let sceneFar = Self.coveredDepth(
            casterBounds: sceneBounds, receiverBounds: shadowReceiverBounds(from: snapshot.visibleItems.hot),
            lightDirection: lightDirection, inverseViewProjection: inverseViewProjection,
            cameraPosition: cameraPosition, cameraForward: cameraForward, cameraNear: cameraNear)

        let layout = DirectionalShadowFitting.fitCascades(
            inverseViewProjection: inverseViewProjection, cameraNear: cameraNear, cameraFar: cameraFar,
            reach: sceneFar, casterBounds: sceneBounds, lightDirection: lightDirection, mapSize: mapSize,
            count: max(1, min(RendererShadowSettings.maxCascades, cascadeCount)), lambda: Self.splitLambda,
            history: &cascadeHistory)

        return MetalShadowFrame(
            cascadeViewProjections: layout.viewProjections,
            cascadeSplitDepths: layout.splitDepths,
            cascadeTexelWorldSizes: layout.texelWorldSizes,
            cameraForward: cameraForward,
            isEnabled: true,
            lightIndex: lightIndex
        )
    }

    /// How far along the view the cascades must reach: the farthest shadow the casters throw onto the
    /// receivers (`DirectionalShadowFitting.shadowReach`), but no farther than the farthest receiver
    /// point the camera can see (`DirectionalShadowFitting.visibleDepthRange`). A caster beyond that
    /// depth whose shadow falls on a visible receiver still reaches the map: each cascade's light
    /// frustum extends toward the light to every caster.
    static func coveredDepth(casterBounds: AxisAlignedBoundingBox, receiverBounds: AxisAlignedBoundingBox?,
                             lightDirection: Vector3, inverseViewProjection: Matrix4x4,
                             cameraPosition: Vector3, cameraForward: Vector3, cameraNear: Float) -> Float {
        var depth = DirectionalShadowFitting.shadowReach(
            casterBounds: casterBounds, receiverBounds: receiverBounds,
            lightDirection: lightDirection, cameraPosition: cameraPosition, cameraForward: cameraForward)
        if let receiverBounds,
           let visible = DirectionalShadowFitting.visibleDepthRange(
               frustumCorners: DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: inverseViewProjection),
               cameraPosition: cameraPosition, cameraForward: cameraForward, bounds: receiverBounds) {
            depth = min(depth, visible.upperBound)
        }
        return max(cameraNear, depth)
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

            let frustum = Frustum(viewProjectionMatrix: cascadeViewProjection)
            var casters: [RenderItem] = []
            for item in submission.shadowItems where castsShadow(item) {
                guard !cullsCastersPerCascade || (item.worldBounds.map(frustum.intersects) ?? true) else {
                    stats.shadowCascadeCulledCasterCount += 1
                    continue
                }
                casters.append(item)
            }
            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
            // A cascade no caster reaches only clears its slice (no state bound for no draw).
            guard !casters.isEmpty else {
                encoder.endEncoding()
                continue
            }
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
            var clipEquation = clipPlaneEquation(submission.clipPlane)
            encoder.setVertexBytes(&clipEquation, length: MemoryLayout<SIMD4<Float>>.stride, index: 3)

            for item in casters {
                drawShadowMesh(
                    item: item,
                    participatesInClip: shadowItemParticipatesInClip(item, hasClipPlane: submission.clipPlane != nil),
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
            }

            encoder.endEncoding()
        }
    }

    func render(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        settings: RendererShadowSettings,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline,
              let depthState,
              let depthTexture
        else { return }

        // The caster uniforms do not depend on the cascade, so they are uploaded once and every cascade
        // draws from the same immutable records. `nil` (no eligible caster, or a ring allocation that
        // could not grow) falls back to the scalar path below rather than dropping shadows.
        let instanceBinding = prepareShadowInstanceFrame(
            items: snapshot.shadowItems,
            hasClipPlane: snapshot.clipPlane != nil,
            frameSlot: frameSlot,
            stats: &stats
        )

        // One depth-only pass per cascade, each rendering the frozen caster snapshot into its array slice.
        for (cascade, cascadeViewProjection) in shadowFrame.cascadeViewProjections.enumerated() {
            guard cascade < depthTexture.arrayLength else { break }

            let descriptor = MTLRenderPassDescriptor()
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.slice = cascade
            descriptor.depthAttachment.loadAction = .clear
            descriptor.depthAttachment.storeAction = .store
            descriptor.depthAttachment.clearDepth = 1.0

            Self.fillCascadeCasters(items: snapshot.shadowItems.hot,
                                    viewProjection: cullsCastersPerCascade ? cascadeViewProjection : nil,
                                    into: &cascadeCasters, stats: &stats)
            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
            // A cascade no caster reaches only clears its slice: binding its state for no draw would be
            // an unused binding under strict Metal validation.
            guard cascadeCasters.contains(true) else {
                encoder.endEncoding()
                continue
            }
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
            var clipEquation = clipPlaneEquation(snapshot.clipPlane)
            encoder.setVertexBytes(&clipEquation, length: MemoryLayout<SIMD4<Float>>.stride, index: 3)

            // Tracks which pipeline is currently set so a cascade with no cutout caster issues
            // exactly the one `setRenderPipelineState` it always did.
            var boundPipeline = ObjectIdentifier(pipeline)
            // One memo per encoder: a fresh cascade encoder starts with nothing bound.
            var cutoutState = MetalAlphaCutoutEncoderState()
            if let instanceBinding {
                encodeInstancedCascade(
                    items: snapshot.shadowItems.hot,
                    cold: snapshot.shadowItems.cold,
                    casters: cascadeCasters,
                    binding: instanceBinding,
                    opaquePipeline: pipeline,
                    boundPipeline: &boundPipeline,
                    cutoutState: &cutoutState,
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
            } else {
                for (index, item) in snapshot.shadowItems.hot.enumerated() where cascadeCasters[index] {
                    selectShadowPipeline(
                        for: item,
                        cold: snapshot.shadowItems.cold,
                        opaquePipeline: pipeline,
                        boundPipeline: &boundPipeline,
                        cutoutState: &cutoutState,
                        encoder: encoder,
                        resourceCache: resourceCache,
                        stats: &stats
                    )
                    drawShadowMesh(
                        item: item,
                        cold: snapshot.shadowItems.cold,
                        participatesInClip: shadowItemParticipatesInClip(item, hasClipPlane: snapshot.clipPlane != nil),
                        encoder: encoder,
                        resourceCache: resourceCache,
                        stats: &stats
                    )
                }
            }

            encoder.endEncoding()
        }
    }

    /// Plane equation `(nx, ny, nz, -distance)` to bind for the shadow vertex's `clip_distance`, or
    /// `.zero` when no cut is active (the rasterizer then keeps every triangle).
    private func clipPlaneEquation(_ clipPlane: ClipPlane?) -> SIMD4<Float> {
        clipPlane?.equation ?? .zero
    }

    /// Whether a shadow caster is cut by the plane: only when a plane exists, the item is not opted
    /// out, and it is not a background-layer mesh (background is excluded from the cut by default).
    private func shadowItemParticipatesInClip(_ item: RenderItem, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
    }

    private func shadowItemParticipatesInClip(_ item: RasterRenderItemHot, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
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
        participatesInClip: Bool,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty,
              let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster draws each of its instances in turn.
        for transform in item.copyTransforms {
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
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
    }

    /// Uploads one immutable draw-uniform record per caster for this frame slot.
    ///
    /// The records are cascade-independent — a cascade only changes the view-projection bound at
    /// buffer 1 — so every cascade draws from this one upload instead of re-pushing per-item bytes
    /// `casters × cascades` times. Returns `nil` when there is nothing to batch or the ring could not
    /// grow, and the caller keeps the scalar path.
    private func prepareShadowInstanceFrame(
        items store: RasterRenderItemStore,
        hasClipPlane: Bool,
        frameSlot: Int,
        stats: inout RendererStats
    ) -> MetalDrawUniformRing.Binding? {
        let items = store.hot
        guard usesInstancedSubmission, !items.isEmpty else { return nil }
        // A manually assembled snapshot cannot safely index one immutable upload.
        guard store.hasContiguousInstanceRecords else { return nil }
        guard items.contains(where: { $0.castsShadow && ($0.isInstanceBatchEligible || $0.instanceCount > 1) })
        else { return nil }
        guard let binding = drawUniformRing.prepare(instanceCount: store.instanceRecordCount,
                                                    frameSlot: frameSlot) else {
            return nil
        }

        let destination = binding.buffer.contents().assumingMemoryBound(to: GPUDrawUniforms.self)
        store.writeDrawUniforms(to: destination) { item in
            SIMD4<Float>(shadowItemParticipatesInClip(item, hasClipPlane: hasClipPlane) ? 1 : 0, 0, 0, 0)
        }
        stats.shadowInstanceBufferByteCount = max(stats.shadowInstanceBufferByteCount, binding.usedByteCount)
        return binding
    }

    /// Encodes one cascade as instanced runs over the shared caster upload.
    private func encodeInstancedCascade(
        items: [RasterRenderItemHot],
        cold: [RasterRenderItemCold],
        casters: [Bool],
        binding: MetalDrawUniformRing.Binding,
        opaquePipeline: MTLRenderPipelineState,
        boundPipeline: inout ObjectIdentifier,
        cutoutState: inout MetalAlphaCutoutEncoderState,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        // A non-caster, or a caster outside this cascade, emits nothing and must split the run around
        // it, which is exactly the planner's exclusion contract.
        RasterInstanceBatchPlanner.fillRuns(items: items, includedItems: casters, into: &instanceRuns)

        encoder.setVertexBuffer(binding.buffer, offset: binding.offset, index: 2)
        var boundMesh: RenderMeshResourceKey?
        for run in instanceRuns {
            let item = items[run.itemRange.lowerBound]
            guard item.castsShadow, item.vertexCount > 0 else { continue }
            guard let buffers = resourceCache.cachedBuffers(for: item.mesh, stats: &stats) else { continue }
            // An instanced run is material-homogeneous (`RasterInstanceBatchKey` keys on the material
            // identity slot), so the run's first item decides the pipeline for the whole run.
            selectShadowPipeline(
                for: item,
                cold: cold,
                opaquePipeline: opaquePipeline,
                boundPipeline: &boundPipeline,
                cutoutState: &cutoutState,
                encoder: encoder,
                resourceCache: resourceCache,
                stats: &stats
            )
            if boundMesh != item.mesh {
                encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
                boundMesh = item.mesh
            }
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle,
                    indexCount: buffers.indexCount,
                    indexType: .uint32,
                    indexBuffer: indexBuffer,
                    indexBufferOffset: 0,
                    instanceCount: run.instanceCount,
                    baseVertex: 0,
                    baseInstance: run.firstInstance
                )
            } else {
                encoder.drawPrimitives(
                    type: .triangle,
                    vertexStart: 0,
                    vertexCount: buffers.vertexCount,
                    instanceCount: run.instanceCount,
                    baseInstance: run.firstInstance
                )
            }
            stats.shadowDrawCallCount += 1
            if run.mode == .instanced {
                stats.shadowInstancedDrawCallCount += 1
            }
        }
    }

    /// Marks the items that cast into the cascade with `viewProjection`: shadow casters whose world
    /// bounds reach the cascade's clip volume. The cascade projection is orthographic with its near
    /// plane pulled back to every caster and the shadow vertex stage does not displace vertices, so a
    /// caster whose bounds lie entirely outside the volume rasterizes nothing there; skipping it
    /// leaves the map unchanged. Items without bounds, and every caster when `viewProjection` is
    /// `nil`, are drawn.
    static func fillCascadeCasters(
        items: [RasterRenderItemHot],
        viewProjection: Matrix4x4?,
        into casters: inout [Bool],
        stats: inout RendererStats
    ) {
        let frustum = viewProjection.map { Frustum(viewProjectionMatrix: $0) }
        casters.removeAll(keepingCapacity: true)
        casters.reserveCapacity(items.count)
        for item in items {
            guard item.castsShadow else {
                casters.append(false)
                continue
            }
            guard let frustum, let bounds = item.worldBounds else {
                casters.append(true)
                continue
            }
            let inside = frustum.intersects(bounds)
            if !inside { stats.shadowCascadeCulledCasterCount += 1 }
            casters.append(inside)
        }
    }

    /// Points the encoder at the cutout pipeline (binding the mask) for a masked caster, and back at
    /// the opaque depth-only pipeline otherwise. Redundant pipeline switches are skipped, so an
    /// all-opaque cascade encodes exactly as it did before the channel existed.
    private func selectShadowPipeline(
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

    private func drawShadowMesh(
        item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        participatesInClip: Bool,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard item.vertexCount > 0,
              let buffers = resourceCache.cachedBuffers(for: item.mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster on the scalar path draws each of its instances in turn.
        for copy in 0..<item.instanceCount {
            let transform = item.copyTransform(copy, cold: cold)
            var drawUniforms = GPUDrawUniforms(
                model: transform.0.metalSIMD,
                normalMatrix: transform.1,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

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
            // Counted on both paths: a draw counter that only the batched encoder incremented would
            // report zero for the scalar encoding and make an A/B of the two unreadable.
            stats.shadowDrawCallCount += 1
        }
    }

    @MainActor
    private func shadowSceneBounds(from items: [RenderItem]) -> AxisAlignedBoundingBox? {
        var bounds: AxisAlignedBoundingBox?
        for item in items where castsShadow(item) {
            guard let itemBounds = item.worldBounds else { continue }
            bounds = bounds?.union(itemBounds) ?? itemBounds
        }
        return bounds
    }

    private func shadowSceneBounds(from items: [RasterRenderItemHot]) -> AxisAlignedBoundingBox? {
        var bounds: AxisAlignedBoundingBox?
        for item in items where item.castsShadow {
            guard let itemBounds = item.worldBounds else { continue }
            bounds = bounds?.union(itemBounds) ?? itemBounds
        }
        return bounds
    }

    /// Bounds of the opaque main-layer items the camera sees: where shadows can land. Background and
    /// foreground layers and transparent surfaces do not receive the cascaded shadow.
    @MainActor
    private func shadowReceiverBounds(from items: [RenderItem]) -> AxisAlignedBoundingBox? {
        var bounds: AxisAlignedBoundingBox?
        for item in items where item.renderLayer == .main && (item.material?.rasterTransmission ?? 0) <= 0.001 {
            guard let itemBounds = item.worldBounds else { continue }
            bounds = bounds?.union(itemBounds) ?? itemBounds
        }
        return bounds
    }

    private func shadowReceiverBounds(from items: [RasterRenderItemHot]) -> AxisAlignedBoundingBox? {
        var bounds: AxisAlignedBoundingBox?
        for item in items where item.renderLayer == .main && item.rasterTransmission <= 0.001 {
            guard let itemBounds = item.worldBounds else { continue }
            bounds = bounds?.union(itemBounds) ?? itemBounds
        }
        return bounds
    }

    @MainActor
    private func castsShadow(_ item: RenderItem) -> Bool {
        // `MeshComponent.castsShadows` (already applied when building `shadowItems`) is authoritative. The
        // pass only drops what physically cannot cast an opaque shadow: transparent surfaces and portal
        // backdrops. Emissive / unlit materials cast like any solid — matching the ray-traced path.
        if (item.material?.rasterTransmission ?? 0) > 0.001 {
            return false
        }
        return !(item.material is PortalBackdropMaterial)
    }

}
