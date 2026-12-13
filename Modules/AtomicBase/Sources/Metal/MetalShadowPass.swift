// atomic-feature: lighting.shadows

import Metal
import simd

/// Directional shadow pass with live and snapshot-backed entry points.
///
/// Snapshot-backed frame construction and rendering are nonisolated so shadow command encoding can
/// run on the render worker after frame capture. Live submission entry points remain `@MainActor`.
final class MetalShadowPass: @unchecked Sendable {
    /// One rectangle of a slice to draw: its viewport, the projection that fills it, and whether it
    /// must be cleared first (a slice drawn whole is cleared by its load action instead).
    private struct CascadeRegion {
        var viewport: MTLScissorRect
        var viewProjection: Matrix4x4
        var clears: Bool
    }

    /// What every region of a frame draws with.
    private struct CascadeEncoding {
        var items: [RasterRenderItemHot]
        var cold: [RasterRenderItemCold]
        var clipEquation: GPUSectionCutEquations
        var hasClipPlane: Bool
        var instanceBinding: MetalDrawUniformRing.Binding?
        var pipeline: MTLRenderPipelineState
        var depthState: MTLDepthStencilState
    }

    /// What a cascade's encoder has bound. Its regions share it, so the pipeline, the depth state and
    /// the cutout inputs are set only when they change, not once per region.
    private struct CascadeEncoderState {
        /// A buffer bound at a vertex index, and where in it.
        struct BufferBinding: Equatable {
            let buffer: ObjectIdentifier
            let offset: Int
        }

        var pipeline: ObjectIdentifier?
        var depthState: ObjectIdentifier?
        var cutout = MetalAlphaCutoutEncoderState()
        /// The instance uniforms and the mesh the instanced draws bound, kept across a cascade's regions:
        /// a cascade redrawn in several rectangles would bind them again for each, which strict Metal
        /// validation reports as redundant.
        var instanceUniforms: BufferBinding?
        var instancedMesh: RenderMeshResourceKey?

        mutating func bindInstanceUniforms(_ binding: MetalDrawUniformRing.Binding, on encoder: MTLRenderCommandEncoder) {
            let bound = BufferBinding(buffer: ObjectIdentifier(binding.buffer), offset: binding.offset)
            guard instanceUniforms != bound else { return }
            encoder.setVertexBuffer(binding.buffer, offset: binding.offset, index: 2)
            instanceUniforms = bound
        }

        mutating func bind(_ pipeline: MTLRenderPipelineState, on encoder: MTLRenderCommandEncoder) {
            let identifier = ObjectIdentifier(pipeline)
            guard self.pipeline != identifier else { return }
            encoder.setRenderPipelineState(pipeline)
            self.pipeline = identifier
        }

        mutating func bind(_ depthState: MTLDepthStencilState, on encoder: MTLRenderCommandEncoder) {
            let identifier = ObjectIdentifier(depthState)
            guard self.depthState != identifier else { return }
            encoder.setDepthStencilState(depthState)
            self.depthState = identifier
        }
    }

    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    /// Alpha-tested variant used only for masked casters; `nil` keeps them on the opaque pipeline.
    private var cutoutPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    /// Clears a rectangle of a slice to the far depth before it is redrawn (`v_shadow_clear`).
    private var clearPipeline: MTLRenderPipelineState?
    private var clearDepthState: MTLDepthStencilState?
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
    /// What the slices hold from frame to frame, and which of their texels a frame draws.
    private var cache = DirectionalShadowCache()
    /// The casters as the cache compares them, kept while frames hand over the same shadow items.
    private var cacheCasters = RasterItemStoreMemo<Bool, [DirectionalShadowCache.Caster]>()
    /// The hash of everything the shadow casters write into depth (``casterGeneration(of:)``), kept
    /// while frames hand over the same shadow items and clip plane.
    private var casterGenerationMemo = RasterItemStoreMemo<ClipPlane?, UInt64>()
    /// When `false`, cascades encode one draw per caster instead of instanced runs — the
    /// pre-optimization behavior. Kept as a switch so a same-session interleaved A/B can measure the
    /// two encodings under identical load, and as a
    /// safety valve if a batching defect is ever suspected. Default `true`.
    var usesInstancedSubmission = true
    /// When `false`, every cascade draws every caster (the behavior before per-cascade culling). A
    /// test/diagnostic switch for parity and A/B checks; default `true`.
    var cullsCastersPerCascade = true
    /// When `false`, the shader looks up the map even where no caster can be (the behavior before
    /// ``MetalShadowFrame/cascadeCasterRects``). A test/diagnostic switch for parity and A/B checks;
    /// default `true`.
    var limitsLookupsToCasters = true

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

    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeShadowPipelineState(device: device, library: library)
        cutoutPipeline = try MetalPipelineFactory.makeShadowCutoutPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        clearPipeline = try MetalPipelineFactory.makeShadowClearPipelineState(device: device, library: library)
        clearDepthState = MetalPipelineFactory.makeDepthAlwaysWriteState(device: device)
    }

    /// A hash of everything the snapshot's shadow casters write into depth, which the cached spot,
    /// point and sky-occlusion shadows compare to know whether to draw again. Worked out once for a
    /// run of frames that hand over the same shadow items.
    func casterGeneration(of snapshot: RenderFrameSnapshot) -> UInt64 {
        casterGenerationMemo.value(for: snapshot.shadowItems.hot, key: snapshot.clipPlane) {
            UInt64(truncatingIfNeeded: RasterDepthContentSignature.hash(
                items: snapshot.shadowItems.hot, clipPlane: snapshot.clipPlane))
        }
    }

    func updateMapSize(_ mapSize: Int, cascadeCount: Int) {
        self.mapSize = mapSize
        self.cascadeCount = max(1, min(RendererShadowSettings.maxCascades, cascadeCount))
        cascadeHistory = DirectionalShadowFitting.CascadeHistory()
        cache.invalidate()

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

        let casterRects = Self.cascadeCasterRects(
            casterBounds: lookupBounds(sceneBounds, items: submission.shadowItems),
            cascadeViewProjections: layout.viewProjections)

        return MetalShadowFrame(
            cascadeViewProjections: layout.viewProjections,
            cascadeSplitDepths: layout.splitDepths,
            cascadeTexelWorldSizes: layout.texelWorldSizes,
            cascadeWindows: layout.windows,
            cascadeCasterRects: casterRects,
            cameraForward: cameraForward,
            isEnabled: true,
            lightIndex: lightIndex
        )
    }

    /// The cascades for a snapshot. `wraps` stores them wrapped around a texel that stays put while
    /// their grid does, which lets ``render(snapshot:shadowFrame:settings:frameSlot:reusesTexels:commandBuffer:resourceCache:stats:)``
    /// keep the texels a moving window already drew; without it each is stored as its window.
    func makeFrame(from snapshot: RenderFrameSnapshot, wraps: Bool = false) -> MetalShadowFrame {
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
            wraps: wraps, history: &cascadeHistory)

        let casterRects = Self.cascadeCasterRects(
            casterBounds: lookupBounds(sceneBounds, items: snapshot.shadowItems.hot),
            cascadeViewProjections: layout.viewProjections)

        return MetalShadowFrame(
            cascadeViewProjections: layout.viewProjections,
            cascadeSplitDepths: layout.splitDepths,
            cascadeTexelWorldSizes: layout.texelWorldSizes,
            cascadeWindows: layout.windows,
            cascadeCasterRects: casterRects,
            cameraForward: cameraForward,
            isEnabled: true,
            lightIndex: lightIndex
        )
    }

    /// The rectangle of each cascade's clip space that `casterBounds` covers
    /// (``MetalShadowFrame/cascadeCasterRects``); empty without bounds, which leaves every lookup in.
    static func cascadeCasterRects(casterBounds: AxisAlignedBoundingBox?,
                                   cascadeViewProjections: [Matrix4x4]) -> [SIMD4<Float>] {
        guard let casterBounds else { return [] }
        return cascadeViewProjections.map { viewProjection in
            // Orthographic, so the box's corners bound everything in it.
            let box = casterBounds.transformed(by: viewProjection)
            return SIMD4<Float>(box.min.x, box.min.y, box.max.x, box.max.y)
        }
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
        // This path draws every slice whole and does not tell the cache which casters it drew.
        cache.invalidate()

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
            var clipEquation = GPUSectionCutEquations(submission.clipPlane)
            encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)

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

    /// Draws the frame's cascades. With `reusesTexels` a slice that still holds its window's grid
    /// from the previous frame keeps it, and only the texels the cache cannot vouch for are drawn
    /// (``DirectionalShadowCache``); without it every slice is drawn whole.
    func render(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        settings: RendererShadowSettings,
        frameSlot: Int,
        reusesTexels: Bool = false,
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
        let regions = planRegions(snapshot: snapshot, shadowFrame: shadowFrame, reusesTexels: reusesTexels)
        let context = CascadeEncoding(
            items: snapshot.shadowItems.hot, cold: snapshot.shadowItems.cold,
            clipEquation: GPUSectionCutEquations(snapshot.clipPlane), hasClipPlane: snapshot.clipPlane != nil,
            instanceBinding: instanceBinding, pipeline: pipeline, depthState: depthState)

        // One depth-only pass per cascade that has anything to draw, into its array slice.
        for (cascade, cascadeRegions) in regions.enumerated() where !cascadeRegions.isEmpty {
            guard cascade < depthTexture.arrayLength else {
                cache.invalidate(cascade: cascade)
                continue
            }
            let drawsWhole = cascadeRegions.count == 1 && cascadeRegions[0].clears == false

            let descriptor = MTLRenderPassDescriptor()
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.slice = cascade
            descriptor.depthAttachment.loadAction = drawsWhole ? .clear : .load
            descriptor.depthAttachment.storeAction = .store
            descriptor.depthAttachment.clearDepth = 1.0

            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                cache.invalidate(cascade: cascade)
                continue
            }
            encoder.setFrontFacing(.counterClockwise)
            // Two-sided casting (no culling): thin geometry can detach shadows when only one face
            // casts. Acne is controlled by the depth/normal bias instead, kept small so it doesn't
            // leak light at concave joints.
            encoder.setCullMode(.none)

            // A fresh encoder starts with nothing bound; its regions then share what they bind.
            var encoderState = CascadeEncoderState()
            for region in cascadeRegions {
                encodeRegion(region, context: context, encoder: encoder, state: &encoderState,
                             resourceCache: resourceCache, stats: &stats)
            }
            encoder.endEncoding()
        }
    }

    /// The regions each cascade draws this frame: the cache's rectangles where the frame has windows,
    /// the whole slice where it has only a matrix.
    private func planRegions(snapshot: RenderFrameSnapshot, shadowFrame: MetalShadowFrame,
                             reusesTexels: Bool) -> [[CascadeRegion]] {
        let casters = cacheCasters.value(for: snapshot.shadowItems.hot, key: reusesTexels) {
            reusesTexels ? snapshot.shadowItems.hot.filter(\.castsShadow).map(DirectionalShadowCache.Caster.init) : []
        }
        let windows = shadowFrame.cascadeWindows
        let windowed = windows.count == shadowFrame.cascadeViewProjections.count
        let rects = cache.plan(windows: windowed ? windows : [], casters: casters,
                               clipPlane: snapshot.clipPlane?.equation ?? .zero,
                               clipBound: snapshot.clipPlane?.boundEquation ?? .zero, reuses: reusesTexels && windowed)
        guard windowed else {
            let whole = MTLScissorRect(x: 0, y: 0, width: mapSize, height: mapSize)
            return shadowFrame.cascadeViewProjections.map { [CascadeRegion(viewport: whole, viewProjection: $0, clears: false)] }
        }

        return zip(windows, rects).map { window, gridRects in
            let pieces = gridRects.flatMap(window.textureRects(of:))
            let isWhole = pieces.count == 1 && pieces[0].grid == window.gridRect
            return pieces.map { piece in
                CascadeRegion(
                    viewport: MTLScissorRect(x: piece.x, y: piece.y, width: piece.width, height: piece.height),
                    viewProjection: window.viewProjection(of: piece.grid), clears: !isWhole)
            }
        }
    }

    /// Clears a region if it must be, then draws the casters that reach it.
    private func encodeRegion(_ region: CascadeRegion, context: CascadeEncoding, encoder: MTLRenderCommandEncoder,
                              state: inout CascadeEncoderState, resourceCache: MetalResourceCache,
                              stats: inout RendererStats) {
        let rect = region.viewport
        encoder.setViewport(MTLViewport(originX: Double(rect.x), originY: Double(rect.y),
                                        width: Double(rect.width), height: Double(rect.height), znear: 0, zfar: 1))
        encoder.setScissorRect(rect)
        stats.shadowCascadeDrawnTexelCount += rect.width * rect.height
        if region.clears, let clearPipeline, let clearDepthState {
            state.bind(clearPipeline, on: encoder)
            state.bind(clearDepthState, on: encoder)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        Self.fillCascadeCasters(items: context.items,
                                viewProjection: cullsCastersPerCascade ? region.viewProjection : nil,
                                into: &cascadeCasters, stats: &stats)
        // A region no caster reaches stays cleared: binding its state for no draw would be an unused
        // binding under strict Metal validation.
        guard cascadeCasters.contains(true) else { return }
        state.bind(context.pipeline, on: encoder)
        state.bind(context.depthState, on: encoder)
        var cascadeVP = region.viewProjection.metalSIMD
        encoder.setVertexBytes(&cascadeVP, length: MemoryLayout<simd_float4x4>.stride, index: 1)
        var clipEquation = context.clipEquation
        encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)

        if let instanceBinding = context.instanceBinding {
            encodeInstancedCascade(
                items: context.items,
                cold: context.cold,
                casters: cascadeCasters,
                binding: instanceBinding,
                opaquePipeline: context.pipeline,
                state: &state,
                encoder: encoder,
                resourceCache: resourceCache,
                stats: &stats
            )
        } else {
            for (index, item) in context.items.enumerated() where cascadeCasters[index] {
                selectShadowPipeline(
                    for: item,
                    cold: context.cold,
                    opaquePipeline: context.pipeline,
                    state: &state,
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
                drawShadowMesh(
                    item: item,
                    cold: context.cold,
                    participatesInClip: shadowItemParticipatesInClip(item, hasClipPlane: context.hasClipPlane),
                    encoder: encoder,
                    resourceCache: resourceCache,
                    stats: &stats
                )
            }
        }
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
        state: inout CascadeEncoderState,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        // A non-caster, or a caster outside this cascade, emits nothing and must split the run around
        // it, which is exactly the planner's exclusion contract.
        RasterInstanceBatchPlanner.fillRuns(items: items, includedItems: casters, into: &instanceRuns)

        state.bindInstanceUniforms(binding, on: encoder)
        for run in instanceRuns {
            let item = items[run.itemRange.lowerBound]
            guard item.castsShadow, item.vertexCount > 0 else { continue }
            guard let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot, stats: &stats) else { continue }
            // An instanced run is material-homogeneous (`RasterInstanceBatchKey` keys on the material
            // identity slot), so the run's first item decides the pipeline for the whole run.
            selectShadowPipeline(
                for: item,
                cold: cold,
                opaquePipeline: opaquePipeline,
                state: &state,
                encoder: encoder,
                resourceCache: resourceCache,
                stats: &stats
            )
            if state.instancedMesh != item.mesh {
                encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
                state.instancedMesh = item.mesh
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
        state: inout CascadeEncoderState,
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
        state.bind(pipelineForItem, on: encoder)
        if let cutout {
            state.cutout.bind(cutout, on: encoder)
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
              let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot, stats: &stats) else { return }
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

    /// `casterBounds` where every caster has bounds, so that it holds all the map can show; else `nil`.
    @MainActor
    private func lookupBounds(_ casterBounds: AxisAlignedBoundingBox,
                              items: [RenderItem]) -> AxisAlignedBoundingBox? {
        guard limitsLookupsToCasters else { return nil }
        return items.allSatisfy { !castsShadow($0) || $0.worldBounds != nil } ? casterBounds : nil
    }

    private func lookupBounds(_ casterBounds: AxisAlignedBoundingBox,
                              items: [RasterRenderItemHot]) -> AxisAlignedBoundingBox? {
        guard limitsLookupsToCasters else { return nil }
        return items.allSatisfy { !$0.castsShadow || $0.worldBounds != nil } ? casterBounds : nil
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
