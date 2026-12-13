import Foundation
import Metal
import QuartzCore
import simd

/// One R8 layer per traced light. Render-worker owned, ordered with forward reads on the
/// renderer's command queue. A failed command buffer invalidates all published layers.
final class MetalSurfaceShadowCache {
    private struct Receiver: Equatable {
        let mesh: RenderMeshResourceKey
        let world: SIMD16<Float>
    }

    private struct LayoutKey: Equatable {
        let receivers: [Receiver]
        let texelSize: Float
        let limit: Int
        let sharedOrder: [LightmapAtlasLayout.ChartKey]?
    }

    private struct Grid {
        let key: LayoutKey
        let charts: MetalLightmapPass.Charts
        let texels: MTLBuffer
        let count: Int
        let width: Int
        let height: Int
    }

    /// One immutable snapshot in flight. Only the result crosses the lock, never the
    /// rasterization loop. A stale completion is discarded by its receiver key.
    private final class LayoutJob: @unchecked Sendable {
        enum State { case building, finished(Grid?) }

        let key: LayoutKey
        private let device: MTLDevice
        private let lock = NSLock()
        private var state = State.building

        init(key: LayoutKey, device: MTLDevice) {
            self.key = key
            self.device = device
        }

        func result() -> State { lock.withLock { state } }

        func run(items: [RenderGeometrySnapshot], settings: RendererLightmapSettings) {
            let result = makeGrid(items: items, settings: settings)
            lock.withLock { state = .finished(result) }
        }

        func makeGrid(items: [RenderGeometrySnapshot], settings: RendererLightmapSettings) -> Grid? {
            guard let (layout, charts) = MetalLightmapPass.shadowLayout(
                items: items, settings: settings, preferredOrder: key.sharedOrder
            ) else { return nil }
            let bytes = layout.texels.count * MemoryLayout<LightmapAtlasLayout.Texel>.stride
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else { return nil }
            // Position and normal per texel: `rt_shadow_bake` leaves out the rays to the part of a rect light
            // behind the texel's surface.
            let texels = buffer.contents().bindMemory(to: LightmapAtlasLayout.Texel.self,
                                                      capacity: layout.texels.count)
            for index in layout.texels.indices { texels[index] = layout.texels[index] }
            return Grid(key: key, charts: charts, texels: buffer, count: layout.texels.count,
                        width: layout.width, height: layout.height)
        }
    }

    private struct Request: Equatable {
        let layout: LayoutKey
        let generation: UInt64
        let lights: [GPURTShadowLight]
    }

    /// What the forward pass reads: the atlas, where its charts lie, where the shadow maps stand in for it
    /// (nil: the map weight covers the whole atlas), and the sky's layer, if the atlas traces it.
    struct Output {
        let mask: MTLTexture
        let charts: MetalLightmapPass.Charts
        let regions: SurfaceShadowRegions?
        var skyLayer: Int? = nil
    }

    /// The sky's layer (`RendererInteriorDaylightSettings.tracesSkyOnSurfaces`): traced like a light's, after
    /// them, by its own kernels, with the rooms its rays may end in and the openings they aim at.
    struct Sky: Equatable {
        /// The rooms a sky ray may end in; nil: every hit stays in the house.
        let rooms: RendererRoomLightGrid?
        /// The openings the rays from inside a room aim at, at most ``maximumPortalCount``.
        let portals: [RendererSkyPortal]

        init(rooms: RendererRoomLightGrid?, portals: [RendererSkyPortal] = []) {
            self.rooms = rooms
            self.portals = Array(portals.prefix(MetalSurfaceShadowCache.maximumPortalCount))
        }
    }

    /// Switches a pass between the lights' kernel and the sky's as it moves from one layer to the next, binding
    /// what each kernel needs once.
    private struct KernelBinding {
        unowned let cache: MetalSurfaceShadowCache
        let encoder: MTLComputeCommandEncoder
        let shadow: MTLComputePipelineState?
        let sky: MTLComputePipelineState?
        private var bound: MTLComputePipelineState?
        private var boundSkyRooms = false

        init(cache: MetalSurfaceShadowCache, encoder: MTLComputeCommandEncoder, shadow: MTLComputePipelineState?,
             sky: MTLComputePipelineState?) {
            self.cache = cache
            self.encoder = encoder
            self.shadow = shadow
            self.sky = sky
        }

        /// The kernel for `light`'s layer, bound with its samples; nil when it could not be made.
        mutating func bind(for light: GPURTShadowLight) -> MTLComputePipelineState? {
            guard let state = light.isSky ? sky : shadow else { return nil }
            guard state !== bound else { return state }

            encoder.setComputePipelineState(state)
            var samples = UInt32(MetalSurfaceShadowCache.samples(for: light))
            encoder.setBytes(&samples, length: MemoryLayout<UInt32>.stride, index: 3)
            if light.isSky, !boundSkyRooms {
                cache.bindSkyRooms(on: encoder)
                boundSkyRooms = true
            }
            bound = state
            return state
        }
    }

    /// A complete atlas brought up to date where casters moved, and only there: the maps stand in around the
    /// moved casters while they move and while the texels whose light they change are traced again.
    private struct LocalUpdate {
        /// Boxes whose texels have been written since the atlas was last complete: they stay in the regions
        /// until a trace over them completes.
        var touched: [AxisAlignedBoundingBox] = []
        /// The caster generation the selection and trace are for; a change restarts them.
        var generation: UInt64?
        var selection: SurfaceShadowTexelSelection?
        /// The light whose texels are being traced, and how far through its list.
        var light = 0
        var cursor = 0
    }

    private let layoutQueue = DispatchQueue(label: "Atomic.surface-shadow-layout", qos: .utility)
    private var job: LayoutJob?
    private var requested: Request?
    private var cursor = 0
    private var transition = Transition()
    /// The casters of the complete atlas at ``generation``: what a local update compares the scene with.
    private var bakedCasters: SurfaceShadowCasters?
    private var local: LocalUpdate?
    /// The regions of the last local update while its texels fade in over the maps.
    private var fadingRegions: SurfaceShadowRegions?

    /// The previous atlas is readable only until the first write. A compatible blocker edit
    /// gets a fade out before any overwrite. The new atlas fades in only when complete. Both run
    /// on a smoothstep, so the change reads as a dissolve rather than a cut.
    struct Transition {
        /// Seconds the last atlas takes to give way to the maps once a blocker moves. Longer leaves
        /// a longer trail of the old shadow behind a moving blocker.
        static let fadeOutDuration: CFTimeInterval = 0.25
        /// Seconds a complete atlas takes to come in over the maps.
        static let fadeInDuration: CFTimeInterval = 0.4

        private var start: CFTimeInterval?
        /// The atlas's share before easing, 0...1; a reversal continues from it.
        private var level: Float = 0
        private var leavingFrom: Float?

        /// The atlas's eased share at `now` while it fades out.
        mutating func fadeOut(at now: CFTimeInterval) -> Float {
            if leavingFrom == nil {
                start = now
                leavingFrom = level
            }
            let progress = Float((now - (start ?? now)) / Self.fadeOutDuration)
            level = (leavingFrom ?? 0) * max(0, 1 - progress)
            return Self.eased(level)
        }

        /// The atlas's eased share at `now` while it fades in.
        mutating func fadeIn(at now: CFTimeInterval) -> Float {
            if leavingFrom != nil || start == nil {
                start = now - Double(level) * Self.fadeInDuration
                leavingFrom = nil
            }
            level = min(1, max(0, Float((now - (start ?? now)) / Self.fadeInDuration)))
            return Self.eased(level)
        }

        private static func eased(_ level: Float) -> Float {
            level * level * (3 - 2 * level)
        }
    }


    // Limit live frames to 262,144 candidate rays, independent of resolution and lamp count.
    static let texelsPerFrame = 16_384

    private let device: MTLDevice
    private let library: MTLLibrary
    private lazy var pipeline = try? MetalPipelineFactory.makeComputePipelineState(
        device: device, library: library, function: "rt_shadow_bake")
    private lazy var listedPipeline = try? MetalPipelineFactory.makeComputePipelineState(
        device: device, library: library, function: "rt_shadow_bake_listed")
    private(set) var totalBakedLayers = 0
    /// The atlas as it stands: one R8 layer per traced light.
    var atlas: MTLTexture? { texture }
    private var unavailable: LayoutKey?
    private var grid: Grid?
    private var texture: MTLTexture?
    private var generation: UInt64?
    private var baked: [GPURTShadowLight?] = []
    // Stable samples replace the screen path's frame-to-frame jitter and TAA.
    private static let sampleCount = 16
    /// Sky rays per texel: the sky's visibility changes slowly across a surface, but a coarse count bands it.
    private static let skySampleCount = 64
    /// The most openings the sky's rays aim at: their uniforms are set inline, within Metal's 4 KB.
    static let maximumPortalCount = 64
    /// Points along each side of an opening the sky's rays aim at: 36 per opening. Fewer leave a room lit through a
    /// doorway mottled.
    private static let portalSamplesPerSide = 6

    private lazy var skyPipeline = try? MetalPipelineFactory.makeComputePipelineState(
        device: device, library: library, function: "rt_sky_bake")
    private lazy var listedSkyPipeline = try? MetalPipelineFactory.makeComputePipelineState(
        device: device, library: library, function: "rt_sky_bake_listed")
    /// The rooms of the sky's rays, as `rt_sky_bake` reads them.
    private lazy var skyRoomTexture = MetalRoomLightGridTexture(device: device)
    /// The sky the layer was last keyed with, and its key: what decides where its rays go and end.
    private var skyKey: (sky: Sky, key: Float)?

    /// A sky texel's share of the per-frame budget, in lights' texels: its rays are as many more.
    private var skyTexelCost: Int {
        let portalRays = (skyKey?.sky.portals.count ?? 0) * Self.portalSamplesPerSide * Self.portalSamplesPerSide
        return max(Self.skySampleCount, portalRays) / Self.sampleCount
    }
    /// A one-texel stand-in for no rooms: `rt_sky_bake` reads none, but its texture must be bound.
    private lazy var emptyRoomTexture: MTLTexture? = {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1,
                                                                  mipmapped: false)
        descriptor.usage = .shaderRead
        return device.makeTexture(descriptor: descriptor)
    }()

    init(device: MTLDevice, library: MTLLibrary) {
        self.device = device
        self.library = library
    }

    func invalidate() {
        guard requested != nil || grid != nil || job != nil || unavailable != nil else { return }
        job = nil
        transition = Transition()
        requested = nil
        cursor = 0
        generation = nil
        baked = []
        texture = nil
        grid = nil
        unavailable = nil
        bakedCasters = nil
        local = nil
        fadingRegions = nil
    }

    /// Regular shadow maps cover a changing scene and all partially written atlas layers.
    /// Stills bypass the queue and finish all outstanding work in their own command buffer.
    func encode(scene: SceneRenderSnapshot, settings: RendererLightmapSettings, incremental: Bool,
                preview: Bool, fade: Bool, sharedOrder: [LightmapAtlasLayout.ChartKey]?, lights: [GPURTShadowLight],
                sky: Sky? = nil, casterGeneration: UInt64,
                accelerationFrame: () -> MetalRTAccelerationStructureFrame?,
                commandBuffer: MTLCommandBuffer, stats: inout RendererStats) -> Output? {
        let skyLayer = sky.map { _ in lights.count }
        let lights = sky.map { lights + [skyLight(layer: lights.count, sky: $0)] } ?? lights
        let output = encodeLayers(scene: scene, settings: settings, incremental: incremental, preview: preview,
                                  fade: fade, sharedOrder: sharedOrder, lights: lights,
                                  casterGeneration: casterGeneration, accelerationFrame: accelerationFrame,
                                  commandBuffer: commandBuffer, stats: &stats)
        return output.map { var withSky = $0; withSky.skyLayer = skyLayer; return withSky }
    }

    /// ``encode(scene:settings:incremental:preview:fade:sharedOrder:lights:sky:casterGeneration:accelerationFrame:commandBuffer:stats:)``
    /// over `lights`, the sky's layer among them.
    private func encodeLayers(scene: SceneRenderSnapshot, settings: RendererLightmapSettings, incremental: Bool,
                              preview: Bool, fade: Bool, sharedOrder: [LightmapAtlasLayout.ChartKey]?,
                              lights: [GPURTShadowLight], casterGeneration: UInt64,
                              accelerationFrame: () -> MetalRTAccelerationStructureFrame?,
                              commandBuffer: MTLCommandBuffer, stats: inout RendererStats) -> Output? {
        let items = scene.items.filter(\.isLightmapped)
        guard !items.isEmpty else { invalidate(); return nil }
        let receivers = items.map {
            Receiver(mesh: RenderMeshResourceKey(meshID: $0.meshID, contentVersion: $0.meshContentVersion),
                     world: LightmapAtlasLayout.worldKey($0.worldMatrix))
        }
        let key = LayoutKey(receivers: receivers, texelSize: settings.texelSize,
                            limit: settings.maxAtlasSize, sharedOrder: sharedOrder)
        guard key != unavailable else { return nil }

        // Wait for two matching snapshots. Animated cutaways can replace every wall each tick.
        let request = Request(layout: key, generation: casterGeneration, lights: lights)
        let now = fade ? CACurrentMediaTime() : 0
        if !fade {
            transition = Transition()
            fadingRegions = nil
        }
        if preview {
            // Intensity edits leave the visibility key intact. Never resume a partial bake here.
            guard let grid, let texture, grid.key == key, generation == casterGeneration, local == nil,
                  baked.elementsEqual(lights, by: { $0 == $1 }) else {
                transition = Transition()
                return nil
            }
            return Output(mask: texture, charts: grid.charts, regions: nil)
        }
        if incremental, let output = encodeLocalUpdate(
            scene: scene, key: key, settings: settings, fade: fade, now: now, lights: lights,
            casterGeneration: casterGeneration, accelerationFrame: accelerationFrame,
            commandBuffer: commandBuffer, stats: &stats) {
            return output
        }
        abandonLocalUpdate()

        if fade, generation != casterGeneration, let grid, grid.key == key, let texture,
           baked.elementsEqual(lights, by: { $0 == $1 }) {
            let weight = transition.fadeOut(at: now)
            if weight > 0 {
                stats.surfaceShadowMapWeight = 1 - weight
                stats.surfaceShadowBakePending = true
                return Output(mask: texture, charts: grid.charts, regions: nil)
            }
        }
        if request != requested {
            transition = Transition()
            fadingRegions = nil
            requested = request
            cursor = 0
            if incremental {
                stats.surfaceShadowBakePending = true
                return nil
            }
        }
        guard prepareGrid(key: key, items: items, settings: settings, incremental: incremental, stats: &stats),
              let grid, let pipeline else { return nil }
        prepareTexture(grid: grid, lightCount: lights.count)
        guard let texture else { return nil }

        if generation != casterGeneration {
            baked = Array(repeating: nil, count: lights.count)
            generation = casterGeneration
            bakedCasters = nil
            fadingRegions = nil
            cursor = 0
        }
        let dirty = lights.indices.filter { baked[$0] != lights[$0] }
        guard !dirty.isEmpty else {
            if bakedCasters == nil { bakedCasters = SurfaceShadowCasters(scene: scene) }
            return finishedOutput(texture: texture, grid: grid, fade: fade, now: now, stats: &stats)
        }

        guard let frame = accelerationFrame(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        encoder.label = "Bake surface RT visibility"
        encoder.setTexture(texture, index: 0)
        encoder.setAccelerationStructure(frame.topLevelAccelerationStructure, bufferIndex: 2)
        for blas in frame.bottomLevelAccelerationStructures {
            encoder.useResource(blas, usage: .read)
        }
        var kernels = KernelBinding(cache: self, encoder: encoder, shadow: pipeline, sky: skyPipeline)
        var budget = incremental ? Self.texelsPerFrame : Int.max
        var completed = 0
        // Two lights traced whole in one pass start at the same texel: binding it again is redundant.
        var boundOffset: Int?
        for index in dirty where budget > 0 {
            var light = lights[index]
            guard let state = kernels.bind(for: light) else { break }
            let cost = light.isSky ? skyTexelCost : 1
            let count = min(grid.count - cursor, budget / cost)
            guard count > 0 else { break }
            let offset = cursor * MemoryLayout<LightmapAtlasLayout.Texel>.stride
            if boundOffset != offset {
                encoder.setBuffer(grid.texels, offset: offset, index: 0)
                boundOffset = offset
            }
            encoder.setBytes(&light, length: MemoryLayout<GPURTShadowLight>.stride, index: 1)
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: state.threadExecutionWidth, height: 1, depth: 1))
            stats.rayTracedShadowRayCount += count * Self.samples(for: light)
            budget -= count * cost
            cursor += count
            // A partial overwrite invalidates even the old light if it moves back.
            baked[index] = nil
            if cursor == grid.count {
                baked[index] = light
                completed += 1
                cursor = 0
            }
        }
        encoder.endEncoding()
        totalBakedLayers += completed
        stats.surfaceShadowLayerBakeCount = completed
        stats.surfaceShadowBakePending = completed < dirty.count
        guard !stats.surfaceShadowBakePending else { return nil }

        bakedCasters = SurfaceShadowCasters(scene: scene)
        return finishedOutput(texture: texture, grid: grid, fade: fade, now: now, stats: &stats)
    }

    // MARK: - Whole atlas

    /// Lays the atlas out for `key`, off the render worker when `incremental`; true once a grid for it is ready.
    private func prepareGrid(key: LayoutKey, items: [RenderGeometrySnapshot], settings: RendererLightmapSettings,
                             incremental: Bool, stats: inout RendererStats) -> Bool {
        guard key != grid?.key else { return true }

        if incremental {
            if let job, case .finished(let result) = job.result() {
                self.job = nil
                if job.key == key {
                    guard let result else { unavailable = key; return false }
                    grid = result
                }
            }
            if grid?.key != key {
                if job == nil {
                    let next = LayoutJob(key: key, device: device)
                    job = next
                    layoutQueue.async { next.run(items: items, settings: settings) }
                }
                stats.surfaceShadowBakePending = true
                return false
            }
        } else {
            job = nil
            grid = LayoutJob(key: key, device: device).makeGrid(items: items, settings: settings)
        }
        texture = nil
        return grid != nil
    }

    /// Makes the atlas texture for `grid` with a layer per light, unless the one there fits.
    private func prepareTexture(grid: Grid, lightCount: Int) {
        guard texture?.arrayLength != lightCount else { return }

        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .r8Unorm
        descriptor.width = grid.width
        descriptor.height = grid.height
        descriptor.arrayLength = lightCount
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "Surface RT visibility"
        generation = nil
    }

    /// The complete atlas, fading in over the maps (where a local update traced it, or everywhere) while a fade runs.
    private func finishedOutput(texture: MTLTexture, grid: Grid, fade: Bool, now: CFTimeInterval,
                                stats: inout RendererStats) -> Output {
        guard fade else { return Output(mask: texture, charts: grid.charts, regions: nil) }

        stats.surfaceShadowMapWeight = 1 - transition.fadeIn(at: now)
        if stats.surfaceShadowMapWeight <= 0 { fadingRegions = nil }
        stats.surfaceShadowRegionCount = fadingRegions?.boxes.count ?? 0
        return Output(mask: texture, charts: grid.charts, regions: fadingRegions)
    }

    // MARK: - Local update

    /// Brings a complete atlas up to date where casters moved, if that is all that changed: the maps stand in
    /// around them until their texels are traced again. Nil when the atlas must be handled whole.
    private func encodeLocalUpdate(
        scene: SceneRenderSnapshot, key: LayoutKey, settings: RendererLightmapSettings, fade: Bool,
        now: CFTimeInterval, lights: [GPURTShadowLight], casterGeneration: UInt64,
        accelerationFrame: () -> MetalRTAccelerationStructureFrame?, commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Output? {
        var update = local ?? LocalUpdate()
        guard let grid, grid.key == key, let texture, let generation, let bakedCasters,
              generation != casterGeneration || !update.touched.isEmpty,
              baked.count == lights.count, baked.elementsEqual(lights, by: { $0 == $1 }) else { return nil }
        let casters = SurfaceShadowCasters(scene: scene)
        guard let moved = casters.moved(since: bakedCasters), generation == casterGeneration || !moved.isEmpty,
              let regions = SurfaceShadowRegions(boxes: update.touched + moved, texelSize: settings.texelSize) else {
            return nil
        }

        // The maps take the regions over, fading in while the atlas there is still whole.
        let output = Output(mask: texture, charts: grid.charts, regions: regions)
        let atlasShare = fade ? transition.fadeOut(at: now) : 0
        fadingRegions = nil
        stats.surfaceShadowMapWeight = 1 - atlasShare
        stats.surfaceShadowRegionCount = regions.boxes.count
        stats.surfaceShadowBakePending = true

        // Wait for the casters to settle, and for the atlas to give way before it is written.
        guard update.generation == casterGeneration else {
            update.generation = casterGeneration
            update.selection = nil
            local = update
            return output
        }
        guard atlasShare <= 0,
              let lists = selectedTexels(for: regions, lights: lights, grid: grid, update: &update) else {
            local = update
            return output
        }
        update.touched = regions.boxes
        guard traceListed(lists, lights: lights, texture: texture, grid: grid, update: &update,
                          accelerationFrame: accelerationFrame, commandBuffer: commandBuffer, stats: &stats) else {
            local = update
            return output
        }

        // Complete again: the atlas is the scene's, and it fades in where it was traced.
        self.generation = casterGeneration
        self.bakedCasters = casters
        requested = Request(layout: key, generation: casterGeneration, lights: lights)
        cursor = 0
        local = nil
        stats.surfaceShadowBakePending = false
        fadingRegions = fade ? regions : nil
        return finishedOutput(texture: texture, grid: grid, fade: fade, now: now, stats: &stats)
    }

    /// The texels to trace again for `regions`, per light; nil while they are being picked.
    private func selectedTexels(for regions: SurfaceShadowRegions, lights: [GPURTShadowLight], grid: Grid,
                                update: inout LocalUpdate) -> [SurfaceShadowTexelSelection.List]? {
        if update.selection?.regions != regions || update.selection?.lights != lights {
            let selection = SurfaceShadowTexelSelection(regions: regions, lights: lights, texels: grid.texels,
                                                        count: grid.count, device: device)
            update.selection = selection
            update.light = 0
            update.cursor = 0
            layoutQueue.async { selection.run() }
        }
        guard case .finished(let lists) = update.selection?.result() else { return nil }

        // A list that could not be made is picked again next frame.
        if lists == nil { update.selection = nil }
        return lists
    }

    /// Traces the listed texels again within the frame's budget; true once every light's are done.
    private func traceListed(_ lists: [SurfaceShadowTexelSelection.List], lights: [GPURTShadowLight],
                             texture: MTLTexture, grid: Grid, update: inout LocalUpdate,
                             accelerationFrame: () -> MetalRTAccelerationStructureFrame?,
                             commandBuffer: MTLCommandBuffer, stats: inout RendererStats) -> Bool {
        while update.light < lists.count, lists[update.light].count == 0 {
            update.light += 1
        }
        guard update.light < lists.count else { return true }
        guard let frame = accelerationFrame(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }

        encoder.label = "Trace moved surface RT visibility"
        encoder.setTexture(texture, index: 0)
        encoder.setBuffer(grid.texels, offset: 0, index: 0)
        encoder.setAccelerationStructure(frame.topLevelAccelerationStructure, bufferIndex: 2)
        for blas in frame.bottomLevelAccelerationStructures {
            encoder.useResource(blas, usage: .read)
        }
        var kernels = KernelBinding(cache: self, encoder: encoder, shadow: listedPipeline, sky: listedSkyPipeline)
        var budget = Self.texelsPerFrame
        while budget > 0, update.light < lists.count {
            let list = lists[update.light]
            var light = lights[update.light]
            let cost = light.isSky ? skyTexelCost : 1
            if let indices = list.indices, update.cursor < list.count {
                guard let state = kernels.bind(for: light) else { break }
                let count = min(list.count - update.cursor, budget / cost)
                guard count > 0 else { break }
                encoder.setBytes(&light, length: MemoryLayout<GPURTShadowLight>.stride, index: 1)
                encoder.setBuffer(indices, offset: update.cursor * MemoryLayout<UInt32>.stride, index: 4)
                encoder.dispatchThreads(
                    MTLSize(width: count, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: state.threadExecutionWidth, height: 1, depth: 1))
                stats.rayTracedShadowRayCount += count * Self.samples(for: light)
                stats.surfaceShadowRetracedTexelCount += count
                budget -= count * cost
                update.cursor += count
            }
            if update.cursor >= list.count {
                update.light += 1
                update.cursor = 0
            }
        }
        encoder.endEncoding()
        return update.light >= lists.count
    }

    // MARK: - Kernels

    /// Rays per texel for `light`'s layer.
    private static func samples(for light: GPURTShadowLight) -> Int {
        light.isSky ? skySampleCount : sampleCount
    }

    /// The sky's entry among the lights, at `layer`. Keyed by what decides where its rays go and end (the rooms'
    /// shape and the openings, not the rooms' light), so a change of the rooms' light alone traces nothing again.
    private func skyLight(layer: Int, sky: Sky) -> GPURTShadowLight {
        if skyKey?.sky != sky {
            skyKey = (sky, Self.shapeKey(of: sky))
            skyRoomTexture.update(to: sky.rooms)
        }
        return GPURTShadowLight(positionOrDirectionAndType: SIMD4<Float>(0, 1, 0, GPURTShadowLight.skyType),
                                params: SIMD4<Float>(0, 0, Float(layer), skyKey?.key ?? 0))
    }

    /// A key of where `sky`'s rooms lie and its openings, exact as a `Float` (24 bits).
    private static func shapeKey(of sky: Sky) -> Float {
        var hasher = Hasher()
        for portal in sky.portals {
            hasher.combine(portal.center.x)
            hasher.combine(portal.center.y)
            hasher.combine(portal.center.z)
            hasher.combine(portal.normal.x)
            hasher.combine(portal.normal.z)
            hasher.combine(portal.width)
            hasher.combine(portal.height)
        }
        if let rooms = sky.rooms {
            hasher.combine(rooms.origin.x)
            hasher.combine(rooms.origin.y)
            hasher.combine(rooms.cellSize)
            hasher.combine(rooms.columns)
            hasher.combine(rooms.rows)
            hasher.combine(rooms.floorHeight)
            hasher.combine(rooms.ceilingHeight)
            hasher.combine(rooms.faceOffset)
            for cell in rooms.cells {
                hasher.combine(cell.skyShare != nil)
            }
        }
        let exactFloatMask: UInt32 = 0xFF_FFFF
        return Float(UInt32(truncatingIfNeeded: hasher.finalize()) & exactFloatMask) + 1
    }

    /// Binds the rooms the sky's rays may end in and the openings they aim at (`texture(1)`, `buffer(5)`,
    /// `buffer(6)`).
    fileprivate func bindSkyRooms(on encoder: MTLComputeCommandEncoder) {
        var uniforms = GPURTSkyRooms()
        if let rooms = skyKey?.sky.rooms, let roomTexture = skyRoomTexture.texture {
            uniforms.grid = SIMD4<Float>(rooms.origin.x, rooms.origin.y, Float(rooms.columns), Float(rooms.rows))
            uniforms.params = SIMD4<Float>(rooms.cellSize, rooms.floorHeight, rooms.ceilingHeight, 1)
            encoder.setTexture(roomTexture, index: 1)
        } else {
            encoder.setTexture(emptyRoomTexture, index: 1)
        }
        var portals = (skyKey?.sky.portals ?? []).map(GPURTSkyPortal.init)
        uniforms.portals = SIMD4<Float>(Float(portals.count), Float(Self.portalSamplesPerSide),
                                        skyKey?.sky.rooms?.faceOffset ?? 0, 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<GPURTSkyRooms>.stride, index: 5)
        if portals.isEmpty {
            portals.append(GPURTSkyPortal())
        }
        portals.withUnsafeBytes { bytes in
            encoder.setBytes(bytes.baseAddress!, length: bytes.count, index: 6)
        }
    }

    // MARK: - Abandoning

    /// Drops a local update the atlas cannot finish: texels it already wrote leave the atlas incomplete.
    private func abandonLocalUpdate() {
        guard let local else { return }

        if !local.touched.isEmpty {
            generation = nil
            bakedCasters = nil
        }
        self.local = nil
    }
}
