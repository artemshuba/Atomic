import Foundation
import Metal
import QuartzCore
import simd

/// One R16 layer per traced light. Render-worker owned, ordered with forward reads on the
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
        /// Which openings the sky's rays aim at (``SurfaceSky/aimKey``); 0 without a sky.
        let skyAim: Int
    }

    /// A sky with its keys, which take a pass over every cell of its grid.
    private struct KeyedSky {
        var sky: SurfaceSky
        let shapeKey: Float
        let aimKey: Int
        let longestPortalList: Int

        init(_ sky: SurfaceSky) {
            self.sky = sky
            shapeKey = sky.shapeKey
            aimKey = sky.aimKey
            longestPortalList = sky.longestPortalList
        }
    }

    /// What the forward pass reads: the atlas, where its charts lie, where the shadow maps stand in for it
    /// (nil: the map weight covers the whole atlas), and which of its layers are there. The lights' layers and
    /// the sky's come and go apart.
    struct Output {
        let mask: MTLTexture
        let charts: MetalLightmapPass.Charts
        var regions: SurfaceShadowRegions?
        /// Whether the lights' layers are the scene's; else the shadow maps shade every light.
        var hasLights = true
        /// The sky's layer once it is the scene's; nil: the rooms' mean share of the sky stands in.
        var skyLayer: Int?
        /// The share of the sky's layer, as `GPUFrameUniforms.setSkyLayer(_:weight:)` has it: 0...1 over the rooms'
        /// mean, above 1 over the sky traced before, in the layer after it.
        var skyWeight: Float = 1
    }

    /// The scene's acceleration structure as a frame finds it.
    enum Acceleration {
        case ready(MetalRTAccelerationStructureFrame)
        /// Live frames build it in portions; more are to come.
        case building
        case unavailable
    }

    /// What a trace needs from its frame.
    struct TraceContext {
        let acceleration: () -> Acceleration
        let commandBuffer: MTLCommandBuffer
        /// Seconds between the display's refreshes: what a live frame must fit in.
        let displayInterval: CFTimeInterval
        /// Whether the camera moves, so that a late frame would show.
        let isCameraMoving: Bool
        /// The size of the frame, pixels.
        let frameSize: SIMD2<Int>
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

    /// Encodes one frame's traces into the layers of a texture, in as few encoders as its caller's copies allow.
    private final class LayerTrace {
        private let cache: MetalSurfaceShadowCache
        private let label: String
        private let target: MTLTexture
        private let grid: Grid
        private let frame: MetalRTAccelerationStructureFrame
        private let shadow: MTLComputePipelineState?
        private let sky: MTLComputePipelineState?
        private let commandBuffer: MTLCommandBuffer
        private var encoder: MTLComputeCommandEncoder?
        private var kernels: KernelBinding?
        /// Where the bound texels start: two lights traced whole in one encoder start at the same texel, and
        /// binding it again is redundant.
        private var boundOffset: Int?

        init(cache: MetalSurfaceShadowCache, label: String, target: MTLTexture, grid: Grid,
             frame: MetalRTAccelerationStructureFrame, shadow: MTLComputePipelineState?,
             sky: MTLComputePipelineState?, commandBuffer: MTLCommandBuffer) {
            self.cache = cache
            self.label = label
            self.target = target
            self.grid = grid
            self.frame = frame
            self.shadow = shadow
            self.sky = sky
            self.commandBuffer = commandBuffer
        }

        /// Traces `count` texels of the grid from `first` on; false when nothing could be encoded.
        func trace(_ light: GPURTShadowLight, layer: Int, texels first: Int, count: Int) -> Bool {
            guard let (encoder, state) = prepare(for: light, layer: layer, firstTexel: first) else { return false }

            dispatch(count, on: encoder, state: state)
            return true
        }

        /// Traces `count` of the texels `indices` lists, from its entry `first` on.
        func trace(_ light: GPURTShadowLight, layer: Int, listed indices: MTLBuffer, from first: Int,
                   count: Int) -> Bool {
            guard let (encoder, state) = prepare(for: light, layer: layer, firstTexel: 0) else { return false }

            encoder.setBuffer(indices, offset: first * MemoryLayout<UInt32>.stride, index: 4)
            dispatch(count, on: encoder, state: state)
            return true
        }

        /// Closes the encoder: the caller is done, or copies what was traced.
        func end() {
            encoder?.endEncoding()
            encoder = nil
            kernels = nil
            boundOffset = nil
        }

        private func prepare(for light: GPURTShadowLight, layer: Int,
                             firstTexel: Int) -> (MTLComputeCommandEncoder, MTLComputePipelineState)? {
            // The kernel first: an encoder without one would hold bindings without a use.
            guard (light.isSky ? sky : shadow) != nil, let encoder = encoder ?? makeEncoder(),
                  let state = kernels?.bind(for: light) else { return nil }

            let offset = firstTexel * MemoryLayout<LightmapAtlasLayout.Texel>.stride
            if boundOffset != offset {
                encoder.setBuffer(grid.texels, offset: offset, index: 0)
                boundOffset = offset
            }
            var light = light
            light.params.z = Float(layer)
            encoder.setBytes(&light, length: MemoryLayout<GPURTShadowLight>.stride, index: 1)
            return (encoder, state)
        }

        private func makeEncoder() -> MTLComputeCommandEncoder? {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }

            encoder.label = label
            encoder.setTexture(target, index: 0)
            encoder.setAccelerationStructure(frame.topLevelAccelerationStructure, bufferIndex: 2)
            for blas in frame.bottomLevelAccelerationStructures {
                encoder.useResource(blas, usage: .read)
            }
            self.encoder = encoder
            kernels = KernelBinding(cache: cache, encoder: encoder, shadow: shadow, sky: sky)
            return encoder
        }

        private func dispatch(_ count: Int, on encoder: MTLComputeCommandEncoder, state: MTLComputePipelineState) {
            encoder.dispatchThreads(
                MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: state.threadExecutionWidth, height: 1, depth: 1))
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

    private let layoutQueue = DispatchQueue(label: "Atomic.surface-shadow-layout", qos: .userInitiated)
    private var job: LayoutJob?
    private var requested: Request?
    private var cursor = 0
    private var transition = Transition()
    /// The sky layer's own arrival: it comes after the lights', which need not wait for it.
    private var skyTransition = Transition()
    /// A sky traced again easing in over the one before it, which the spare layer holds; nil when none is.
    private var skyCrossfade: Transition?
    /// The casters of the complete atlas at ``generation``: what a local update compares the scene with.
    private var bakedCasters: SurfaceShadowCasters?
    private var local: LocalUpdate?
    /// The one layer live frames trace into, copied to the atlas when it is whole. The forward pass reads the
    /// atlas's other layers meanwhile: traced in place, every frame's drawing would wait for its trace and every
    /// trace for the frame before.
    private var staging: MTLTexture?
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

    /// Texels of a light's layer the first live frames trace; `SurfaceShadowTraceBudget` takes it from there.
    static let initialTexelsPerFrame = 16_384

    private let device: MTLDevice
    private let meter = SurfaceShadowTraceMeter()
    private let kernel: SurfaceShadowKernel
    private let listedKernel: SurfaceShadowKernel
    private let skyKernel: SurfaceShadowKernel
    private let listedSkyKernel: SurfaceShadowKernel
    private let selectionKernel: SurfaceShadowKernel
    private(set) var totalBakedLayers = 0
    /// The atlas as it stands: one R16 layer per traced light.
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
    /// Points along each side of an opening the sky's rays aim at: 36 per opening. Fewer leave a room lit through a
    /// doorway mottled.
    private static let portalSamplesPerSide = 6

    /// The rooms of the sky's rays, as `rt_sky_bake` reads them.
    private lazy var skyRoomTexture = MetalRoomLightGridTexture(device: device)
    /// The sky frames trace now, and the openings its rays aim at as the kernels read them.
    private var sky: KeyedSky?
    private var skyPortalTables: MetalSkyPortalTables?
    /// The sky its layer of the atlas was traced with. The layer stands until another replaces it whole, even
    /// where rooms have come to see other openings.
    private var bakedSky: KeyedSky?

    /// What a sky texel costs at first guess, in lights' texels: its rays are as many more. The room that sees the
    /// most openings sets it, for any texel may be its.
    private var skyTexelCost: Int {
        let portalRays = (sky?.longestPortalList ?? 0) * Self.portalSamplesPerSide * Self.portalSamplesPerSide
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
        kernel = SurfaceShadowKernel(device: device, library: library, function: "rt_shadow_bake")
        listedKernel = SurfaceShadowKernel(device: device, library: library, function: "rt_shadow_bake_listed")
        skyKernel = SurfaceShadowKernel(device: device, library: library, function: "rt_sky_bake")
        listedSkyKernel = SurfaceShadowKernel(device: device, library: library, function: "rt_sky_bake_listed")
        selectionKernel = SurfaceShadowKernel(device: device, library: library, function: "surface_shadow_select")
    }

    func invalidate() {
        guard requested != nil || grid != nil || job != nil || unavailable != nil else { return }
        job = nil
        transition = Transition()
        skyTransition = Transition()
        skyCrossfade = nil
        requested = nil
        cursor = 0
        generation = nil
        baked = []
        bakedSky = nil
        texture = nil
        staging = nil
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
                sky: SurfaceSky? = nil, casterGeneration: UInt64, trace: TraceContext,
                stats: inout RendererStats) -> Output? {
        let lights = sky.map { lights + [skyLight(layer: lights.count, sky: $0)] } ?? lights
        let items = scene.items.filter(\.isLightmapped)
        guard !items.isEmpty else { invalidate(); return nil }

        let receivers = items.map {
            Receiver(mesh: RenderMeshResourceKey(meshID: $0.meshID, contentVersion: $0.meshContentVersion),
                     world: LightmapAtlasLayout.worldKey($0.worldMatrix))
        }
        let key = LayoutKey(receivers: receivers, texelSize: settings.texelSize,
                            limit: settings.maxAtlasSize, sharedOrder: sharedOrder)
        guard key != unavailable else { return nil }

        if incremental { meter.beginFrame(size: trace.frameSize) }
        // Wait for two matching snapshots. Animated cutaways can replace every wall each tick.
        let request = Request(layout: key, generation: casterGeneration, lights: lights,
                              skyAim: lights.last?.isSky == true ? self.sky?.aimKey ?? 0 : 0)
        let now = CACurrentMediaTime()
        if !fade { fadingRegions = nil }
        if preview {
            // Intensity edits leave the visibility key intact. Never resume a partial bake here.
            return local == nil ? standingLayers(for: request, live: incremental, now: now, stats: &stats) : nil
        }
        if incremental, let output = encodeLocalUpdate(scene: scene, request: request, settings: settings, fade: fade,
                                                       now: now, trace: trace, stats: &stats) {
            return output
        }
        abandonLocalUpdate()

        if fade, generation != casterGeneration, let grid, grid.key == key, let texture,
           baked.elementsEqual(lights, by: { $0 == $1 }) {
            let weight = transition.fadeOut(at: now)
            if weight > 0 {
                stats.surfaceShadowMapWeight = 1 - weight
                stats.surfaceShadowBakePending = true
                return Output(mask: texture, charts: grid.charts, skyLayer: Self.skyLayer(of: lights),
                              skyWeight: skyWeight(at: now))
            }
        }
        if request != requested {
            transition = Transition()
            fadingRegions = nil
            requested = request
            cursor = 0
            if incremental {
                stats.surfaceShadowBakePending = true
                return standingLayers(for: request, live: true, now: now, stats: &stats)
            }
        }
        return encodeWholeAtlas(scene: scene, items: items, request: request, settings: settings,
                                incremental: incremental, now: now, trace: trace, stats: &stats)
    }

    // MARK: - Whole atlas

    /// Traces the layers that are not the scene's, a frame's share of them when `incremental`.
    private func encodeWholeAtlas(scene: SceneRenderSnapshot, items: [RenderGeometrySnapshot], request: Request,
                                  settings: RendererLightmapSettings, incremental: Bool, now: CFTimeInterval,
                                  trace: TraceContext, stats: inout RendererStats) -> Output? {
        let lights = request.lights
        let hasSky = Self.skyLayer(of: lights) != nil
        // The kernels compile and the acceleration structure grows while the atlas is laid out.
        let shadowState = lights.count > (hasSky ? 1 : 0) ? kernel.result(waits: !incremental) : .finished(nil)
        let skyState = hasSky ? skyKernel.result(waits: !incremental) : .finished(nil)
        guard prepareGrid(key: request.layout, items: items, settings: settings, incremental: incremental,
                          stats: &stats), let grid else {
            if incremental, stats.surfaceShadowBakePending { _ = trace.acceleration() }
            return nil
        }
        // After the sky's layer, a spare one for the sky it replaces.
        prepareTexture(grid: grid, layerCount: lights.count + (hasSky ? 1 : 0))
        guard let texture else { return nil }

        if generation != request.generation {
            baked = Array(repeating: nil, count: lights.count)
            generation = request.generation
            bakedCasters = nil
            fadingRegions = nil
            skyTransition = Transition()
            skyCrossfade = nil
            cursor = 0
        }
        let dirty = lights.indices.filter {
            baked[$0] != lights[$0] || (lights[$0].isSky && bakedSky?.aimKey != request.skyAim)
        }
        if !dirty.isEmpty {
            guard case .finished(let shadow) = shadowState, case .finished(let sky) = skyState else {
                stats.surfaceShadowBakePending = true
                return standingLayers(for: request, live: true, now: now, stats: &stats)
            }
            switch trace.acceleration() {
            case .unavailable:
                return nil
            case .building:
                stats.surfaceShadowBakePending = true
                return standingLayers(for: request, live: true, now: now, stats: &stats)
            case .ready(let frame):
                guard traceLayers(dirty, of: lights, shadow: shadow, sky: sky, texture: texture, grid: grid,
                                  frame: frame, incremental: incremental, trace: trace, stats: &stats) else {
                    return nil
                }
            }
        }
        if !stats.surfaceShadowBakePending, bakedCasters == nil {
            bakedCasters = SurfaceShadowCasters(scene: scene)
            // The next edit will want them at once.
            if incremental {
                selectionKernel.prepare()
                listedKernel.prepare()
                if hasSky { listedSkyKernel.prepare() }
            }
        }
        return standingLayers(for: request, live: incremental, now: now, stats: &stats)
    }

    /// Traces the `dirty` layers in turn: whole ones for a still, a frame's share for a live frame. False when
    /// nothing could be encoded.
    private func traceLayers(_ dirty: [Int], of lights: [GPURTShadowLight], shadow: MTLComputePipelineState?,
                             sky: MTLComputePipelineState?, texture: MTLTexture, grid: Grid,
                             frame: MetalRTAccelerationStructureFrame, incremental: Bool, trace: TraceContext,
                             stats: inout RendererStats) -> Bool {
        guard let target = incremental ? prepareStaging(for: texture) : texture else { return false }

        let layers = LayerTrace(cache: self, label: "Bake surface RT visibility", target: target, grid: grid,
                                frame: frame, shadow: shadow, sky: sky, commandBuffer: trace.commandBuffer)
        defer { layers.end() }
        var spending = Spending(isListed: false, isUnlimited: !incremental)
        var completed = 0
        // A still traces its own layers whole: what a live frame has begun lies in the staging layer.
        if !incremental { cursor = 0 }
        for index in dirty {
            let light = lights[index]
            if cursor == 0 { meter.beginLayer(of: spending.kind(of: light)) }
            let count = spending.take(grid.count - cursor, for: light) { budget(for: $0, trace: trace) }
            guard count > 0, layers.trace(light, layer: incremental ? 0 : index, texels: cursor, count: count) else {
                break
            }

            stats.rayTracedShadowRayCount += count * Self.samples(for: light)
            cursor += count
            guard cursor == grid.count else { break }

            if incremental {
                layers.end()
                copyLayer(0, of: target, to: index, of: texture, commandBuffer: trace.commandBuffer)
            }
            baked[index] = light
            if light.isSky { bakedSky = self.sky }
            completed += 1
            cursor = 0
        }
        measure(spending, trace: trace)
        totalBakedLayers += completed
        stats.surfaceShadowLayerBakeCount = completed
        stats.surfaceShadowBakePending = completed < dirty.count
        return true
    }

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

    /// Makes the atlas texture for `grid` with `layerCount` layers, unless the one there fits.
    private func prepareTexture(grid: Grid, layerCount: Int) {
        guard texture?.arrayLength != layerCount else { return }

        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        // 16 bits: a room's share of the sky is a few hundredths, shown many times brighter. 8 bits showed as bands.
        descriptor.pixelFormat = .r16Unorm
        descriptor.width = grid.width
        descriptor.height = grid.height
        descriptor.arrayLength = layerCount
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "Surface RT visibility"
        generation = nil
    }

    /// The layer live frames trace into, the size of the atlas `texture`.
    private func prepareStaging(for texture: MTLTexture) -> MTLTexture? {
        if let staging, staging.width == texture.width, staging.height == texture.height { return staging }

        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = texture.pixelFormat
        descriptor.width = texture.width
        descriptor.height = texture.height
        descriptor.storageMode = .private
        descriptor.usage = .shaderWrite
        staging = device.makeTexture(descriptor: descriptor)
        staging?.label = "Surface RT visibility staging"
        return staging
    }

    private func copyLayer(_ sourceLayer: Int, of source: MTLTexture, to layer: Int, of destination: MTLTexture,
                           commandBuffer: MTLCommandBuffer) {
        guard let encoder = commandBuffer.makeBlitCommandEncoder() else { return }

        encoder.label = "Copy surface RT visibility layer"
        encoder.copy(from: source, sourceSlice: sourceLayer, sourceLevel: 0, to: destination,
                     destinationSlice: layer, destinationLevel: 0, sliceCount: 1, levelCount: 1)
        encoder.endEncoding()
    }

    /// The layers of the atlas that are the scene's as `request` has it, each easing in over what stood in for it
    /// when `live`; nil when none is. The maps shade the lights until all of theirs are traced, and the rooms' mean
    /// share of the sky stands in for its layer, so neither waits for the other.
    private func standingLayers(for request: Request, live: Bool, now: CFTimeInterval,
                                stats: inout RendererStats) -> Output? {
        guard let grid, let texture, grid.key == request.layout, generation == request.generation,
              baked.count == request.lights.count else {
            transition = Transition()
            skyTransition = Transition()
            return nil
        }

        let sky = Self.skyLayer(of: request.lights)
        let lights = request.lights.indices.filter { $0 != sky }
        let hasLights = !lights.isEmpty && lights.allSatisfy { baked[$0] == request.lights[$0] }
        let hasSky = sky.map { baked[$0] == request.lights[$0] } ?? false
        var output = Output(mask: texture, charts: grid.charts, hasLights: hasLights, skyLayer: hasSky ? sky : nil)
        guard live else { return hasLights || hasSky ? output : nil }

        if hasLights {
            stats.surfaceShadowMapWeight = 1 - transition.fadeIn(at: now)
            if stats.surfaceShadowMapWeight <= 0 { fadingRegions = nil }
            stats.surfaceShadowRegionCount = fadingRegions?.boxes.count ?? 0
            output.regions = fadingRegions
        } else {
            transition = Transition()
        }
        if hasSky {
            output.skyWeight = skyWeight(at: now)
            stats.surfaceSkyWeight = output.skyWeight > 1 ? output.skyWeight - 1 : output.skyWeight
        } else {
            skyTransition = Transition()
            skyCrossfade = nil
        }
        return hasLights || hasSky ? output : nil
    }

    /// The sky layer's share at `now` (``Output/skyWeight``).
    private func skyWeight(at now: CFTimeInterval) -> Float {
        let weight = max(skyTransition.fadeIn(at: now), Self.leastSkyShare)
        guard weight >= 1, let crossfaded = skyCrossfade?.fadeIn(at: now) else { return weight }
        guard crossfaded < 1 else {
            skyCrossfade = nil
            return 1
        }

        return 1 + max(crossfaded, Self.leastSkyShare)
    }

    /// The least share a sky that eases in has. At none, the first frame would read as one with no sky to come, and
    /// nothing would ask for the next; over an older sky, as one where the new sky is wholly there.
    private static let leastSkyShare: Float = 0.001

    /// The sky's layer among `lights`, the last, if it is traced.
    private static func skyLayer(of lights: [GPURTShadowLight]) -> Int? {
        lights.last?.isSky == true ? lights.count - 1 : nil
    }

    // MARK: - Budget

    /// What one frame's traces have taken of its budget, over kinds of trace that cost unlike amounts.
    private struct Spending {
        let isListed: Bool
        /// Whether the frame traces all there is: a still.
        let isUnlimited: Bool
        /// The share of the frame left, 0...1.
        private var remaining = 1.0
        /// The only kind traced so far with the budget it had; nil once there are two.
        private(set) var measured: (kind: SurfaceShadowTraceMeter.Kind, texels: Int)?
        private var hasTaken = false

        init(isListed: Bool, isUnlimited: Bool) {
            self.isListed = isListed
            self.isUnlimited = isUnlimited
        }

        /// Whether the frame's whole budget went to one kind, so that its time says what the budget costs.
        var isMeasurable: Bool { !isUnlimited && measured != nil && remaining <= 0.01 }

        func kind(of light: GPURTShadowLight) -> SurfaceShadowTraceMeter.Kind {
            SurfaceShadowTraceMeter.Kind(isSky: light.isSky, isListed: isListed)
        }

        /// How many of `count` texels of `light` the frame still has room for, taken from it.
        mutating func take(_ count: Int, for light: GPURTShadowLight,
                           budget: (SurfaceShadowTraceMeter.Kind) -> Int) -> Int {
            guard !isUnlimited else { return count }

            let kind = kind(of: light)
            let texels = budget(kind)
            let taken = min(count, Int(Double(texels) * remaining))
            guard taken > 0 else { return 0 }

            remaining = taken < count ? 0 : remaining - Double(taken) / Double(texels)
            measured = !hasTaken || measured?.kind == kind ? (kind, texels) : nil
            hasTaken = true
            return taken
        }
    }

    /// Texels a live frame may trace of `kind`; none while the camera moves and a trace would make the frame late.
    private func budget(for kind: SurfaceShadowTraceMeter.Kind, trace: TraceContext) -> Int {
        guard !trace.isCameraMoving || !meter.yieldsToCamera(kind) else { return 0 }

        return meter.texels(for: kind, initialTexels: Self.initialTexelsPerFrame / (kind.isSky ? skyTexelCost : 1))
    }

    private func measure(_ spending: Spending, trace: TraceContext) {
        guard spending.isMeasurable, let measured = spending.measured else { return }

        meter.measure(measured.kind, texels: measured.texels, displayInterval: trace.displayInterval,
                      commandBuffer: trace.commandBuffer)
    }

    // MARK: - Local update

    /// Brings a complete atlas up to date where casters moved or a room came to see the sky through other openings,
    /// if that is all that changed: around moved casters the maps stand in until their texels are traced again, and
    /// the sky's layer stands as it was. Nil when the atlas must be handled whole.
    private func encodeLocalUpdate(scene: SceneRenderSnapshot, request: Request, settings: RendererLightmapSettings,
                                   fade: Bool, now: CFTimeInterval, trace: TraceContext,
                                   stats: inout RendererStats) -> Output? {
        let lights = request.lights
        let casterGeneration = request.generation
        let hasNewAim = lights.last?.isSky == true && bakedSky?.aimKey != request.skyAim
        var update = local ?? LocalUpdate()
        guard let grid, grid.key == request.layout, let texture, let generation, let bakedCasters,
              generation != casterGeneration || !update.touched.isEmpty || hasNewAim,
              baked.count == lights.count, baked.elementsEqual(lights, by: { $0 == $1 }) else { return nil }
        let casters = SurfaceShadowCasters(scene: scene)
        guard let moved = casters.moved(since: bakedCasters), generation == casterGeneration || !moved.isEmpty else {
            return nil
        }

        let regions = SurfaceShadowRegions(boxes: update.touched + moved, texelSize: settings.texelSize)
        let output: Output
        var isAtlasFree = true
        if let regions {
            // The maps take the regions over, fading in while the atlas there is still whole.
            output = Output(mask: texture, charts: grid.charts, regions: regions, skyLayer: Self.skyLayer(of: lights),
                            skyWeight: skyWeight(at: now))
            let atlasShare = fade ? transition.fadeOut(at: now) : 0
            fadingRegions = nil
            stats.surfaceShadowMapWeight = 1 - atlasShare
            stats.surfaceShadowRegionCount = regions.boxes.count
            isAtlasFree = atlasShare <= 0
        } else if hasNewAim, let standing = standingLayers(for: request, live: true, now: now, stats: &stats) {
            // No caster moved: every light's layer is right, and only the sky is traced again.
            output = standing
        } else {
            return nil
        }
        stats.surfaceShadowBakePending = true

        // Wait for the casters to settle, and for the atlas to give way before it is written.
        guard update.generation == casterGeneration else {
            update.generation = casterGeneration
            update.selection = nil
            local = update
            return output
        }
        guard isAtlasFree,
              let lists = selectedTexels(for: regions, request: request, grid: grid, update: &update,
                                         queue: trace.commandBuffer.commandQueue) else {
            local = update
            return output
        }
        update.touched = regions?.boxes ?? []
        guard traceListed(lists, lights: lights, texture: texture, grid: grid, fade: fade, update: &update,
                          trace: trace, stats: &stats) else {
            local = update
            return output
        }

        // Complete again: the atlas is the scene's, and it fades in where it was traced.
        self.generation = casterGeneration
        self.bakedCasters = casters
        if lights.last?.isSky == true { bakedSky = sky }
        requested = request
        cursor = 0
        local = nil
        stats.surfaceShadowBakePending = false
        if regions != nil { fadingRegions = fade ? regions : nil }
        return standingLayers(for: request, live: true, now: now, stats: &stats)
    }

    /// The texels to trace again for `regions` and for the rooms that see the sky through other openings, per light;
    /// nil while they are being picked.
    private func selectedTexels(for regions: SurfaceShadowRegions?, request: Request, grid: Grid,
                                update: inout LocalUpdate,
                                queue: MTLCommandQueue) -> [SurfaceShadowTexelSelection.List]? {
        let selected = update.selection
        if selected == nil || selected?.regions != regions || selected?.lights != request.lights
            || selected?.skyAim != request.skyAim {
            guard case .finished(let pipeline?) = selectionKernel.result(waits: false) else { return nil }

            let skyChange = bakedSky.flatMap { old in
                sky.flatMap { new in old.aimKey == new.aimKey ? nil : SurfaceSkyChange(from: old.sky, to: new.sky) }
            }
            let selection = SurfaceShadowTexelSelection(regions: regions, lights: request.lights,
                                                        skyAim: request.skyAim)
            selection.encode(texels: grid.texels, count: grid.count, skyChange: skyChange, pipeline: pipeline,
                             queue: queue)
            update.selection = selection
            update.light = 0
            update.cursor = 0
        }
        guard case .finished(let lists) = update.selection?.result() else { return nil }

        // A list that could not be made is picked again next frame.
        if lists == nil { update.selection = nil }
        return lists
    }

    /// Traces the listed texels again within the frame's budget; true once every light's are done. With `fade` the
    /// sky that was there is kept for the new one to ease in over.
    private func traceListed(_ lists: [SurfaceShadowTexelSelection.List], lights: [GPURTShadowLight],
                             texture: MTLTexture, grid: Grid, fade: Bool, update: inout LocalUpdate,
                             trace: TraceContext, stats: inout RendererStats) -> Bool {
        while update.light < lists.count, lists[update.light].count == 0 {
            update.light += 1
        }
        guard update.light < lists.count else { return true }
        let shadowState = listedKernel.result(waits: false)
        let skyState = lights.contains(where: \.isSky) ? listedSkyKernel.result(waits: false) : .finished(nil)
        guard case .finished(let shadow) = shadowState, case .finished(let sky) = skyState,
              case .ready(let frame) = trace.acceleration(),
              let staging = prepareStaging(for: texture) else { return false }

        let layers = LayerTrace(cache: self, label: "Trace moved surface RT visibility", target: staging, grid: grid,
                                frame: frame, shadow: shadow, sky: sky, commandBuffer: trace.commandBuffer)
        defer { layers.end() }
        var spending = Spending(isListed: true, isUnlimited: false)
        while update.light < lists.count {
            let list = lists[update.light]
            let light = lights[update.light]
            if list.count > 0 {
                let count = spending.take(list.count - update.cursor, for: light) { budget(for: $0, trace: trace) }
                guard count > 0 else { break }

                if update.cursor == 0 {
                    layers.end()
                    copyLayer(update.light, of: texture, to: 0, of: staging, commandBuffer: trace.commandBuffer)
                }
                guard layers.trace(light, layer: 0, listed: list.indices, from: update.cursor, count: count) else {
                    break
                }

                stats.rayTracedShadowRayCount += count * Self.samples(for: light)
                stats.surfaceShadowRetracedTexelCount += count
                update.cursor += count
                guard update.cursor >= list.count else { break }

                layers.end()
                if light.isSky, fade {
                    copyLayer(update.light, of: texture, to: update.light + 1, of: texture,
                              commandBuffer: trace.commandBuffer)
                    skyCrossfade = Transition()
                }
                copyLayer(0, of: staging, to: update.light, of: texture, commandBuffer: trace.commandBuffer)
            }
            update.light += 1
            update.cursor = 0
        }
        measure(spending, trace: trace)
        return update.light >= lists.count
    }

    // MARK: - Kernels

    /// Rays per texel for `light`'s layer.
    private static func samples(for light: GPURTShadowLight) -> Int {
        light.isSky ? skySampleCount : sampleCount
    }

    /// The sky's entry among the lights, at `layer`, keyed by the rooms its rays may end in. Which openings they aim
    /// at is ``Request/skyAim``: a change of that alone traces only the rooms it concerns.
    private func skyLight(layer: Int, sky: SurfaceSky) -> GPURTShadowLight {
        if self.sky?.sky != sky {
            let keyed = KeyedSky(sky)
            if skyPortalTables == nil || self.sky?.aimKey != keyed.aimKey || self.sky?.shapeKey != keyed.shapeKey {
                skyPortalTables = MetalSkyPortalTables(sky: sky, device: device)
            }
            self.sky = keyed
            skyRoomTexture.update(to: sky.rooms)
        } else {
            // An equal sky may lie in other arrays: with these kept, the next frame's comparison sees one storage
            // instead of going through every cell.
            self.sky?.sky = sky
        }
        return GPURTShadowLight(positionOrDirectionAndType: SIMD4<Float>(0, 1, 0, GPURTShadowLight.skyType),
                                params: SIMD4<Float>(0, 0, Float(layer), self.sky?.shapeKey ?? 0))
    }

    /// Binds the rooms the sky's rays may end in and the openings they aim at (`texture(1)`, `texture(2)`,
    /// `buffer(5)`, `buffer(6)`, `buffer(7)`).
    fileprivate func bindSkyRooms(on encoder: MTLComputeCommandEncoder) {
        var uniforms = GPURTSkyRooms()
        if let rooms = sky?.sky.rooms, let roomTexture = skyRoomTexture.texture {
            uniforms.grid = SIMD4<Float>(rooms.origin.x, rooms.origin.y, Float(rooms.columns), Float(rooms.rows))
            uniforms.params = SIMD4<Float>(rooms.cellSize, rooms.floorHeight, rooms.ceilingHeight, 1)
            encoder.setTexture(roomTexture, index: 1)
        } else {
            encoder.setTexture(emptyRoomTexture, index: 1)
        }
        uniforms.portals = SIMD4<Float>(Float(sky?.sky.portals.count ?? 0), Float(Self.portalSamplesPerSide),
                                        sky?.sky.rooms?.faceOffset ?? 0, 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<GPURTSkyRooms>.stride, index: 5)
        encoder.setTexture(skyPortalTables?.ranges, index: 2)
        encoder.setBuffer(skyPortalTables?.portals, offset: 0, index: 6)
        encoder.setBuffer(skyPortalTables?.indices, offset: 0, index: 7)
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
