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

    private let layoutQueue = DispatchQueue(label: "Atomic.surface-shadow-layout", qos: .utility)
    private var job: LayoutJob?
    private var requested: Request?
    private var cursor = 0
    private var transition = Transition()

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
    private(set) var totalBakedLayers = 0
    private var unavailable: LayoutKey?
    private var grid: Grid?
    private var texture: MTLTexture?
    private var generation: UInt64?
    private var baked: [GPURTShadowLight?] = []
    // Stable samples replace the screen path's frame-to-frame jitter and TAA.
    private static let sampleCount = 16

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
    }

    /// Regular shadow maps cover a changing scene and all partially written atlas layers.
    /// Stills bypass the queue and finish all outstanding work in their own command buffer.
    func encode(scene: SceneRenderSnapshot, settings: RendererLightmapSettings, incremental: Bool,
                preview: Bool, fade: Bool, sharedOrder: [LightmapAtlasLayout.ChartKey]?, lights: [GPURTShadowLight],
                casterGeneration: UInt64, accelerationFrame: () -> MetalRTAccelerationStructureFrame?,
                commandBuffer: MTLCommandBuffer, stats: inout RendererStats)
        -> (mask: MTLTexture, charts: MetalLightmapPass.Charts)? {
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
        if !fade { transition = Transition() }
        if preview {
            // Intensity edits leave the visibility key intact. Never resume a partial bake here.
            guard let grid, let texture, grid.key == key, generation == casterGeneration,
                  baked.elementsEqual(lights, by: { $0 == $1 }) else {
                transition = Transition()
                return nil
            }
            return (texture, grid.charts)
        }
        if fade, generation != casterGeneration, let grid, grid.key == key, let texture,
           baked.elementsEqual(lights, by: { $0 == $1 }) {
            let weight = transition.fadeOut(at: now)
            if weight > 0 {
                stats.surfaceShadowMapWeight = 1 - weight
                stats.surfaceShadowBakePending = true
                return (texture, grid.charts)
            }
        }
        if request != requested {
            transition = Transition()
            requested = request
            cursor = 0
            if incremental {
                stats.surfaceShadowBakePending = true
                return nil
            }
        }
        if key != grid?.key {
            if incremental {
                if let job, case .finished(let result) = job.result() {
                    self.job = nil
                    if job.key == key {
                        guard let result else { unavailable = key; return nil }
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
                    return nil
                }
            } else {
                job = nil
                grid = LayoutJob(key: key, device: device).makeGrid(items: items, settings: settings)
            }
            texture = nil
        }
        guard let grid, let pipeline else { return nil }
        if texture?.arrayLength != lights.count {
            let descriptor = MTLTextureDescriptor()
            descriptor.textureType = .type2DArray
            descriptor.pixelFormat = .r8Unorm
            descriptor.width = grid.width
            descriptor.height = grid.height
            descriptor.arrayLength = lights.count
            descriptor.storageMode = .private
            descriptor.usage = [.shaderRead, .shaderWrite]
            texture = device.makeTexture(descriptor: descriptor)
            texture?.label = "Surface RT visibility"
            generation = nil
        }
        guard let texture else { return nil }
        if generation != casterGeneration {
            baked = Array(repeating: nil, count: lights.count)
            generation = casterGeneration
            cursor = 0
        }
        let dirty = lights.indices.filter { baked[$0] != lights[$0] }
        guard !dirty.isEmpty else {
            if fade { stats.surfaceShadowMapWeight = 1 - transition.fadeIn(at: now) }
            return (texture, grid.charts)
        }
        guard let frame = accelerationFrame(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        encoder.label = "Bake surface RT visibility"
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0)
        encoder.setAccelerationStructure(frame.topLevelAccelerationStructure, bufferIndex: 2)
        for blas in frame.bottomLevelAccelerationStructures {
            encoder.useResource(blas, usage: .read)
        }
        var samples = UInt32(Self.sampleCount)
        encoder.setBytes(&samples, length: MemoryLayout<UInt32>.stride, index: 3)
        var budget = incremental ? Self.texelsPerFrame : Int.max
        var completed = 0
        for index in dirty where budget > 0 {
            var light = lights[index]
            let count = min(grid.count - cursor, budget)
            encoder.setBuffer(grid.texels, offset: cursor * MemoryLayout<LightmapAtlasLayout.Texel>.stride, index: 0)
            encoder.setBytes(&light, length: MemoryLayout<GPURTShadowLight>.stride, index: 1)
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            stats.rayTracedShadowRayCount += count * Self.sampleCount
            budget -= count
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
        if fade { stats.surfaceShadowMapWeight = 1 - transition.fadeIn(at: now) }
        return (texture, grid.charts)
    }
}
