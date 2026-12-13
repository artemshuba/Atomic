import Foundation
import Metal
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
            let bytes = layout.texels.count * MemoryLayout<SIMD4<Float>>.stride
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else { return nil }
            let positions = buffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: layout.texels.count)
            for index in layout.texels.indices { positions[index] = layout.texels[index].position }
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
                sharedOrder: [LightmapAtlasLayout.ChartKey]?, lights: [GPURTShadowLight],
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
        if request != requested {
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
        guard !dirty.isEmpty else { return (texture, grid.charts) }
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
            encoder.setBuffer(grid.texels, offset: cursor * MemoryLayout<SIMD4<Float>>.stride, index: 0)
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
        return stats.surfaceShadowBakePending ? nil : (texture, grid.charts)
    }
}
