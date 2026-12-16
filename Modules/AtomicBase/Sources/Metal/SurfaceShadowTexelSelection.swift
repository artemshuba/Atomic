import Foundation
@preconcurrency import Metal

/// The atlas texels inside a set of surface-shadow regions, and for the sky also those of the rooms that see it
/// through other openings, picked per light on the GPU (`surface_shadow_select`): the only texels a local update traces
/// again. The atlas has a million texels for each of several lights; a loop over them on the CPU held the shadow
/// maps in its place for tens of seconds in a Debug build.
final class SurfaceShadowTexelSelection: @unchecked Sendable {
    /// One light's texels: the first `count` entries of `indices` point into the atlas's texel buffer.
    struct List {
        let indices: MTLBuffer
        let count: Int
    }

    enum State {
        case selecting
        /// One list per light, in the lights' order; nil when they could not be made.
        case finished([List]?)
    }

    /// Nil when no caster moved.
    let regions: SurfaceShadowRegions?
    let lights: [GPURTShadowLight]
    /// The key of the openings the sky's rays are to aim at (``SurfaceSky/aimKey``).
    let skyAim: Int
    private let lock = NSLock()
    private var state = State.selecting

    /// A selection for `regions` and `lights`, to be picked by ``encode(texels:count:skyChange:pipeline:queue:)``.
    init(regions: SurfaceShadowRegions?, lights: [GPURTShadowLight], skyAim: Int) {
        self.regions = regions
        self.lights = lights
        self.skyAim = skyAim
    }

    func result() -> State { lock.withLock { state } }

    /// Has the GPU pick, among the atlas's `count` packed `texels` (position and normal), those whose light the regions
    /// or `skyChange` may have changed. The command buffer is the selection's own: its end tells the counts.
    func encode(texels: MTLBuffer, count: Int, skyChange: SurfaceSkyChange?, pipeline: MTLComputePipelineState,
                queue: MTLCommandQueue) {
        let device = queue.device
        guard let commandBuffer = queue.makeCommandBuffer(),
              let counts = device.makeBuffer(length: max(lights.count, 1) * MemoryLayout<UInt32>.stride,
                                             options: .storageModeShared),
              let changedCells = Self.makeCellBuffer(for: skyChange, device: device),
              let lists = makeListBuffers(texelCount: count, device: device),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            finish(nil)
            return
        }

        commandBuffer.label = "Select moved surface RT visibility"
        encoder.label = "Select moved surface RT visibility"
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(texels, offset: 0, index: 0)
        encoder.setBuffer(changedCells, offset: 0, index: 2)
        for (index, light) in lights.enumerated() {
            var selection = GPUSurfaceShadowSelection(light: light)
            regions?.write(to: &selection, light: light)
            if light.isSky { skyChange?.write(to: &selection) }
            encoder.setBytes(&selection, length: MemoryLayout<GPUSurfaceShadowSelection>.stride, index: 1)
            encoder.setBuffer(lists[index], offset: 0, index: 3)
            encoder.setBuffer(counts, offset: index * MemoryLayout<UInt32>.stride, index: 4)
            encoder.dispatchThreads(
                MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pipeline.maxTotalThreadsPerThreadgroup, height: 1, depth: 1))
        }
        encoder.endEncoding()

        commandBuffer.addCompletedHandler { [self] buffer in
            guard buffer.status == .completed else {
                finish(nil)
                return
            }
            let picked = counts.contents().bindMemory(to: UInt32.self, capacity: lists.count)
            finish(lists.indices.map { List(indices: lists[$0], count: Int(picked[$0])) })
        }
        commandBuffer.commit()
    }

    private func finish(_ lists: [List]?) {
        lock.withLock { state = .finished(lists) }
    }

    /// Room for every texel, per light: how many will be picked only the GPU finds out.
    private func makeListBuffers(texelCount: Int, device: MTLDevice) -> [MTLBuffer]? {
        let buffers = lights.compactMap { _ in
            device.makeBuffer(length: max(texelCount, 1) * MemoryLayout<UInt32>.stride, options: .storageModePrivate)
        }
        return buffers.count == lights.count ? buffers : nil
    }

    /// The cells that see other openings; one that does not where none do: the kernel's argument must be bound.
    private static func makeCellBuffer(for change: SurfaceSkyChange?, device: MTLDevice) -> MTLBuffer? {
        let cells = change?.changedCells ?? [0]
        return device.makeBuffer(bytes: cells, length: cells.count, options: .storageModeShared)
    }
}
