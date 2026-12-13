import Foundation
import Metal

/// The atlas texels inside a set of surface-shadow regions, picked per light off the render worker: the
/// only texels a local update traces again. One immutable request in flight; only the result crosses the
/// lock.
final class SurfaceShadowTexelSelection: @unchecked Sendable {
    /// One light's texels: indices into the atlas's texel buffer.
    struct List {
        let indices: MTLBuffer?
        let count: Int
    }

    enum State {
        case selecting
        /// One list per light, in the lights' order; nil when a buffer could not be made.
        case finished([List]?)
    }

    let regions: SurfaceShadowRegions
    let lights: [GPURTShadowLight]
    /// The atlas's packed texels (position and normal), in shared storage: read here while the GPU reads them too.
    private let texels: MTLBuffer
    private let count: Int
    private let device: MTLDevice
    private let lock = NSLock()
    private var state = State.selecting

    /// A selection over the `count` texels of `texels` for `regions` and `lights`.
    init(regions: SurfaceShadowRegions, lights: [GPURTShadowLight], texels: MTLBuffer, count: Int, device: MTLDevice) {
        self.regions = regions
        self.lights = lights
        self.texels = texels
        self.count = count
        self.device = device
    }

    func result() -> State { lock.withLock { state } }

    /// Picks the texels whose light the regions may change, for every light.
    func run() {
        let packed = texels.contents().bindMemory(to: LightmapAtlasLayout.Texel.self, capacity: count)
        var lists = [List]()
        for light in lights {
            var picked = [UInt32]()
            for index in 0..<count {
                let position = packed[index].position
                let point = SIMD3(position.x, position.y, position.z)
                if regions.share(at: point, light: light) > 0 {
                    picked.append(UInt32(index))
                }
            }
            guard !picked.isEmpty else {
                lists.append(List(indices: nil, count: 0))
                continue
            }
            guard let buffer = device.makeBuffer(bytes: picked, length: picked.count * MemoryLayout<UInt32>.stride,
                                                 options: .storageModeShared) else {
                lock.withLock { state = .finished(nil) }
                return
            }
            lists.append(List(indices: buffer, count: picked.count))
        }
        lock.withLock { state = .finished(lists) }
    }
}
