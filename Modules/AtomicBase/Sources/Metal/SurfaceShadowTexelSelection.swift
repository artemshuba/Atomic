import Foundation
import Metal

/// The atlas texels inside a set of surface-shadow regions, and for the sky also those of the rooms that see it
/// through other openings, picked per light off the render worker: the only texels a local update traces again. One
/// immutable request in flight; only the result and a call to stop cross the lock.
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

    /// Texels looked at between two checks of whether the selection is still wanted.
    private static let texelsPerCheck = 4096

    /// Nil when no caster moved.
    let regions: SurfaceShadowRegions?
    let lights: [GPURTShadowLight]
    /// The key of the openings the sky's rays are to aim at (``SurfaceSky/aimKey``).
    let skyAim: Int
    /// The sky the atlas was traced with and the one it is to have, when their openings differ.
    private let skies: (old: SurfaceSky, new: SurfaceSky)?
    /// The atlas's packed texels (position and normal), in shared storage: read here while the GPU reads them too.
    private let texels: MTLBuffer
    private let count: Int
    private let device: MTLDevice
    private let lock = NSLock()
    private var state = State.selecting
    private var isCancelled = false

    /// A selection over the `count` texels of `texels` for `regions`, `lights` and the change between `skies`.
    init(regions: SurfaceShadowRegions?, lights: [GPURTShadowLight], skies: (old: SurfaceSky, new: SurfaceSky)?,
         skyAim: Int, texels: MTLBuffer, count: Int, device: MTLDevice) {
        self.regions = regions
        self.lights = lights
        self.skies = skies
        self.skyAim = skyAim
        self.texels = texels
        self.count = count
        self.device = device
    }

    func result() -> State { lock.withLock { state } }

    /// Stops the selection, or keeps it from starting: a moving caster asks for a new one every frame, and those it
    /// has left behind would hold up the one it rests on.
    func cancel() {
        lock.withLock { isCancelled = true }
    }

    /// Picks the texels whose light the regions may change, for every light.
    func run() {
        let packed = texels.contents().bindMemory(to: LightmapAtlasLayout.Texel.self, capacity: count)
        let skyChange = skies.flatMap { SurfaceSkyChange(from: $0.old, to: $0.new) }
        var lists = [List]()
        for light in lights {
            let change = light.isSky ? skyChange : nil
            var picked = [UInt32]()
            for index in 0..<count where regions != nil || change != nil {
                if index.isMultiple(of: Self.texelsPerCheck), lock.withLock({ isCancelled }) { return }

                let position = packed[index].position
                let point = SIMD3(position.x, position.y, position.z)
                let normal = packed[index].normal
                let isNearMoved = regions.map { $0.share(at: point, light: light) > 0 } ?? false
                let seesOtherOpenings = change?.contains(point, normal: SIMD3(normal.x, normal.y, normal.z)) ?? false
                if isNearMoved || seesOtherOpenings {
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
