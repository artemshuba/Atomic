import Foundation

/// A tile of the terrain quadtree. Level 0 is the whole extent; each level halves the side.
public struct TerrainTileAddress: Hashable, Sendable, CustomStringConvertible {
    public var level: Int
    public var x: Int
    public var z: Int

    public init(level: Int, x: Int, z: Int) {
        self.level = level
        self.x = x
        self.z = z
    }

    public static let root = TerrainTileAddress(level: 0, x: 0, z: 0)

    public var children: [TerrainTileAddress] {
        [(0, 0), (1, 0), (0, 1), (1, 1)].map { TerrainTileAddress(level: level + 1, x: x * 2 + $0.0, z: z * 2 + $0.1) }
    }

    public var parent: TerrainTileAddress? {
        level == 0 ? nil : TerrainTileAddress(level: level - 1, x: x >> 1, z: z >> 1)
    }

    /// Whether `other` is this tile or lies inside it.
    public func contains(_ other: TerrainTileAddress) -> Bool {
        guard other.level >= level else { return false }
        let shift = other.level - level
        return other.x >> shift == x && other.z >> shift == z
    }

    /// The tile's minimum corner (x, z) and side length within `extent`.
    public func region(in extent: TerrainExtent) -> (origin: SIMD2<Double>, size: Double) {
        let size = extent.size / Double(1 << level)
        return (extent.origin + SIMD2(Double(x), Double(z)) * size, size)
    }

    public var description: String { "L\(level)(\(x),\(z))" }
}

/// One tile's heights on a fixed grid, with what selection needs to judge it.
///
/// The grid has `resolution` samples per side across the tile, edge-aligned, so neighbouring tiles at
/// one level share their border samples exactly. A one-sample apron around it lets normals at the
/// border use the same neighbours on both sides.
public struct TerrainPage: Sendable {
    public let address: TerrainTileAddress
    /// Samples per side across the tile (the vertex grid of a tile mesh).
    public let resolution: Int
    /// Metres between samples.
    public let spacing: Double
    /// `(resolution + 2)²` heights including the apron, row by row (z), apron first.
    public let heights: [Float]
    public let minHeight: Float
    public let maxHeight: Float
    /// The largest vertical difference between this grid (read bilinearly) and the source, sampled
    /// between grid samples: how wrong the tile looks if it is not split.
    public let geometricError: Float
    /// Baked albedo and normal pages, when the page was built with a shading resolution.
    public let shading: TerrainShadingPage?

    /// Height at grid sample (i, j); -1 and `resolution` reach into the apron.
    @inline(__always)
    public func height(i: Int, j: Int) -> Float {
        heights[(j + 1) * (resolution + 2) + i + 1]
    }

    /// Bytes this page holds (for cache budgets).
    public var byteSize: Int { heights.count * MemoryLayout<Float>.stride + (shading?.byteSize ?? 0) + 64 }

    /// Samples `source` for one tile.
    ///
    /// - Performance: About `(resolution + 2)² + 4·(resolution − 1)²` source samples.
    /// - Parameter shading: When set, also bakes the tile's shading pages at that resolution, with the
    ///   surface's layers if there is one (see ``TerrainShadingPage``).
    public static func build(_ address: TerrainTileAddress, extent: TerrainExtent, resolution: Int,
                             source: any TerrainHeightSource,
                             shading: (resolution: Int, surface: TerrainSurface?)? = nil) -> TerrainPage {
        precondition(resolution >= 2, "a tile needs at least two samples per side")
        let region = address.region(in: extent)
        let spacing = region.size / Double(resolution - 1)
        let side = resolution + 2
        var heights = [Float](repeating: 0, count: side * side)
        var low = Float.greatestFiniteMagnitude, high = -Float.greatestFiniteMagnitude
        for j in -1...resolution {
            for i in -1...resolution {
                let h = source.height(atX: region.origin.x + Double(i) * spacing, z: region.origin.y + Double(j) * spacing)
                heights[(j + 1) * side + i + 1] = h
                if i >= 0, j >= 0, i < resolution, j < resolution {
                    low = min(low, h)
                    high = max(high, h)
                }
            }
        }
        // Error: the source between samples against the grid's bilinear surface there.
        var error: Float = 0
        for j in 0..<(resolution - 1) {
            for i in 0..<(resolution - 1) {
                let a = heights[(j + 1) * side + i + 1], b = heights[(j + 1) * side + i + 2]
                let c = heights[(j + 2) * side + i + 1], d = heights[(j + 2) * side + i + 2]
                for (fu, fv) in [(0.5, 0.0), (0.0, 0.5), (0.5, 0.5)] as [(Float, Float)] {
                    let interpolated = (a + (b - a) * fu) + ((c + (d - c) * fu) - (a + (b - a) * fu)) * fv
                    let actual = source.height(atX: region.origin.x + (Double(i) + Double(fu)) * spacing,
                                               z: region.origin.y + (Double(j) + Double(fv)) * spacing)
                    error = max(error, abs(actual - interpolated))
                    low = min(low, actual)
                    high = max(high, actual)
                }
            }
        }
        let pages = shading.map {
            TerrainShadingPage.build(address, extent: extent, resolution: $0.resolution, heights: source, surface: $0.surface)
        }
        return TerrainPage(address: address, resolution: resolution, spacing: spacing, heights: heights,
                           minHeight: low, maxHeight: high, geometricError: error, shading: pages)
    }
}

/// Resident pages under a byte budget, least recently used first out. Pinned pages are never evicted.
///
/// Not thread-safe: owned by one consumer (the terrain component on the main actor).
public final class TerrainPageCache {
    public let byteBudget: Int
    public private(set) var byteCount = 0
    private var pages: [TerrainTileAddress: (page: TerrainPage, lastUse: UInt64)] = [:]
    private var pinned: Set<TerrainTileAddress> = []
    private var clock: UInt64 = 0

    public init(byteBudget: Int) {
        self.byteBudget = byteBudget
    }

    public var count: Int { pages.count }

    /// The page if resident; marks it used.
    public func page(_ address: TerrainTileAddress) -> TerrainPage? {
        guard var entry = pages[address] else { return nil }
        clock += 1
        entry.lastUse = clock
        pages[address] = entry
        return entry.page
    }

    /// The page if resident, without marking it used.
    public func peek(_ address: TerrainTileAddress) -> TerrainPage? { pages[address]?.page }

    public func insert(_ page: TerrainPage) {
        clock += 1
        if let old = pages[page.address] { byteCount -= old.page.byteSize }
        pages[page.address] = (page, clock)
        byteCount += page.byteSize
        evictOverBudget()
    }

    /// Pages that must stay resident (the committed tiles, collision's pages) whatever the budget.
    public func setPinned(_ addresses: Set<TerrainTileAddress>) {
        pinned = addresses
        evictOverBudget()
    }

    private func evictOverBudget() {
        guard byteCount > byteBudget else { return }
        let candidates = pages.filter { !pinned.contains($0.key) }.sorted { $0.value.lastUse < $1.value.lastUse }
        for (address, entry) in candidates {
            guard byteCount > byteBudget else { break }
            pages[address] = nil
            byteCount -= entry.page.byteSize
        }
    }
}

/// Builds requested pages: inline (deterministic, budgeted per collection) or on background threads.
public protocol TerrainPageExecutor: AnyObject {
    /// Asks for a page; repeated requests for a pending page are ignored.
    func request(_ address: TerrainTileAddress, build: @escaping @Sendable () -> TerrainPage)
    /// Pages finished since the last call.
    func collect() -> [TerrainPage]
    /// Requests not yet collected.
    var pendingCount: Int { get }
}

/// Builds requested pages on the caller's thread when collected, at most `pagesPerCollection` at a
/// time, nearest-requested first. Deterministic: for tests and for hosts that want a fixed budget.
public final class InlineTerrainPageExecutor: TerrainPageExecutor {
    public var pagesPerCollection: Int
    private var queue: [(TerrainTileAddress, @Sendable () -> TerrainPage)] = []
    private var queued: Set<TerrainTileAddress> = []

    public init(pagesPerCollection: Int = 8) {
        self.pagesPerCollection = max(1, pagesPerCollection)
    }

    public func request(_ address: TerrainTileAddress, build: @escaping @Sendable () -> TerrainPage) {
        guard queued.insert(address).inserted else { return }
        queue.append((address, build))
    }

    public func collect() -> [TerrainPage] {
        let batch = queue.prefix(pagesPerCollection)
        queue.removeFirst(batch.count)
        let pages = batch.map { $0.1() }
        for page in pages { queued.remove(page.address) }
        return pages
    }

    public var pendingCount: Int { queue.count }
}

/// Builds requested pages concurrently on a global queue.
public final class ConcurrentTerrainPageExecutor: TerrainPageExecutor, @unchecked Sendable {
    private let lock = NSLock()
    private var pending: Set<TerrainTileAddress> = []
    private var finished: [TerrainPage] = []

    public init() {}

    public func request(_ address: TerrainTileAddress, build: @escaping @Sendable () -> TerrainPage) {
        lock.lock()
        let isNew = pending.insert(address).inserted
        lock.unlock()
        guard isNew else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let page = build()
            guard let self else { return }
            self.lock.lock()
            self.finished.append(page)
            self.lock.unlock()
        }
    }

    public func collect() -> [TerrainPage] {
        lock.lock()
        defer { lock.unlock() }
        let pages = finished
        finished.removeAll()
        for page in pages { pending.remove(page.address) }
        return pages
    }

    public var pendingCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return pending.count
    }
}
