import Foundation

/// Where the terrain is seen from, for level-of-detail selection.
public struct TerrainViewpoint: Sendable, Equatable {
    /// World position.
    public var position: SIMD3<Double>
    /// Vertical field of view, radians.
    public var verticalFieldOfView: Double
    /// Viewport height, pixels.
    public var viewportHeight: Double

    public init(position: SIMD3<Double>, verticalFieldOfView: Double, viewportHeight: Double) {
        self.position = position
        self.verticalFieldOfView = verticalFieldOfView
        self.viewportHeight = viewportHeight
    }

    /// Pixels per metre at one metre's distance.
    var pixelsPerRadian: Double { viewportHeight / (2 * tan(max(verticalFieldOfView, 1e-3) / 2)) }
}

/// The result of one selection: the tiles to show and the pages it wished it had.
public struct TerrainSelection: Sendable, Equatable {
    /// Tiles that partition the extent, each with a resident page.
    public var tiles: Set<TerrainTileAddress>
    /// Pages the selection would split into if they were resident, nearest first.
    public var missingPages: [TerrainTileAddress]
}

/// Screen-space-error quadtree selection.
///
/// A tile splits when its geometric error, projected at its nearest point to the viewpoint, exceeds
/// `pixelError` pixels — or `pixelError × mergeFactor` while it is already split, so a tile near the
/// threshold does not flicker between levels. A tile splits only into resident pages; the missing
/// ones are reported instead. Selection is a pure function of its inputs.
public struct TerrainSelector: Sendable {
    public var extent: TerrainExtent
    /// Deepest level selection may reach.
    public var maxLevel: Int
    public var pixelError: Double
    /// Fraction of `pixelError` below which a split tile merges back (0…1).
    public var mergeFactor: Double

    public init(extent: TerrainExtent, maxLevel: Int, pixelError: Double = 1.5, mergeFactor: Double = 0.7) {
        self.extent = extent
        self.maxLevel = max(0, maxLevel)
        self.pixelError = pixelError
        self.mergeFactor = min(max(mergeFactor, 0), 1)
    }

    /// The level at which a tile's grid spacing reaches `sampleSpacing`: deeper levels add no detail.
    public static func finestLevel(extentSize: Double, resolution: Int, sampleSpacing: Double) -> Int {
        let tilesPerSide = extentSize / (Double(resolution - 1) * sampleSpacing)
        return max(0, Int(ceil(log2(max(tilesPerSide, 1)) - 1e-9)))
    }

    /// - Parameters:
    ///   - previous: The last selection's tiles (for hysteresis).
    ///   - maxTiles: The most tiles the selection may hold. Splits go to the tiles whose projected
    ///     error exceeds their threshold the most, so a small budget coarsens the far ground first.
    ///   - page: The resident page for an address, or `nil`.
    public func select(viewpoint: TerrainViewpoint, previous: Set<TerrainTileAddress>, maxTiles: Int = .max,
                       page: (TerrainTileAddress) -> TerrainPage?) -> TerrainSelection {
        var selection = TerrainSelection(tiles: [], missingPages: [])
        guard let root = page(.root) else {
            selection.missingPages = [.root]
            return selection
        }
        var wasSplit = Set<TerrainTileAddress>()
        for tile in previous {
            var ancestor = tile.parent
            while let node = ancestor, wasSplit.insert(node).inserted { ancestor = node.parent }
        }
        /// How far past its split threshold a tile's projected error is (> 1 wants a split).
        func urgency(_ node: TerrainTileAddress, _ nodePage: TerrainPage) -> Double {
            guard node.level < maxLevel else { return 0 }
            let distance = self.distance(from: viewpoint.position, to: node, low: nodePage.minHeight, high: nodePage.maxHeight)
            let projected = Double(nodePage.geometricError) * viewpoint.pixelsPerRadian / max(distance, 1e-3)
            let threshold = wasSplit.contains(node) ? pixelError * mergeFactor : pixelError
            return projected / max(threshold, 1e-9)
        }
        var missing: [(TerrainTileAddress, Double)] = []
        var candidates: [(TerrainTileAddress, TerrainPage, Double)] = []
        selection.tiles.insert(.root)
        let rootUrgency = urgency(.root, root)
        if rootUrgency > 1 { candidates.append((.root, root, rootUrgency)) }
        while !candidates.isEmpty {
            // Most urgent first; ties by address so the result is deterministic.
            let best = candidates.indices.max { a, b in
                let (x, y) = (candidates[a], candidates[b])
                return x.2 != y.2 ? x.2 < y.2 : (x.0.level, x.0.z, x.0.x) > (y.0.level, y.0.z, y.0.x)
            }!
            let (node, nodePage, _) = candidates.remove(at: best)
            let children = node.children
            let pages = children.map(page)
            guard pages.allSatisfy({ $0 != nil }) else {
                for (child, childPage) in zip(children, pages) where childPage == nil {
                    missing.append((child, distance(from: viewpoint.position, to: child,
                                                    low: nodePage.minHeight, high: nodePage.maxHeight)))
                }
                continue
            }
            guard selection.tiles.count + 3 <= maxTiles else { break }
            selection.tiles.remove(node)
            for (child, childPage) in zip(children, pages) {
                selection.tiles.insert(child)
                let childUrgency = urgency(child, childPage!)
                if childUrgency > 1 { candidates.append((child, childPage!, childUrgency)) }
            }
        }
        selection.missingPages = missing.sorted { $0.1 < $1.1 }.map(\.0)
        return selection
    }

    /// Distance from a point to a tile's box (its region and height range).
    func distance(from point: SIMD3<Double>, to node: TerrainTileAddress, low: Float, high: Float) -> Double {
        let region = node.region(in: extent)
        let dx = max(region.origin.x - point.x, 0, point.x - (region.origin.x + region.size))
        let dz = max(region.origin.y - point.z, 0, point.z - (region.origin.y + region.size))
        let dy = max(Double(low) - point.y, 0, point.y - Double(high))
        return (dx * dx + dy * dy + dz * dz).squareRoot()
    }
}
