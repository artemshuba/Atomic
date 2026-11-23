import AtomicTerrainCore
import Foundation
import Testing

/// A source whose height is a plane: bilinear grids reproduce it exactly.
private struct PlaneSource: TerrainHeightSource {
    func height(atX x: Double, z: Double) -> Float { Float(0.25 * x - 0.5 * z + 3) }
}

struct TerrainSourceTests {
    @Test func heightmapsReadBilinearlyAndClampAtTheEdges() {
        let source = HeightmapTerrainSource(width: 3, depth: 2, spacing: 2, origin: SIMD2(10, 20),
                                            heights: [0, 2, 4,
                                                      10, 12, 14])
        #expect(source.height(atX: 10, z: 20) == 0)
        #expect(source.height(atX: 11, z: 20) == 1)
        #expect(source.height(atX: 13, z: 21) == 8)
        #expect(source.height(atX: 0, z: 0) == 0, "clamps below the grid")
        #expect(source.height(atX: 99, z: 99) == 14, "clamps above the grid")
        #expect(source.extent == TerrainExtent(origin: SIMD2(10, 20), size: 4))
    }

    @Test func proceduralSourcesAreDeterministicAndSeeded() {
        let a = ProceduralTerrainSource(seed: 7), b = ProceduralTerrainSource(seed: 7), c = ProceduralTerrainSource(seed: 8)
        #expect(a.height(atX: 123.4, z: -56.7) == b.height(atX: 123.4, z: -56.7))
        #expect(a.height(atX: 123.4, z: -56.7) != c.height(atX: 123.4, z: -56.7))
    }
}

struct TerrainPageTests {
    let extent = TerrainExtent(origin: SIMD2(-64, -64), size: 128)

    @Test func addressesNestAndCoverTheirRegion() {
        let tile = TerrainTileAddress(level: 2, x: 3, z: 1)
        #expect(tile.parent == TerrainTileAddress(level: 1, x: 1, z: 0))
        #expect(tile.children.count == 4 && tile.children.allSatisfy { tile.contains($0) && $0.parent == tile })
        #expect(TerrainTileAddress.root.contains(tile) && !tile.contains(.root))
        let region = tile.region(in: extent)
        #expect(region.size == 32 && region.origin == SIMD2(32, -32))
    }

    @Test func pagesSampleTheSourceWithAnApronAndMeasureTheirError() {
        let page = TerrainPage.build(TerrainTileAddress(level: 1, x: 1, z: 0), extent: extent, resolution: 5,
                                     source: PlaneSource())
        #expect(page.spacing == 16)
        // Sample (0, 0) of tile (1, 0) at level 1 is world (0, -64); the apron reaches one sample beyond.
        #expect(page.height(i: 0, j: 0) == PlaneSource().height(atX: 0, z: -64))
        #expect(page.height(i: -1, j: -1) == PlaneSource().height(atX: -16, z: -80))
        #expect(page.height(i: 4, j: 4) == PlaneSource().height(atX: 64, z: 0))
        #expect(page.geometricError < 1e-4, "a plane is reproduced exactly")
        #expect(page.minHeight == PlaneSource().height(atX: 0, z: 0))
        #expect(page.maxHeight == PlaneSource().height(atX: 64, z: -64))

        let bumpy = TerrainPage.build(.root, extent: extent, resolution: 5, source: ProceduralTerrainSource(seed: 1))
        #expect(bumpy.geometricError > 0.1)
    }

    @Test func theCacheEvictsLeastRecentlyUsedButNeverPinned() {
        let source = PlaneSource()
        let pages = (0..<4).map { TerrainPage.build(TerrainTileAddress(level: 1, x: $0 % 2, z: $0 / 2),
                                                    extent: extent, resolution: 5, source: source) }
        let cache = TerrainPageCache(byteBudget: pages[0].byteSize * 2)
        cache.insert(pages[0])
        cache.insert(pages[1])
        _ = cache.page(pages[0].address)     // 1 is now the least recently used
        cache.insert(pages[2])
        #expect(cache.peek(pages[1].address) == nil && cache.peek(pages[0].address) != nil)
        cache.setPinned([pages[0].address, pages[2].address])
        cache.insert(pages[3])
        #expect(cache.peek(pages[0].address) != nil && cache.peek(pages[2].address) != nil,
                "pinned pages stay even over budget")
    }

    @Test func theInlineExecutorBuildsABudgetPerCollectionAndIgnoresRepeats() {
        let executor = InlineTerrainPageExecutor(pagesPerCollection: 2)
        let extent = self.extent
        for x in 0..<2 {
            for z in 0..<2 {
                let address = TerrainTileAddress(level: 1, x: x, z: z)
                executor.request(address) { TerrainPage.build(address, extent: extent, resolution: 3, source: PlaneSource()) }
                executor.request(address) { TerrainPage.build(address, extent: extent, resolution: 3, source: PlaneSource()) }
            }
        }
        #expect(executor.pendingCount == 4)
        #expect(executor.collect().count == 2)
        #expect(executor.collect().count == 2)
        #expect(executor.pendingCount == 0)
    }
}

struct TerrainSelectorTests {
    let extent = TerrainExtent(origin: .zero, size: 1024)
    let source = ProceduralTerrainSource(seed: 3, amplitude: 60, wavelength: 200)

    /// Every page resident, built on demand.
    final class Pages {
        var pages: [TerrainTileAddress: TerrainPage] = [:]
        let extent: TerrainExtent, source: ProceduralTerrainSource
        init(extent: TerrainExtent, source: ProceduralTerrainSource) { self.extent = extent; self.source = source }
        func page(_ address: TerrainTileAddress) -> TerrainPage? {
            if let page = pages[address] { return page }
            let page = TerrainPage.build(address, extent: extent, resolution: 17, source: source)
            pages[address] = page
            return page
        }
    }

    private func viewpoint(_ x: Double, _ y: Double, _ z: Double) -> TerrainViewpoint {
        TerrainViewpoint(position: SIMD3(x, y, z), verticalFieldOfView: 1, viewportHeight: 1000)
    }

    /// No two tiles overlap and their areas add up to the extent.
    private func partitionsTheExtent(_ tiles: Set<TerrainTileAddress>) -> Bool {
        let area = tiles.reduce(0.0) { $0 + pow($1.region(in: extent).size, 2) }
        let overlaps = tiles.contains { a in tiles.contains { b in a != b && a.contains(b) } }
        return abs(area - extent.size * extent.size) < 1e-6 && !overlaps
    }

    /// Distance over the ground from a point to the nearest point of a tile.
    private func groundDistance(to tile: TerrainTileAddress, fromX x: Double, z: Double) -> Double {
        let region = tile.region(in: extent)
        let dx = max(region.origin.x - x, 0, x - (region.origin.x + region.size))
        let dz = max(region.origin.y - z, 0, z - (region.origin.y + region.size))
        return (dx * dx + dz * dz).squareRoot()
    }

    @Test func farViewsKeepTheRootAndNearViewsRefineAroundTheViewpoint() {
        let pages = Pages(extent: extent, source: source)
        let selector = TerrainSelector(extent: extent, maxLevel: 5)
        let far = selector.select(viewpoint: viewpoint(512, 200_000, 512), previous: [], page: pages.page)
        #expect(far.tiles == [.root] && far.missingPages.isEmpty)
        let near = selector.select(viewpoint: viewpoint(100, 80, 100), previous: [], page: pages.page)
        #expect(partitionsTheExtent(near.tiles))
        #expect(near.tiles.map(\.level).max() == 5)
        let finestDistances = near.tiles.filter { $0.level == 5 }.map { groundDistance(to: $0, fromX: 100, z: 100) }
        #expect(finestDistances.contains(0), "the ground under the viewpoint is the finest")
        #expect(finestDistances.allSatisfy { $0 < 300 }, "the finest tiles are near the viewpoint")
        let again = selector.select(viewpoint: viewpoint(100, 80, 100), previous: [], page: pages.page)
        #expect(again == near, "selection is deterministic")
    }

    @Test func missingPagesKeepTheParentAndAreReportedNearestFirst() {
        let pages = Pages(extent: extent, source: source)
        _ = pages.page(.root)
        let selector = TerrainSelector(extent: extent, maxLevel: 5)
        let selection = selector.select(viewpoint: viewpoint(100, 80, 100), previous: []) { pages.pages[$0] }
        #expect(selection.tiles == [.root])
        #expect(selection.missingPages.first == TerrainTileAddress(level: 1, x: 0, z: 0))
        #expect(Set(selection.missingPages) == Set(TerrainTileAddress.root.children))
    }

    @Test func hysteresisKeepsATileNearTheThresholdWhereItWas() {
        let pages = Pages(extent: extent, source: source)
        let root = pages.page(.root)!
        let selector = TerrainSelector(extent: extent, maxLevel: 1, pixelError: 2, mergeFactor: 0.5)
        // Place the viewpoint straight above the extent so the root's projected error is 1.5 px:
        // below the split threshold (2), above the merge threshold (1).
        let pixelsPerRadian = 1000 / (2 * tan(0.5))
        let distance = Double(root.geometricError) * pixelsPerRadian / 1.5
        let eye = viewpoint(512, Double(root.maxHeight) + distance, 512)
        let fromRoot = selector.select(viewpoint: eye, previous: [.root], page: pages.page)
        #expect(fromRoot.tiles == [.root])
        let fromSplit = selector.select(viewpoint: eye, previous: Set(TerrainTileAddress.root.children), page: pages.page)
        #expect(fromSplit.tiles == Set(TerrainTileAddress.root.children))
    }

    @Test func aTileBudgetCoarsensTheFarGroundFirst() {
        let pages = Pages(extent: extent, source: source)
        let selector = TerrainSelector(extent: extent, maxLevel: 5)
        let unlimited = selector.select(viewpoint: viewpoint(100, 80, 100), previous: [], page: pages.page)
        let limited = selector.select(viewpoint: viewpoint(100, 80, 100), previous: [], maxTiles: 40, page: pages.page)
        #expect(unlimited.tiles.count > 40 && limited.tiles.count <= 40)
        #expect(partitionsTheExtent(limited.tiles))
        let nearest = limited.tiles.first { $0.contains(TerrainTileAddress(level: 5, x: 3, z: 3)) || TerrainTileAddress(level: 5, x: 3, z: 3).contains($0) }!
        #expect(nearest.level >= 4, "the ground under the viewpoint still gets the finest tiles")
    }

    @Test func theFinestLevelStopsAtTheSourceSpacing() {
        #expect(TerrainSelector.finestLevel(extentSize: 2048, resolution: 65, sampleSpacing: 1) == 5)
        #expect(TerrainSelector.finestLevel(extentSize: 64, resolution: 65, sampleSpacing: 1) == 0)
    }
}

struct TerrainShadingTests {
    private func solid(_ r: UInt8, _ g: UInt8, _ b: UInt8, size: Int = 4) -> TerrainLayerImage {
        TerrainLayerImage(width: size, height: size, pixels: Array(repeating: [r, g, b, 255], count: size * size).flatMap { $0 })
    }

    private struct Flat: TerrainHeightSource { func height(atX x: Double, z: Double) -> Float { 0 } }

    @Test func layersCoverTheBaseByTheirWeightInLinearLight() {
        let weights = GriddedTerrainWeights(width: 2, depth: 2, spacing: 100, layers: [[255, 255, 255, 255], [128, 128, 128, 128]])
        let surface = TerrainSurface(layers: [TerrainLayer(name: "red", image: solid(255, 0, 0), tileSize: 1),
                                              TerrainLayer(name: "blue", image: solid(0, 0, 255), tileSize: 1)],
                                     weights: weights)
        let page = TerrainShadingPage.build(.root, extent: TerrainExtent(origin: .zero, size: 100), resolution: 4,
                                            heights: Flat(), surface: surface)
        let albedo = page.albedo!
        // Half and half in linear light is about 188 in sRGB for each primary.
        #expect(abs(Int(albedo[0]) - 188) <= 2 && albedo[1] == 0 && abs(Int(albedo[2]) - 188) <= 2)
        // A flat tile's normal points up: (0.5, 0.5, 1) encoded.
        #expect(abs(Int(page.normal[0]) - 128) <= 1 && abs(Int(page.normal[1]) - 128) <= 1 && page.normal[2] == 255)
    }

    @Test func farPagesReadTheAveragedMip() {
        // A 2 × 2 black-and-white checker repeating every metre, seen through 1 km tiles.
        let checker = TerrainLayerImage(width: 2, height: 2, pixels: [0, 0, 0, 255, 255, 255, 255, 255,
                                                                      255, 255, 255, 255, 0, 0, 0, 255])
        let surface = TerrainSurface(layers: [TerrainLayer(name: "checker", image: checker, tileSize: 1)],
                                     weights: GriddedTerrainWeights(width: 2, depth: 2, spacing: 1000,
                                                                    layers: [[255, 255, 255, 255]]))
        let page = TerrainShadingPage.build(.root, extent: TerrainExtent(origin: .zero, size: 1000), resolution: 8,
                                            heights: Flat(), surface: surface)
        let values = stride(from: 0, to: page.albedo!.count, by: 4).map { page.albedo![$0] }
        #expect(values.allSatisfy { abs(Int($0) - 188) <= 2 }, "the mean of black and white in linear light")
    }

    @Test func pagesTravelWithTheirTilesPage() {
        let page = TerrainPage.build(.root, extent: TerrainExtent(origin: .zero, size: 64), resolution: 5,
                                     source: Flat(), shading: (resolution: 8, surface: nil))
        #expect(page.shading?.resolution == 8 && page.shading?.albedo == nil && page.shading?.normal.count == 8 * 8 * 4)
        #expect(page.byteSize > TerrainPage.build(.root, extent: TerrainExtent(origin: .zero, size: 64), resolution: 5,
                                                  source: Flat()).byteSize)
    }
}
