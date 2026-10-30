import AtomicCollision
import XCTest

final class TriangleSpatialIndexTests: XCTestCase {
    func testBoxQueriesMatchExhaustiveAABBOracleInAscendingOrder() throws {
        let surface = try gridSurface(cells: 6, spacing: 1)
        let index = TriangleSpatialIndex(surface: surface)
        let boxes: [(SIMD3<Float>, SIMD3<Float>)] = [
            (SIMD3(-0.1, -0.1, -0.1), SIMD3(0.1, 0.1, 0.1)),
            (SIMD3(1.5, -1, 1.5), SIMD3(3.2, 1, 2.4)),
            (SIMD3(-10, -1, -10), SIMD3(10, 1, 10)),
            (SIMD3(2.5, 0.5, 2.5), SIMD3(3.5, 2, 3.5)),
            (SIMD3(7, -1, 7), SIMD3(8, 1, 8))
        ]
        for (minimum, maximum) in boxes {
            let expected = surface.triangles.filter { triangle in
                overlaps(triangle.aabb, minimum, maximum)
            }.map(\.ordinal)
            XCTAssertEqual(index.triangleOrdinals(overlappingMinimum: minimum, maximum: maximum), expected)
        }
        // The full box returns every triangle; the lifted box returns none (the grid is flat at y = 0).
        XCTAssertEqual(
            index.triangleOrdinals(overlappingMinimum: SIMD3(-10, -1, -10), maximum: SIMD3(10, 1, 10)).count,
            surface.triangleCount
        )
        XCTAssertEqual(index.triangleOrdinals(overlappingMinimum: SIMD3(2.5, 0.5, 2.5), maximum: SIMD3(3.5, 2, 3.5)), [])
    }

    func testSweepVisitsExactlyTheTrianglesTheGrownSegmentEnters() throws {
        let surface = try gridSurface(cells: 6, spacing: 1)
        let index = TriangleSpatialIndex(surface: surface)
        let sweeps: [(origin: SIMD3<Float>, translation: SIMD3<Float>, half: SIMD3<Float>)] = [
            (SIMD3(0.25, 5, 0.75), SIMD3(0, -10, 0), .zero),
            (SIMD3(-1, 0.2, 0.5), SIMD3(8, 0, 0), SIMD3(0.1, 0.3, 0.1)),
            (SIMD3(-1, 1, -1), SIMD3(8, -1, 8), SIMD3(0.25, 0.25, 0.25)),
            (SIMD3(3, 0, 3), .zero, SIMD3(0.5, 0.5, 0.5))
        ]
        for sweep in sweeps {
            var visited: [Int] = []
            index.sweepTriangles(from: sweep.origin, translation: sweep.translation, halfExtents: sweep.half) { ordinal, limit in
                visited.append(ordinal)
                return limit
            }
            let expected = surface.triangles.filter { triangle in
                entryFraction(triangle.aabb, sweep.origin, sweep.translation, sweep.half, limit: 1) != nil
            }.map(\.ordinal)
            XCTAssertEqual(visited.sorted(), expected, "every entered triangle is visited exactly once")
            XCTAssertEqual(Set(visited).count, visited.count)

            var repeated: [Int] = []
            index.sweepTriangles(from: sweep.origin, translation: sweep.translation, halfExtents: sweep.half) { ordinal, limit in
                repeated.append(ordinal)
                return limit
            }
            XCTAssertEqual(repeated, visited, "visiting order is deterministic")
        }
    }

    func testSweepPrunesTrianglesBeyondTheReturnedLimit() throws {
        let surface = try gridSurface(cells: 8, spacing: 1)
        let index = TriangleSpatialIndex(surface: surface)
        let origin = SIMD3<Float>(-1, 0, 0.5)
        let translation = SIMD3<Float>(10, 0, 0)

        var unpruned: [Int] = []
        index.sweepTriangles(from: origin, translation: translation) { ordinal, limit in
            unpruned.append(ordinal)
            return limit
        }
        // The segment runs along row z = 0.5 through cells x = 0...7: 16 triangles.
        XCTAssertEqual(unpruned.count, 16)

        // A caller that stops at 0.35 never sees a triangle the segment enters later.
        var pruned: [Int] = []
        index.sweepTriangles(from: origin, translation: translation) { ordinal, _ in
            pruned.append(ordinal)
            return 0.35
        }
        XCTAssertLessThan(pruned.count, unpruned.count)
        for ordinal in pruned.dropFirst() {
            let entry = try XCTUnwrap(entryFraction(surface.triangles[ordinal].aabb, origin, translation, .zero, limit: 1))
            XCTAssertLessThanOrEqual(entry, 0.35)
        }
        let expectedWithinLimit = Set(unpruned.filter {
            (entryFraction(surface.triangles[$0].aabb, origin, translation, .zero, limit: 1) ?? 2) <= 0.35
        })
        XCTAssertTrue(expectedWithinLimit.isSubset(of: Set(pruned)), "every triangle within the limit is still visited")
    }

    func testInvalidInputsVisitNothingAndEmptySurfaceHasNoBounds() throws {
        let surface = try gridSurface(cells: 2, spacing: 1)
        let index = TriangleSpatialIndex(surface: surface)
        var count = 0
        index.sweepTriangles(from: SIMD3(.nan, 0, 0), translation: SIMD3(1, 0, 0)) { _, limit in count += 1; return limit }
        index.sweepTriangles(from: .zero, translation: SIMD3(.infinity, 0, 0)) { _, limit in count += 1; return limit }
        index.sweepTriangles(from: .zero, translation: SIMD3(1, 0, 0), halfExtents: SIMD3(-1, 0, 0)) { _, limit in
            count += 1
            return limit
        }
        index.sweepTriangles(from: .zero, translation: SIMD3(1, 0, 0), limit: -1) { _, limit in count += 1; return limit }
        XCTAssertEqual(count, 0)
        XCTAssertEqual(index.triangleOrdinals(overlappingMinimum: SIMD3(1, 1, 1), maximum: SIMD3(0, 0, 0)), [])

        let bounds = try XCTUnwrap(index.bounds)
        XCTAssertLessThanOrEqual(bounds.minimum.x, 0)
        XCTAssertGreaterThanOrEqual(bounds.maximum.x, 2)

        let empty = TriangleSpatialIndex(surface: try IndexedTriangleSurface(
            positions: [], triangleVertexIndices: [], renderVertexSourceIDs: [], sourceVertexCount: 0
        ))
        XCTAssertNil(empty.bounds)
        XCTAssertEqual(empty.triangleOrdinals(overlappingMinimum: SIMD3(-1, -1, -1), maximum: SIMD3(1, 1, 1)), [])
        empty.sweepTriangles(from: .zero, translation: SIMD3(1, 0, 0)) { _, limit in count += 1; return limit }
        XCTAssertEqual(count, 0)
    }

    // MARK: - Fixtures and oracles

    /// A flat `cells × cells` grid at y = 0, two triangles per cell.
    private func gridSurface(cells: Int, spacing: Float) throws -> IndexedTriangleSurface {
        var positions: [SIMD3<Float>] = []
        for z in 0...cells {
            for x in 0...cells {
                positions.append(SIMD3(Float(x) * spacing, 0, Float(z) * spacing))
            }
        }
        var indices: [Int] = []
        for z in 0..<cells {
            for x in 0..<cells {
                let corner = z * (cells + 1) + x
                indices += [corner, corner + cells + 1, corner + cells + 2, corner, corner + cells + 2, corner + 1]
            }
        }
        return try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: indices,
            renderVertexSourceIDs: Array(positions.indices),
            sourceVertexCount: positions.count
        )
    }

    private func overlaps(_ bounds: TriangleAABB, _ minimum: SIMD3<Float>, _ maximum: SIMD3<Float>) -> Bool {
        bounds.minimum.x <= maximum.x && minimum.x <= bounds.maximum.x
            && bounds.minimum.y <= maximum.y && minimum.y <= bounds.maximum.y
            && bounds.minimum.z <= maximum.z && minimum.z <= bounds.maximum.z
    }

    /// Independent slab oracle for a box of `half` swept from `origin` by `translation`.
    private func entryFraction(
        _ bounds: TriangleAABB,
        _ origin: SIMD3<Float>,
        _ translation: SIMD3<Float>,
        _ half: SIMD3<Float>,
        limit: Float
    ) -> Float? {
        var enter: Float = 0
        var exit = limit
        for axis in 0..<3 {
            let lower = bounds.minimum[axis] - half[axis]
            let upper = bounds.maximum[axis] + half[axis]
            if translation[axis] == 0 {
                if origin[axis] < lower || origin[axis] > upper { return nil }
                continue
            }
            let first = (lower - origin[axis]) / translation[axis]
            let second = (upper - origin[axis]) / translation[axis]
            enter = max(enter, min(first, second))
            exit = min(exit, max(first, second))
            if enter > exit { return nil }
        }
        return enter
    }
}
