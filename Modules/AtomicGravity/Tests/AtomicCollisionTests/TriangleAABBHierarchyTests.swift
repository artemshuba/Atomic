import AtomicCollision
import XCTest

final class TriangleAABBHierarchyTests: XCTestCase {
    func testRepeatedBuildsAreEqualAndRegionsNormalizeDeterministically() throws {
        let surface = try fixedSurface()
        let first = TriangleAABBQueryIndex(surface: surface)
        let second = TriangleAABBQueryIndex(surface: surface)
        XCTAssertEqual(first, second)

        let report = try first.report(
            firstRegion: [5, 0, 2, 1],
            secondRegion: [3, 1, 4, 0]
        )
        XCTAssertEqual(report.firstTriangleOrdinals, [0, 1, 2, 5])
        XCTAssertEqual(report.secondTriangleOrdinals, [0, 1, 3, 4])
        XCTAssertEqual(
            report.rawAABBCandidates,
            exhaustiveCandidates(
                surface,
                firstRegion: report.firstTriangleOrdinals,
                secondRegion: report.secondTriangleOrdinals
            )
        )
        XCTAssertEqual(
            try second.report(firstRegion: [0, 1, 2, 5], secondRegion: [0, 1, 3, 4]),
            report
        )
    }

    func testSameOverlappingAndEmptyRegionsMatchExhaustiveOracleWithoutDuplicates() throws {
        let surface = try fixedSurface()
        let index = TriangleAABBQueryIndex(surface: surface)
        let regions = [
            (Array(0..<surface.triangleCount), Array(0..<surface.triangleCount)),
            ([0, 1, 2, 3], [2, 3, 4, 5]),
            ([0, 2, 4], [1, 3, 5]),
            ([], [0, 1]),
            ([0, 1], [])
        ]
        for (first, second) in regions {
            let report = try index.report(firstRegion: first, secondRegion: second)
            let expected = exhaustiveCandidates(
                surface,
                firstRegion: first.sorted(),
                secondRegion: second.sorted()
            )
            XCTAssertEqual(report.rawAABBCandidates, expected)
            XCTAssertEqual(report.rawAABBCandidates, uniqueSorted(report.rawAABBCandidates))
        }
    }

    func testGlobalSelfTraversalMatchesQuadraticOracleWithoutDuplicateOrientations() throws {
        let surface = try fixedSurface()
        let report = try TriangleAABBQueryIndex(surface: surface).globalReport()
        let ordinals = Array(surface.triangles.indices)
        let expected = exhaustiveCandidates(
            surface,
            firstRegion: ordinals,
            secondRegion: ordinals
        )
        XCTAssertEqual(report.rawAABBCandidates, expected)
        XCTAssertEqual(report.rawAABBCandidates, uniqueSorted(report.rawAABBCandidates))
        XCTAssertEqual(report.triangleCount, surface.triangleCount)
    }

    func testZeroAreaStructurallyDistinctTrianglesRemainQueryable() throws {
        let surface = try makeSurface([
            [
                SIMD3<Float>(0, 0, 0),
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(2, 0, 0)
            ],
            [
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(1, 0, 0)
            ],
            [
                SIMD3<Float>(10, 0, 0),
                SIMD3<Float>(11, 0, 0),
                SIMD3<Float>(12, 0, 0)
            ]
        ])
        XCTAssertEqual(surface.triangleCount, 3)
        let report = try TriangleAABBQueryIndex(surface: surface).report(
            firstRegion: [0, 1, 2],
            secondRegion: [0, 1, 2]
        )
        XCTAssertEqual(
            report.rawAABBCandidates,
            exhaustiveCandidates(surface, firstRegion: [0, 1, 2], secondRegion: [0, 1, 2])
        )
        XCTAssertTrue(report.rawAABBCandidates.contains(TriangleOrdinalPair(0, 1)))
        XCTAssertFalse(report.rawAABBCandidates.contains(TriangleOrdinalPair(0, 2)))
    }

    func testSeededGeneratedFixturesMatchIndependentQuadraticOracle() throws {
        for seed in UInt64(1)...UInt64(16) {
            var generator = SeededGenerator(state: seed)
            var triangles: [[SIMD3<Float>]] = []
            for ordinal in 0..<48 {
                let center = SIMD3<Float>(
                    generator.value(in: -6...6),
                    generator.value(in: -6...6),
                    generator.value(in: -6...6)
                )
                if ordinal.isMultiple(of: 9) {
                    let step = max(0.01, generator.value(in: 0.01...0.6))
                    triangles.append([
                        center,
                        center + SIMD3<Float>(step, 0, 0),
                        center + SIMD3<Float>(step * 2, 0, 0)
                    ])
                } else {
                    triangles.append((0..<3).map { _ in
                        center + SIMD3<Float>(
                            generator.value(in: -0.9...0.9),
                            generator.value(in: -0.9...0.9),
                            generator.value(in: -0.9...0.9)
                        )
                    })
                }
            }
            let surface = try makeSurface(triangles)
            let first = (0..<surface.triangleCount).filter {
                ($0 + Int(seed)).isMultiple(of: 2) || $0.isMultiple(of: 7)
            }
            let second = (0..<surface.triangleCount).filter {
                ($0 + Int(seed)).isMultiple(of: 3) || $0.isMultiple(of: 5)
            }
            let report = try TriangleAABBQueryIndex(surface: surface).report(
                firstRegion: Array(first.reversed()),
                secondRegion: Array(second.reversed())
            )
            XCTAssertEqual(
                report.rawAABBCandidates,
                exhaustiveCandidates(surface, firstRegion: first, secondRegion: second),
                "seed \(seed)"
            )
        }
    }

    private func fixedSurface() throws -> IndexedTriangleSurface {
        try makeSurface([
            [
                SIMD3<Float>(0, 0, 0),
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(0, 1, 0)
            ],
            [
                SIMD3<Float>(0.5, 0.25, 0),
                SIMD3<Float>(1.5, 0.25, 0),
                SIMD3<Float>(0.5, 1.25, 0)
            ],
            [
                SIMD3<Float>(4, 4, 4),
                SIMD3<Float>(5, 4, 4),
                SIMD3<Float>(4, 5, 4)
            ],
            [
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(2, 0, 0),
                SIMD3<Float>(1, 1, 0)
            ],
            [
                SIMD3<Float>(0.75, 0.5, 0),
                SIMD3<Float>(0.75, 0.75, 0),
                SIMD3<Float>(0.75, 1, 0)
            ],
            [
                SIMD3<Float>(-3, -3, -3),
                SIMD3<Float>(-3, -3, -3),
                SIMD3<Float>(-3, -3, -3)
            ]
        ])
    }

    private func makeSurface(
        _ triangles: [[SIMD3<Float>]]
    ) throws -> IndexedTriangleSurface {
        var positions: [SIMD3<Float>] = []
        var indices: [Int] = []
        for triangle in triangles {
            XCTAssertEqual(triangle.count, 3)
            let start = positions.count
            positions.append(contentsOf: triangle)
            indices.append(contentsOf: [start, start + 1, start + 2])
        }
        return try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: indices,
            renderVertexSourceIDs: Array(positions.indices),
            sourceVertexCount: positions.count
        )
    }

    private struct OracleAABB {
        let minimum: SIMD3<Float>
        let maximum: SIMD3<Float>

        func overlaps(_ other: OracleAABB) -> Bool {
            minimum.x <= other.maximum.x && other.minimum.x <= maximum.x
                && minimum.y <= other.maximum.y && other.minimum.y <= maximum.y
                && minimum.z <= other.maximum.z && other.minimum.z <= maximum.z
        }
    }

    private func exhaustiveCandidates(
        _ surface: IndexedTriangleSurface,
        firstRegion: [Int],
        secondRegion: [Int]
    ) -> [TriangleOrdinalPair] {
        var result: [TriangleOrdinalPair] = []
        for firstOrdinal in firstRegion {
            for secondOrdinal in secondRegion {
                let first = oracleBounds(surface, triangleOrdinal: firstOrdinal)
                let second = oracleBounds(surface, triangleOrdinal: secondOrdinal)
                if first.overlaps(second) {
                    result.append(TriangleOrdinalPair(firstOrdinal, secondOrdinal))
                }
            }
        }
        return uniqueSorted(result)
    }

    private func oracleBounds(
        _ surface: IndexedTriangleSurface,
        triangleOrdinal: Int
    ) -> OracleAABB {
        let triangle = surface.triangles[triangleOrdinal]
        let values = [
            surface.positions[triangle.renderVertexIndices.x],
            surface.positions[triangle.renderVertexIndices.y],
            surface.positions[triangle.renderVertexIndices.z]
        ]
        let exactMinimum = SIMD3<Float>(
            values.map(\.x).min() ?? 0,
            values.map(\.y).min() ?? 0,
            values.map(\.z).min() ?? 0
        )
        let exactMaximum = SIMD3<Float>(
            values.map(\.x).max() ?? 0,
            values.map(\.y).max() ?? 0,
            values.map(\.z).max() ?? 0
        )
        return OracleAABB(
            minimum: SIMD3<Float>(
                exactMinimum.x == -Float.greatestFiniteMagnitude
                    ? exactMinimum.x : exactMinimum.x.nextDown,
                exactMinimum.y == -Float.greatestFiniteMagnitude
                    ? exactMinimum.y : exactMinimum.y.nextDown,
                exactMinimum.z == -Float.greatestFiniteMagnitude
                    ? exactMinimum.z : exactMinimum.z.nextDown
            ),
            maximum: SIMD3<Float>(
                exactMaximum.x == Float.greatestFiniteMagnitude
                    ? exactMaximum.x : exactMaximum.x.nextUp,
                exactMaximum.y == Float.greatestFiniteMagnitude
                    ? exactMaximum.y : exactMaximum.y.nextUp,
                exactMaximum.z == Float.greatestFiniteMagnitude
                    ? exactMaximum.z : exactMaximum.z.nextUp
            )
        )
    }

    private func uniqueSorted(_ pairs: [TriangleOrdinalPair]) -> [TriangleOrdinalPair] {
        var result: [TriangleOrdinalPair] = []
        var previous: TriangleOrdinalPair?
        for pair in pairs.sorted() where pair != previous {
            result.append(pair)
            previous = pair
        }
        return result
    }

    private struct SeededGenerator {
        var state: UInt64

        mutating func value(in range: ClosedRange<Float>) -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let fraction = Float(state >> 40) / Float(UInt32(1) << 24)
            return range.lowerBound + (range.upperBound - range.lowerBound) * fraction
        }
    }
}
