@testable import AtomicCollision
import XCTest

final class TriangleRegionAABBQueryTests: XCTestCase {
    func testUVSeamRenderDuplicatesUseSourceIDsForPairPartition() throws {
        let surface = try seamSurface(order: [0, 1, 2, 3])
        let first = surface.triangles[0]
        let edgeNeighbour = surface.triangles[1]
        XCTAssertFalse(first.renderVertexIndices.x == edgeNeighbour.renderVertexIndices.x)
        XCTAssertEqual(first.sourceVertexIDs, SIMD3<Int>(0, 1, 2))
        XCTAssertEqual(edgeNeighbour.sourceVertexIDs, SIMD3<Int>(1, 0, 3))

        let report = try TriangleAABBQueryIndex(surface: surface).report(
            firstRegion: [0],
            secondRegion: [3, 2, 1, 0]
        )
        XCTAssertEqual(report.secondTriangleOrdinals, [0, 1, 2, 3])
        XCTAssertEqual(report.pairPartition, TriangleRegionPairPartition(
            totalUniquePairCount: 4,
            sameTrianglePairCount: 1,
            sharedSourceEdgePairCount: 1,
            sharedSourceVertexPairCount: 1,
            eligibleRegionalPairCount: 1
        ))
        XCTAssertEqual(report.rawAABBCandidates, [
            TriangleOrdinalPair(0, 0),
            TriangleOrdinalPair(0, 1),
            TriangleOrdinalPair(0, 2),
            TriangleOrdinalPair(0, 3)
        ])
        XCTAssertEqual(report.eligibleAABBCandidates, [TriangleOrdinalPair(0, 3)])
    }

    func testOverlappingAndIdenticalRegionsHaveExactConservingPartitions() throws {
        let surface = try seamSurface(order: [0, 1, 2, 3])
        let index = TriangleAABBQueryIndex(surface: surface)

        let overlapping = try index.report(
            firstRegion: [3, 1, 0],
            secondRegion: [3, 2, 1]
        )
        XCTAssertEqual(overlapping.pairPartition, TriangleRegionPairPartition(
            totalUniquePairCount: 8,
            sameTrianglePairCount: 2,
            sharedSourceEdgePairCount: 1,
            sharedSourceVertexPairCount: 1,
            eligibleRegionalPairCount: 4
        ))
        assertConservation(overlapping.pairPartition)
        XCTAssertEqual(overlapping.rawAABBCandidates.count, 8)
        XCTAssertEqual(overlapping.eligibleAABBCandidates.count, 4)
        XCTAssertEqual(
            overlapping.eligibleAABBCandidates,
            overlapping.rawAABBCandidates.filter { pair in
                pair.low != pair.high
                    && sharedSourceIDCount(
                        surface.triangles[pair.low],
                        surface.triangles[pair.high]
                    ) == 0
            }
        )

        let identical = try index.report(
            firstRegion: [0, 1, 2, 3],
            secondRegion: [0, 1, 2, 3]
        )
        XCTAssertEqual(identical.pairPartition, TriangleRegionPairPartition(
            totalUniquePairCount: 10,
            sameTrianglePairCount: 4,
            sharedSourceEdgePairCount: 1,
            sharedSourceVertexPairCount: 1,
            eligibleRegionalPairCount: 4
        ))
        assertConservation(identical.pairPartition)
        XCTAssertEqual(identical.rawAABBCandidates.count, 10)
        XCTAssertEqual(identical.eligibleAABBCandidates.count, 4)

        let global = try index.globalReport()
        XCTAssertEqual(global.triangleCount, 4)
        XCTAssertEqual(global.pairPartition, identical.pairPartition)
        XCTAssertEqual(global.rawAABBCandidates, identical.rawAABBCandidates)
        XCTAssertEqual(global.eligibleAABBCandidates, identical.eligibleAABBCandidates)
    }

    func testDistinctTrianglesSharingAllSourceIDsUseSharedEdgeBucket() throws {
        let positions = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 1, 0),
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 1, 0)
        ]
        let surface = try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: [0, 1, 2, 3, 4, 5],
            renderVertexSourceIDs: [0, 1, 2, 2, 1, 0],
            sourceVertexCount: 3
        )
        let report = try TriangleAABBQueryIndex(surface: surface).report(
            firstRegion: [0],
            secondRegion: [1]
        )
        XCTAssertEqual(report.pairPartition, TriangleRegionPairPartition(
            totalUniquePairCount: 1,
            sameTrianglePairCount: 0,
            sharedSourceEdgePairCount: 1,
            sharedSourceVertexPairCount: 0,
            eligibleRegionalPairCount: 0
        ))
        XCTAssertEqual(report.rawAABBCandidates, [TriangleOrdinalPair(0, 1)])
        XCTAssertTrue(report.eligibleAABBCandidates.isEmpty)
    }

    func testRawAABBCandidatesAndEligibleSubsetRemainSeparate() throws {
        let surface = try seamSurface(order: [0, 1, 2, 3], separateEligible: true)
        let report = try CollisionQueries.triangleRegionAABBReport(
            surface,
            firstRegion: [0],
            secondRegion: [1, 2, 3]
        )
        XCTAssertEqual(report.pairPartition.eligibleRegionalPairCount, 1)
        XCTAssertEqual(report.rawAABBCandidates, [
            TriangleOrdinalPair(0, 1),
            TriangleOrdinalPair(0, 2)
        ])
        XCTAssertTrue(report.eligibleAABBCandidates.isEmpty)
    }

    func testInvalidAndDuplicateRegionOrdinalsProduceTypedErrors() throws {
        let index = TriangleAABBQueryIndex(surface: try seamSurface(order: [0, 1, 2, 3]))
        assertQueryError(
            .duplicateTriangleOrdinal(region: .first, ordinal: 1),
            index: index,
            first: [1, 0, 1],
            second: []
        )
        assertQueryError(
            .triangleOrdinalOutOfRange(region: .second, ordinal: -1, triangleCount: 4),
            index: index,
            first: [],
            second: [-1]
        )
        assertQueryError(
            .triangleOrdinalOutOfRange(region: .first, ordinal: 4, triangleCount: 4),
            index: index,
            first: [4],
            second: []
        )
    }

    func testEmptySurfaceAndEmptyRegionsProduceEmptyReport() throws {
        let surface = try IndexedTriangleSurface(
            positions: [],
            triangleVertexIndices: [],
            renderVertexSourceIDs: [],
            sourceVertexCount: 0
        )
        let report = try TriangleAABBQueryIndex(surface: surface).report(
            firstRegion: [],
            secondRegion: []
        )
        XCTAssertEqual(report.pairPartition, TriangleRegionPairPartition(
            totalUniquePairCount: 0,
            sameTrianglePairCount: 0,
            sharedSourceEdgePairCount: 0,
            sharedSourceVertexPairCount: 0,
            eligibleRegionalPairCount: 0
        ))
        XCTAssertTrue(report.rawAABBCandidates.isEmpty)
        XCTAssertTrue(report.eligibleAABBCandidates.isEmpty)
    }

    func testTrianglePermutationPreservesCanonicalEligibleSourcePairs() throws {
        let original = try seamSurface(order: [0, 1, 2, 3])
        let permuted = try seamSurface(order: [3, 1, 0, 2])
        let originalReport = try allTriangleReport(original)
        let permutedReport = try allTriangleReport(permuted)
        XCTAssertEqual(originalReport.pairPartition, permutedReport.pairPartition)
        XCTAssertEqual(
            canonicalSourcePairSignatures(
                original,
                pairs: originalReport.eligibleAABBCandidates
            ),
            canonicalSourcePairSignatures(
                permuted,
                pairs: permutedReport.eligibleAABBCandidates
            )
        )
    }

    func testPublicIndexValuesCanCrossDetachedTaskBoundary() async throws {
        let surface = try seamSurface(order: [0, 1, 2, 3])
        let index = TriangleAABBQueryIndex(surface: surface)
        let report = try await Task.detached {
            try index.report(firstRegion: [0], secondRegion: [0, 1, 2, 3])
        }.value
        XCTAssertEqual(report.pairPartition.totalUniquePairCount, 4)
    }

    private struct FixtureTriangle {
        let positions: [SIMD3<Float>]
        let sourceIDs: [Int]
    }

    private func seamSurface(
        order: [Int],
        separateEligible: Bool = false
    ) throws -> IndexedTriangleSurface {
        let commonPositions = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 1, 0)
        ]
        let fixtures = [
            FixtureTriangle(positions: commonPositions, sourceIDs: [0, 1, 2]),
            FixtureTriangle(positions: commonPositions, sourceIDs: [1, 0, 3]),
            FixtureTriangle(positions: commonPositions, sourceIDs: [2, 4, 5]),
            FixtureTriangle(
                positions: separateEligible ? [
                    SIMD3<Float>(10, 10, 10),
                    SIMD3<Float>(11, 10, 10),
                    SIMD3<Float>(10, 11, 10)
                ] : commonPositions,
                sourceIDs: [6, 7, 8]
            )
        ]
        var positions: [SIMD3<Float>] = []
        var indices: [Int] = []
        var mapping: [Int] = []
        for fixtureIndex in order {
            let fixture = fixtures[fixtureIndex]
            let start = positions.count
            positions.append(contentsOf: fixture.positions)
            mapping.append(contentsOf: fixture.sourceIDs)
            indices.append(contentsOf: [start, start + 1, start + 2])
        }
        return try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: indices,
            renderVertexSourceIDs: mapping,
            sourceVertexCount: 9
        )
    }

    private func allTriangleReport(
        _ surface: IndexedTriangleSurface
    ) throws -> TriangleRegionAABBReport {
        let ordinals = Array(surface.triangles.indices)
        return try TriangleAABBQueryIndex(surface: surface).report(
            firstRegion: ordinals,
            secondRegion: ordinals
        )
    }

    private func canonicalSourcePairSignatures(
        _ surface: IndexedTriangleSurface,
        pairs: [TriangleOrdinalPair]
    ) -> [String] {
        pairs.map { pair in
            let first = sourceSignature(surface.triangles[pair.low])
            let second = sourceSignature(surface.triangles[pair.high])
            return first < second ? "\(first)|\(second)" : "\(second)|\(first)"
        }.sorted()
    }

    private func sourceSignature(_ triangle: IndexedSurfaceTriangle) -> String {
        [triangle.sourceVertexIDs.x, triangle.sourceVertexIDs.y, triangle.sourceVertexIDs.z]
            .sorted()
            .map(String.init)
            .joined(separator: ",")
    }

    private func sharedSourceIDCount(
        _ first: IndexedSurfaceTriangle,
        _ second: IndexedSurfaceTriangle
    ) -> Int {
        let firstIDs = [
            first.sourceVertexIDs.x,
            first.sourceVertexIDs.y,
            first.sourceVertexIDs.z
        ]
        let secondIDs = [
            second.sourceVertexIDs.x,
            second.sourceVertexIDs.y,
            second.sourceVertexIDs.z
        ]
        var count = 0
        for firstID in firstIDs {
            for secondID in secondIDs where firstID == secondID {
                count += 1
            }
        }
        return count
    }

    private func assertConservation(
        _ partition: TriangleRegionPairPartition,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(
            partition.totalUniquePairCount,
            partition.sameTrianglePairCount
                + partition.sharedSourceEdgePairCount
                + partition.sharedSourceVertexPairCount
                + partition.eligibleRegionalPairCount,
            file: file,
            line: line
        )
    }

    private func assertQueryError(
        _ expected: TriangleRegionAABBQueryError,
        index: TriangleAABBQueryIndex,
        first: [Int],
        second: [Int],
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertThrowsError(
            try index.report(firstRegion: first, secondRegion: second),
            file: file,
            line: line
        ) { error in
            XCTAssertEqual(
                error as? TriangleRegionAABBQueryError,
                expected,
                file: file,
                line: line
            )
        }
    }
}
