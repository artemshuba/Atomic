@testable import AtomicCollision
import XCTest

final class StaticTrianglePairQueryTests: XCTestCase {
    private typealias Point = SIMD3<Float>

    func testEveryPrimitiveCombinationAndClosedBoundaryPath() throws {
        for fixture in fixtures() {
            let result = try query(fixture.first, fixture.second)
            assertResult(
                result,
                classification: fixture.classification,
                firstDimension: fixture.firstDimension,
                secondDimension: fixture.secondDimension,
                context: fixture.name
            )
            XCTAssertEqual(result, try query(fixture.first, fixture.second), fixture.name)

            let swapped = try query(fixture.second, fixture.first)
            assertResult(
                swapped,
                classification: fixture.classification,
                firstDimension: fixture.secondDimension,
                secondDimension: fixture.firstDimension,
                context: "\(fixture.name), swapped"
            )

            if fixture.classification == .intersectingOrTouching {
                let surface = try makeSurface([fixture.first, fixture.second])
                let report = try TriangleAABBQueryIndex(surface: surface).report(
                    firstRegion: [0],
                    secondRegion: [1]
                )
                XCTAssertTrue(
                    report.rawAABBCandidates.contains(TriangleOrdinalPair(0, 1)),
                    "contact must survive conservative AABB broadphase: \(fixture.name)"
                )
            }
        }
    }

    func testAllVertexPermutationsAndPairSwapPreserveClassificationAndDimensions() throws {
        var aggregateEvaluations = 0
        var aggregateFastFilters = 0
        var aggregateExactFallbacks = 0
        for fixture in fixtures() {
            for firstPermutation in Self.permutations {
                for secondPermutation in Self.permutations {
                    let first = permute(fixture.first, firstPermutation)
                    let second = permute(fixture.second, secondPermutation)
                    let result = try query(first, second)
                    aggregateEvaluations += result.predicateSummary.evaluationCount
                    aggregateFastFilters += result.predicateSummary.fastFilterCount
                    aggregateExactFallbacks += result.predicateSummary.exactFallbackCount
                    assertResult(
                        result,
                        classification: fixture.classification,
                        firstDimension: fixture.firstDimension,
                        secondDimension: fixture.secondDimension,
                        context: "\(fixture.name), \(firstPermutation), \(secondPermutation)"
                    )
                    // The public witness names caller-authored corners, so permutation may change it;
                    // replay of the same exact input must remain byte-for-byte deterministic.
                    XCTAssertEqual(result, try query(first, second), fixture.name)

                    let swapped = try query(second, first)
                    aggregateEvaluations += swapped.predicateSummary.evaluationCount
                    aggregateFastFilters += swapped.predicateSummary.fastFilterCount
                    aggregateExactFallbacks += swapped.predicateSummary.exactFallbackCount
                    assertResult(
                        swapped,
                        classification: fixture.classification,
                        firstDimension: fixture.secondDimension,
                        secondDimension: fixture.firstDimension,
                        context: "\(fixture.name), swapped"
                    )
                    XCTAssertEqual(swapped, try query(second, first), fixture.name)
                }
            }
        }
        XCTAssertEqual(aggregateEvaluations, 40_650)
        XCTAssertEqual(aggregateFastFilters, 22_818)
        XCTAssertEqual(aggregateExactFallbacks, 17_832)
    }

    func testDiagonalPairsRemainTruthfulForEveryPrimitiveDimension() throws {
        let triangles = [
            point(Point(1, 2, 3)),
            segment(Point(-1, 0, 0), Point(2, 0, 0)),
            area(Point(0, 0, 0), Point(2, 0, 0), Point(0, 2, 0))
        ]
        let surface = try makeSurface(triangles)
        for (ordinal, dimension) in [
            (0, TrianglePrimitiveDimension.point),
            (1, TrianglePrimitiveDimension.segment),
            (2, TrianglePrimitiveDimension.area)
        ] {
            let result = try CollisionQueries.triangleTriangle(
                TriangleOrdinalPair(ordinal, ordinal),
                in: surface
            )
            assertResult(
                result,
                classification: .intersectingOrTouching,
                firstDimension: dimension,
                secondDimension: dimension,
                context: "diagonal \(ordinal)"
            )
            XCTAssertEqual(result.pair, TriangleOrdinalPair(ordinal, ordinal))
        }
    }

    func testSourceAdjacentAndDuplicateGeometryIsNotSilentlyExcluded() throws {
        let triangle = area(Point(0, 0, 0), Point(2, 0, 0), Point(0, 2, 0))
        let positions = triangle + triangle
        let surface = try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: [0, 1, 2, 3, 4, 5],
            renderVertexSourceIDs: [0, 1, 2, 2, 1, 0],
            sourceVertexCount: 3
        )
        let result = try CollisionQueries.triangleTriangle(
            TriangleOrdinalPair(0, 1),
            in: surface
        )
        XCTAssertEqual(result.classification, .intersectingOrTouching)
        XCTAssertEqual(result.firstPrimitiveDimension, .area)
        XCTAssertEqual(result.secondPrimitiveDimension, .area)
    }

    func testSignedZeroSubnormalGreatestFiniteAndOneULPGaps() throws {
        let negativeZero = Float(bitPattern: 0x8000_0000)
        let signedZeroContact = try query(
            point(Point(negativeZero, 0, negativeZero)),
            point(Point(0, negativeZero, 0))
        )
        XCTAssertEqual(signedZeroContact.classification, .intersectingOrTouching)

        let subnormal = Float.leastNonzeroMagnitude
        let offPlane = try query(
            point(Point(subnormal, subnormal, subnormal)),
            area(Point(0, 0, 0), Point(subnormal, 0, 0), Point(0, subnormal, 0))
        )
        XCTAssertEqual(offPlane.classification, .separated)

        let one = Float(1)
        let oneULPGap = try query(
            segment(Point(0, 0, 0), Point(one, 0, 0)),
            segment(Point(one.nextUp, 0, 0), Point(2, 0, 0))
        )
        XCTAssertEqual(oneULPGap.classification, .separated)

        let maximum = Float.greatestFiniteMagnitude
        let extremeContact = try query(
            point(Point(maximum, -maximum, 0)),
            segment(Point(maximum.nextDown, -maximum, 0), Point(maximum, -maximum, 0))
        )
        XCTAssertEqual(extremeContact.classification, .intersectingOrTouching)
    }

    func testOrdinalFailuresAreTypedAndEmptySurfaceDoesNotTrap() throws {
        let surface = try makeSurface([
            area(Point(0, 0, 0), Point(1, 0, 0), Point(0, 1, 0))
        ])
        assertQueryError(
            .triangleOrdinalOutOfRange(ordinal: -1, triangleCount: 1),
            pair: TriangleOrdinalPair(-1, 0),
            surface: surface
        )
        assertQueryError(
            .triangleOrdinalOutOfRange(ordinal: 1, triangleCount: 1),
            pair: TriangleOrdinalPair(0, 1),
            surface: surface
        )

        let empty = try IndexedTriangleSurface(
            positions: [],
            triangleVertexIndices: [],
            renderVertexSourceIDs: [],
            sourceVertexCount: 0
        )
        assertQueryError(
            .triangleOrdinalOutOfRange(ordinal: 0, triangleCount: 0),
            pair: TriangleOrdinalPair(0, 0),
            surface: empty
        )
    }

    func testPublicResultCrossesDetachedTaskBoundary() async throws {
        let surface = try makeSurface([
            segment(Point(0, 0, -1), Point(0, 0, 1)),
            area(Point(-1, -1, 0), Point(1, -1, 0), Point(0, 1, 0))
        ])
        let result = try await Task.detached {
            try CollisionQueries.triangleTriangle(TriangleOrdinalPair(0, 1), in: surface)
        }.value
        XCTAssertEqual(result.classification, .intersectingOrTouching)
        XCTAssertEqual(result.firstPrimitiveDimension, .segment)
        XCTAssertEqual(result.secondPrimitiveDimension, .area)
    }

    private struct Fixture {
        let name: String
        let first: [Point]
        let second: [Point]
        let classification: StaticTrianglePairClassification
        let firstDimension: TrianglePrimitiveDimension
        let secondDimension: TrianglePrimitiveDimension
    }

    private func fixtures() -> [Fixture] {
        let origin = Point.zero
        let baseArea = area(origin, Point(2, 0, 0), Point(0, 2, 0))
        let xSegment = segment(Point(-1, 0, 0), Point(1, 0, 0))
        return [
            fixture("point-point equal", point(origin), point(origin), .intersectingOrTouching, .point, .point),
            fixture("point-point separate", point(origin), point(Point(0, 0, 1)), .separated, .point, .point),
            fixture("point-segment endpoint", point(Point(-1, 0, 0)), xSegment, .intersectingOrTouching, .point, .segment),
            fixture("point-segment interior", point(origin), xSegment, .intersectingOrTouching, .point, .segment),
            fixture("point-segment collinear outside", point(Point(2, 0, 0)), xSegment, .separated, .point, .segment),
            fixture("point-segment off line", point(Point(0, 1, 0)), xSegment, .separated, .point, .segment),
            fixture("point-area face", point(Point(0.5, 0.5, 0)), baseArea, .intersectingOrTouching, .point, .area),
            fixture("point-area edge", point(Point(1, 0, 0)), baseArea, .intersectingOrTouching, .point, .area),
            fixture("point-area vertex", point(origin), baseArea, .intersectingOrTouching, .point, .area),
            fixture("point-area coplanar outside", point(Point(2, 2, 0)), baseArea, .separated, .point, .area),
            fixture("point-area off plane", point(Point(0.5, 0.5, 1)), baseArea, .separated, .point, .area),
            fixture("segment-segment proper crossing", xSegment, segment(Point(0, -1, 0), Point(0, 1, 0)), .intersectingOrTouching, .segment, .segment),
            fixture("segment-segment endpoint touch", xSegment, segment(Point(1, 0, 0), Point(1, 1, 0)), .intersectingOrTouching, .segment, .segment),
            fixture("segment-segment collinear overlap", xSegment, segment(Point(0, 0, 0), Point(2, 0, 0)), .intersectingOrTouching, .segment, .segment),
            fixture("segment-segment collinear disjoint", xSegment, segment(Point(2, 0, 0), Point(3, 0, 0)), .separated, .segment, .segment),
            fixture("segment-segment parallel disjoint", xSegment, segment(Point(-1, 1, 0), Point(1, 1, 0)), .separated, .segment, .segment),
            fixture("segment-segment skew projected crossing", xSegment, segment(Point(0, -1, 1), Point(0, 1, 1)), .separated, .segment, .segment),
            fixture(
                "unsafe projected segment crossing trap",
                segment(Point(0, 0, 0), Point(2, 0, 2)),
                segment(Point(0, 0, 2), Point(2, 0, 4)),
                .separated,
                .segment,
                .segment
            ),
            fixture("segment-area transverse face", segment(Point(0.5, 0.5, -1), Point(0.5, 0.5, 1)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area transverse edge", segment(Point(1, 0, -1), Point(1, 0, 1)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area transverse vertex", segment(Point(0, 0, -1), Point(0, 0, 1)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area endpoint on face", segment(Point(0.5, 0.5, 0), Point(0.5, 0.5, 1)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area straddle outside", segment(Point(3, 3, -1), Point(3, 3, 1)), baseArea, .separated, .segment, .area),
            fixture("segment-area same side", segment(Point(0.5, 0.5, 1), Point(0.5, 0.5, 2)), baseArea, .separated, .segment, .area),
            fixture("segment-area coplanar contained", segment(Point(0.25, 0.25, 0), Point(0.75, 0.25, 0)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area coplanar crossing", segment(Point(-1, 1, 0), Point(2, 1, 0)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area coplanar edge overlap", segment(Point(0.5, 0, 0), Point(1.5, 0, 0)), baseArea, .intersectingOrTouching, .segment, .area),
            fixture("segment-area coplanar disjoint", segment(Point(3, 0, 0), Point(4, 0, 0)), baseArea, .separated, .segment, .area),
            fixture("area-area identical", baseArea, baseArea, .intersectingOrTouching, .area, .area),
            fixture("area-area coplanar containment", baseArea, area(Point(0.25, 0.25, 0), Point(0.75, 0.25, 0), Point(0.25, 0.75, 0)), .intersectingOrTouching, .area, .area),
            fixture("area-area coplanar partial overlap", baseArea, area(Point(1, -0.5, 0), Point(2.5, 1, 0), Point(1, 2.5, 0)), .intersectingOrTouching, .area, .area),
            fixture("area-area shared edge", baseArea, area(Point(0, 0, 0), Point(2, 0, 0), Point(1, -1, 0)), .intersectingOrTouching, .area, .area),
            fixture("area-area vertex touch", baseArea, area(Point(2, 0, 0), Point(3, 0, 0), Point(2, 1, 0)), .intersectingOrTouching, .area, .area),
            fixture("area-area coplanar disjoint", baseArea, area(Point(3, 0, 0), Point(4, 0, 0), Point(3, 1, 0)), .separated, .area, .area),
            fixture("area-area parallel planes", baseArea, area(Point(0, 0, 1), Point(2, 0, 1), Point(0, 2, 1)), .separated, .area, .area),
            fixture("area-area noncoplanar crossing", baseArea, area(Point(0.5, 0.5, -1), Point(0.5, 0.5, 1), Point(1.5, 0.5, 0)), .intersectingOrTouching, .area, .area),
            fixture("area-area strict separation", baseArea, area(Point(3, 0, -1), Point(3, 0, 1), Point(3, 1, 0)), .separated, .area, .area)
        ]
    }

    private func fixture(
        _ name: String,
        _ first: [Point],
        _ second: [Point],
        _ classification: StaticTrianglePairClassification,
        _ firstDimension: TrianglePrimitiveDimension,
        _ secondDimension: TrianglePrimitiveDimension
    ) -> Fixture {
        Fixture(
            name: name,
            first: first,
            second: second,
            classification: classification,
            firstDimension: firstDimension,
            secondDimension: secondDimension
        )
    }

    private func point(_ value: Point) -> [Point] { [value, value, value] }
    private func segment(_ first: Point, _ second: Point) -> [Point] { [first, second, first] }
    private func area(_ first: Point, _ second: Point, _ third: Point) -> [Point] {
        [first, second, third]
    }

    private func permute(_ triangle: [Point], _ permutation: [Int]) -> [Point] {
        permutation.map { triangle[$0] }
    }

    private func query(
        _ first: [Point],
        _ second: [Point]
    ) throws -> StaticTrianglePairQueryResult {
        let surface = try makeSurface([first, second])
        return try CollisionQueries.triangleTriangle(TriangleOrdinalPair(1, 0), in: surface)
    }

    private func makeSurface(_ triangles: [[Point]]) throws -> IndexedTriangleSurface {
        var positions: [Point] = []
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

    private func assertResult(
        _ result: StaticTrianglePairQueryResult,
        classification: StaticTrianglePairClassification,
        firstDimension: TrianglePrimitiveDimension,
        secondDimension: TrianglePrimitiveDimension,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(result.classification, classification, context, file: file, line: line)
        XCTAssertEqual(result.firstPrimitiveDimension, firstDimension, context, file: file, line: line)
        XCTAssertEqual(result.secondPrimitiveDimension, secondDimension, context, file: file, line: line)
        XCTAssertEqual(
            result.predicateSummary.evaluationCount,
            result.predicateSummary.fastFilterCount + result.predicateSummary.exactFallbackCount,
            context,
            file: file,
            line: line
        )
        XCTAssertGreaterThanOrEqual(result.predicateSummary.fastFilterCount, 0, file: file, line: line)
        XCTAssertGreaterThanOrEqual(result.predicateSummary.exactFallbackCount, 0, file: file, line: line)
        if classification == .intersectingOrTouching {
            XCTAssertNotNil(result.contactWitness, context, file: file, line: line)
            if let witness = result.contactWitness {
                assertFeature(witness.firstFeature, pair: result.pair, file: file, line: line)
                assertFeature(witness.secondFeature, pair: result.pair, file: file, line: line)
            }
        } else {
            XCTAssertNil(result.contactWitness, context, file: file, line: line)
        }
    }

    private func assertFeature(
        _ reference: StaticTriangleFeatureReference,
        pair: TriangleOrdinalPair,
        file: StaticString,
        line: UInt
    ) {
        XCTAssertTrue(
            reference.triangleOrdinal == pair.low || reference.triangleOrdinal == pair.high,
            file: file,
            line: line
        )
        switch reference.feature {
        case .vertex(let corner):
            XCTAssertTrue((0...2).contains(corner), file: file, line: line)
        case let .edge(firstCorner, secondCorner):
            XCTAssertTrue((0...2).contains(firstCorner), file: file, line: line)
            XCTAssertTrue((0...2).contains(secondCorner), file: file, line: line)
            XCTAssertLessThan(firstCorner, secondCorner, file: file, line: line)
        case .face:
            break
        }
    }

    private func assertQueryError(
        _ expected: StaticTrianglePairQueryError,
        pair: TriangleOrdinalPair,
        surface: IndexedTriangleSurface,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertThrowsError(
            try CollisionQueries.triangleTriangle(pair, in: surface),
            file: file,
            line: line
        ) { error in
            XCTAssertEqual(error as? StaticTrianglePairQueryError, expected, file: file, line: line)
        }
    }

    private static let permutations = [
        [0, 1, 2], [0, 2, 1], [1, 0, 2],
        [1, 2, 0], [2, 0, 1], [2, 1, 0]
    ]
}
