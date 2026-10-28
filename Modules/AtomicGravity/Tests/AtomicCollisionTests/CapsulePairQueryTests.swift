import AtomicBase
@testable import AtomicCollision
import simd
import XCTest

final class CapsulePairQueryTests: XCTestCase {
    private struct AxisCase {
        var name: String
        var first: Capsule3
        var second: Capsule3
        var expectedFirst: Vector3
        var expectedSecond: Vector3
    }

    func testCompleteConstrainedSegmentRectangleActiveSets() {
        let cases: [AxisCase] = [
            .init(
                name: "interior/interior",
                first: capsule((-1, 0, 0), (1, 0, 0)),
                second: capsule((0, -1, 1), (0, 1, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(0, 0, 1)
            ),
            .init(
                name: "A interior/B start",
                first: capsule((-1, 0, 0), (1, 0, 0)),
                second: capsule((0, 1, 1), (0, 2, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(0, 1, 1)
            ),
            .init(
                name: "A interior/B end",
                first: capsule((-1, 0, 0), (1, 0, 0)),
                second: capsule((0, -2, 1), (0, -1, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(0, -1, 1)
            ),
            .init(
                name: "A start/B interior",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((-1, -1, 1), (-1, 1, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(-1, 0, 1)
            ),
            .init(
                name: "A end/B interior",
                first: capsule((-1, 0, 0), (0, 0, 0)),
                second: capsule((1, -1, 1), (1, 1, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(1, 0, 1)
            ),
            .init(
                name: "A start/B start",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((-1, 1, 1), (-1, 2, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(-1, 1, 1)
            ),
            .init(
                name: "A start/B end",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((-1, 2, 1), (-1, 1, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(-1, 1, 1)
            ),
            .init(
                name: "A end/B start",
                first: capsule((-1, 0, 0), (0, 0, 0)),
                second: capsule((1, 1, 1), (1, 2, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(1, 1, 1)
            ),
            .init(
                name: "A end/B end",
                first: capsule((-1, 0, 0), (0, 0, 0)),
                second: capsule((1, 2, 1), (1, 1, 1)),
                expectedFirst: Vector3(0, 0, 0),
                expectedSecond: Vector3(1, 1, 1)
            )
        ]

        for item in cases {
            let result = CollisionQueries.capsuleCapsule(item.first, item.second)
            assertVector(result.closestAxisPointOnFirst, item.expectedFirst, item.name)
            assertVector(result.closestAxisPointOnSecond, item.expectedSecond, item.name)
            assertCoreInvariants(first: item.first, second: item.second, name: item.name)
        }
    }

    func testParallelOffsetOverlapDisjointAndAntiparallelCases() {
        let cases: [AxisCase] = [
            .init(
                name: "parallel full overlap",
                first: capsule((0, 0, 0), (4, 0, 0)),
                second: capsule((1, 2, 0), (3, 2, 0)),
                expectedFirst: Vector3(2, 0, 0),
                expectedSecond: Vector3(2, 2, 0)
            ),
            .init(
                name: "parallel partial overlap",
                first: capsule((0, 0, 0), (3, 0, 0)),
                second: capsule((2, 2, 0), (5, 2, 0)),
                expectedFirst: Vector3(2.5, 0, 0),
                expectedSecond: Vector3(2.5, 2, 0)
            ),
            .init(
                name: "parallel disjoint",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((2, 2, 0), (3, 2, 0)),
                expectedFirst: Vector3(1, 0, 0),
                expectedSecond: Vector3(2, 2, 0)
            ),
            .init(
                name: "authored antiparallel",
                first: capsule((0, 0, 0), (4, 0, 0)),
                second: capsule((3, 2, 0), (1, 2, 0)),
                expectedFirst: Vector3(2, 0, 0),
                expectedSecond: Vector3(2, 2, 0)
            )
        ]
        for item in cases {
            let result = CollisionQueries.capsuleCapsule(item.first, item.second)
            assertVector(result.closestAxisPointOnFirst, item.expectedFirst, item.name)
            assertVector(result.closestAxisPointOnSecond, item.expectedSecond, item.name)
            XCTAssertEqual(
                result.normal,
                (item.expectedSecond - item.expectedFirst).normalized(),
                item.name
            )
            assertCoreInvariants(first: item.first, second: item.second, name: item.name)
        }
    }

    func testCollinearOverlapRepresentativesAndIdenticalGeometryFallback() {
        let cases: [AxisCase] = [
            .init(
                name: "collinear disjoint",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((2, 0, 0), (3, 0, 0)),
                expectedFirst: Vector3(1, 0, 0),
                expectedSecond: Vector3(2, 0, 0)
            ),
            .init(
                name: "collinear partial overlap",
                first: capsule((0, 0, 0), (3, 0, 0)),
                second: capsule((2, 0, 0), (5, 0, 0)),
                expectedFirst: Vector3(2.5, 0, 0),
                expectedSecond: Vector3(2.5, 0, 0)
            ),
            .init(
                name: "collinear contained",
                first: capsule((0, 0, 0), (5, 0, 0)),
                second: capsule((2, 0, 0), (3, 0, 0)),
                expectedFirst: Vector3(2.5, 0, 0),
                expectedSecond: Vector3(2.5, 0, 0)
            )
        ]
        for item in cases {
            let result = CollisionQueries.capsuleCapsule(item.first, item.second)
            assertVector(result.closestAxisPointOnFirst, item.expectedFirst, item.name)
            assertVector(result.closestAxisPointOnSecond, item.expectedSecond, item.name)
            assertCoreInvariants(first: item.first, second: item.second, name: item.name)
        }

        let identicalFirst = capsule((0, 0, 0), (3, 0, 0), radius: 0.5)
        let identicalSecond = capsule((3, 0, 0), (0, 0, 0), radius: 0.5)
        let identical = CollisionQueries.capsuleCapsule(identicalFirst, identicalSecond)
        assertVector(identical.closestAxisPointOnFirst, Vector3(1.5, 0, 0))
        assertVector(identical.closestAxisPointOnSecond, Vector3(1.5, 0, 0))
        XCTAssertEqual(identical.normal, Vector3(0, 0, 1))
        XCTAssertEqual(identical.signedSeparation, -1, accuracy: 0.000_001)
        assertFiniteUnitAndProjection(identical)
    }

    func testNearParallelPerpendicularCrossingKnownSkewAndVeryShortAxis() {
        let nearParallelFirst = capsule((0, 0, 0), (1_000_000, 0, 0))
        let nearParallelSecond = capsule((0, 1, 0), (1_000_000, 1.1, 0))
        let nearParallel = CollisionQueries.capsuleCapsule(nearParallelFirst, nearParallelSecond)
        XCTAssertEqual(nearParallel.signedSeparation, 1, accuracy: 0.000_1)
        XCTAssertGreaterThan(nearParallel.normal.y, 0.999)
        assertCoreInvariants(first: nearParallelFirst, second: nearParallelSecond, name: "near parallel")

        let crossingFirst = capsule((-1, 0, 0), (1, 0, 0), radius: 0.2)
        let crossingSecond = capsule((0, -1, 0), (0, 1, 0), radius: 0.3)
        let crossing = CollisionQueries.capsuleCapsule(crossingFirst, crossingSecond)
        assertVector(crossing.closestAxisPointOnFirst, .zero)
        assertVector(crossing.closestAxisPointOnSecond, .zero)
        XCTAssertEqual(crossing.normal, Vector3(0, 0, 1))
        XCTAssertEqual(crossing.signedSeparation, -0.5, accuracy: 0.000_001)
        assertCoreInvariants(first: crossingFirst, second: crossingSecond, name: "crossing")

        let skewFirst = capsule((-1, 0, 0), (1, 0, 0), radius: 0.25)
        let skewSecond = capsule((0, -1, 2), (0, 1, 2), radius: 0.5)
        let skew = CollisionQueries.capsuleCapsule(skewFirst, skewSecond)
        assertVector(skew.closestAxisPointOnFirst, .zero)
        assertVector(skew.closestAxisPointOnSecond, Vector3(0, 0, 2))
        XCTAssertEqual(skew.normal, Vector3(0, 0, 1))
        XCTAssertEqual(skew.signedSeparation, 1.25, accuracy: 0.000_001)
        assertCoreInvariants(first: skewFirst, second: skewSecond, name: "skew")

        let shortFirst = capsule((0, 0, 0), (1e-20, 0, 0))
        let shortSecond = capsule((1, -1, 0), (1, 1, 0))
        let short = CollisionQueries.capsuleCapsule(shortFirst, shortSecond)
        // Both endpoint distances round identically in Double at this scale. The documented
        // lexicographic tie-break chooses the lower world midpoint deterministically.
        assertVector(short.closestAxisPointOnFirst, .zero, accuracy: 1e-25)
        assertVector(short.closestAxisPointOnSecond, Vector3(1, 0, 0))
        XCTAssertEqual(short.signedSeparation, 1, accuracy: 0.000_001)
        assertCoreInvariants(first: shortFirst, second: shortSecond, name: "very short")
    }

    func testNearParallelThresholdAgainstIndependentReferenceAndActiveSets() {
        let risingFirst = capsule((0, 0, 0), (1_000_000, 0, 0))
        let risingSecond = capsule((0, 1, 0), (1_000_000, 1.1, 0))
        let fallingFirst = capsule((0, 0, 0), (1_000_000, 0, 0))
        let fallingSecond = capsule((0, 1.1, 0), (1_000_000, 1, 0))
        let unequalFirst = capsule((0, 0, 0), (2_000_000, 0, 0))
        let unequalSecond = capsule((250_000, 2, 0), (750_000, 2.05, 0))
        let tinySlopeFirst = capsule((0, 0, 0), (1, 0, 0))
        let tinySlopeSecond = capsule(
            (0, 1, 0),
            (1, 1, Float.leastNormalMagnitude)
        )

        var cases: [(String, Capsule3, Capsule3)] = [
            ("positive slope", risingFirst, risingSecond),
            ("negative slope", fallingFirst, fallingSecond),
            ("unequal lengths", unequalFirst, unequalSecond),
            ("smallest practical relative determinant", tinySlopeFirst, tinySlopeSecond)
        ]
        let translation = Vector3(1_000_000_000, -100, 300_000_000)
        cases.append((
            "large common translation",
            translatedCapsule(risingFirst, by: translation),
            translatedCapsule(risingSecond, by: translation)
        ))
        for scale: Float in [0.0001, 10_000] {
            cases.append((
                "uniform scale \(scale)",
                scaledCapsule(risingFirst, by: scale),
                scaledCapsule(risingSecond, by: scale)
            ))
        }

        for (name, first, second) in cases {
            let reference = referenceClosestAxisPair(first, second)
            let result = CollisionQueries.capsuleCapsule(first, second)
            assertVector(
                result.closestAxisPointOnFirst,
                reference.first,
                "\(name): first active-set witness",
                accuracy: referenceAccuracy(reference.first)
            )
            assertVector(
                result.closestAxisPointOnSecond,
                reference.second,
                "\(name): second active-set witness",
                accuracy: referenceAccuracy(reference.second)
            )
            let referenceSeparation = (reference.second - reference.first).length()
                - first.radius - second.radius
            XCTAssertEqual(
                result.signedSeparation,
                referenceSeparation,
                accuracy: max(0.000_001, abs(referenceSeparation) * 0.000_002),
                name
            )
            assertCoreInvariants(first: first, second: second, name: name)
        }

        let rising = CollisionQueries.capsuleCapsule(risingFirst, risingSecond)
        XCTAssertEqual(rising.closestAxisPointOnFirst, risingFirst.start)
        XCTAssertEqual(rising.closestAxisPointOnSecond, risingSecond.start)
        let falling = CollisionQueries.capsuleCapsule(fallingFirst, fallingSecond)
        XCTAssertEqual(falling.closestAxisPointOnFirst, fallingFirst.end)
        XCTAssertEqual(falling.closestAxisPointOnSecond, fallingSecond.end)

        // The exact-parallel side of the relative test deliberately uses the overlap midpoint rather
        // than one arbitrary endpoint of the non-unique closest set.
        let exactParallelFirst = capsule((0, 0, 0), (1_000_000, 0, 0))
        let exactParallelSecond = capsule((0, 1, 0), (1_000_000, 1, 0))
        let exactParallel = CollisionQueries.capsuleCapsule(exactParallelFirst, exactParallelSecond)
        XCTAssertEqual(exactParallel.closestAxisPointOnFirst, Vector3(500_000, 0, 0))
        XCTAssertEqual(exactParallel.closestAxisPointOnSecond, Vector3(500_000, 1, 0))
    }

    func testLongSegmentsDoNotTurnDistinctBoundaryDistancesIntoTie() {
        let first = capsule((0, 0, 0), (1_000_000, 0, 0))
        let second = capsule((0, 1.01, 0), (1_000_000, 1, 0))
        let result = CollisionQueries.capsuleCapsule(first, second)
        XCTAssertEqual(result.closestAxisPointOnFirst, first.end)
        XCTAssertEqual(result.closestAxisPointOnSecond, second.end)
        XCTAssertEqual(result.signedSeparation, 1, accuracy: 0.000_001)
        assertCoreInvariants(first: first, second: second, name: "long-segment distinct boundary distances")
    }

    func testSmallestRepresentableDistinctWitnessUsesDirectionalNormal() {
        let distance = Float.leastNonzeroMagnitude
        let first = capsule((0, 0, 0), (0, 0, 0))
        let second = capsule((distance, 0, 0), (distance, 0, 0))
        let result = CollisionQueries.capsuleCapsule(first, second)
        XCTAssertEqual(result.closestAxisPointOnFirst, .zero)
        XCTAssertEqual(result.closestAxisPointOnSecond, Vector3(distance, 0, 0))
        XCTAssertEqual(result.normal, Vector3(1, 0, 0))
        XCTAssertEqual(result.signedSeparation, distance)
        assertCoreInvariants(first: first, second: second, name: "smallest Float witness delta")
    }

    func testPointSegmentAndPointPointDegeneracies() {
        let cases: [AxisCase] = [
            .init(
                name: "A point/B interior",
                first: capsule((0, 0, 0), (0, 0, 0)),
                second: capsule((-1, 1, 0), (1, 1, 0)),
                expectedFirst: .zero,
                expectedSecond: Vector3(0, 1, 0)
            ),
            .init(
                name: "A point/B start",
                first: capsule((-2, 0, 0), (-2, 0, 0)),
                second: capsule((0, 0, 0), (1, 0, 0)),
                expectedFirst: Vector3(-2, 0, 0),
                expectedSecond: .zero
            ),
            .init(
                name: "A point/B end",
                first: capsule((2, 0, 0), (2, 0, 0)),
                second: capsule((0, 0, 0), (1, 0, 0)),
                expectedFirst: Vector3(2, 0, 0),
                expectedSecond: Vector3(1, 0, 0)
            ),
            .init(
                name: "B point/A interior",
                first: capsule((-1, 1, 0), (1, 1, 0)),
                second: capsule((0, 0, 0), (0, 0, 0)),
                expectedFirst: Vector3(0, 1, 0),
                expectedSecond: .zero
            ),
            .init(
                name: "B point/A start",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((-2, 0, 0), (-2, 0, 0)),
                expectedFirst: .zero,
                expectedSecond: Vector3(-2, 0, 0)
            ),
            .init(
                name: "B point/A end",
                first: capsule((0, 0, 0), (1, 0, 0)),
                second: capsule((2, 0, 0), (2, 0, 0)),
                expectedFirst: Vector3(1, 0, 0),
                expectedSecond: Vector3(2, 0, 0)
            ),
            .init(
                name: "both points distinct",
                first: capsule((0, 0, 0), (0, 0, 0)),
                second: capsule((0, 3, 0), (0, 3, 0)),
                expectedFirst: .zero,
                expectedSecond: Vector3(0, 3, 0)
            )
        ]
        for item in cases {
            let result = CollisionQueries.capsuleCapsule(item.first, item.second)
            assertVector(result.closestAxisPointOnFirst, item.expectedFirst, item.name)
            assertVector(result.closestAxisPointOnSecond, item.expectedSecond, item.name)
            assertCoreInvariants(first: item.first, second: item.second, name: item.name)
        }

        let coincidentEqualFirst = capsule((2, 3, 4), (2, 3, 4), radius: 1)
        let coincidentEqualSecond = capsule((2, 3, 4), (2, 3, 4), radius: 1)
        let equal = CollisionQueries.capsuleCapsule(coincidentEqualFirst, coincidentEqualSecond)
        XCTAssertEqual(equal.normal, Vector3(1, 0, 0))
        XCTAssertEqual(equal.signedSeparation, -2, accuracy: 0.000_001)
        assertFiniteUnitAndProjection(equal)

        let coincidentUnequalFirst = capsule((2, 3, 4), (2, 3, 4), radius: 1)
        let coincidentUnequalSecond = capsule((2, 3, 4), (2, 3, 4), radius: 2)
        let unequal = CollisionQueries.capsuleCapsule(coincidentUnequalFirst, coincidentUnequalSecond)
        XCTAssertEqual(unequal.normal, Vector3(1, 0, 0))
        XCTAssertEqual(unequal.signedSeparation, -3, accuracy: 0.000_001)
        assertCoreInvariants(
            first: coincidentUnequalFirst,
            second: coincidentUnequalSecond,
            name: "coincident unequal spheres"
        )
    }

    func testSignedSeparationTangencyPenetrationRadiiAndSurfaceDirections() {
        let cases: [(String, Capsule3, Capsule3, Float, Vector3)] = [
            (
                "separated",
                capsule((-1, 0, 0), (1, 0, 0), radius: 0.5),
                capsule((-1, 3, 0), (1, 3, 0), radius: 0.5),
                2,
                Vector3(0, 1, 0)
            ),
            (
                "tangent",
                capsule((-1, 0, 0), (1, 0, 0), radius: 0.5),
                capsule((-1, 1, 0), (1, 1, 0), radius: 0.5),
                0,
                Vector3(0, 1, 0)
            ),
            (
                "penetrating",
                capsule((-1, 0, 0), (1, 0, 0), radius: 0.5),
                capsule((-1, 0.75, 0), (1, 0.75, 0), radius: 0.5),
                -0.25,
                Vector3(0, 1, 0)
            ),
            (
                "unequal radii",
                capsule((-1, 0, 0), (1, 0, 0), radius: 1),
                capsule((-1, 4, 0), (1, 4, 0), radius: 0.5),
                2.5,
                Vector3(0, 1, 0)
            ),
            (
                "zero radii",
                capsule((-1, 0, 0), (1, 0, 0)),
                capsule((-1, 2, 0), (1, 2, 0)),
                2,
                Vector3(0, 1, 0)
            )
        ]
        for (name, first, second, separation, normal) in cases {
            let result = CollisionQueries.capsuleCapsule(first, second)
            XCTAssertEqual(result.signedSeparation, separation, accuracy: 0.000_001, name)
            XCTAssertEqual(result.normal, normal, name)
            XCTAssertEqual(result.isSeparated, separation > 0, name)
            XCTAssertEqual(result.penetrationDepth, max(0, -separation), accuracy: 0.000_001, name)
            assertCoreInvariants(first: first, second: second, name: name)
        }

        let overlapFirst = capsule((0, 0, 0), (2, 0, 0), radius: 0.5)
        let overlapSecond = capsule((1, 0, 0), (3, 0, 0), radius: 0.25)
        let overlap = CollisionQueries.capsuleCapsule(overlapFirst, overlapSecond)
        assertVector(overlap.closestAxisPointOnFirst, Vector3(1.5, 0, 0))
        assertVector(overlap.closestAxisPointOnSecond, Vector3(1.5, 0, 0))
        XCTAssertEqual(overlap.normal, Vector3(0, 0, 1))
        XCTAssertEqual(overlap.signedSeparation, -0.75, accuracy: 0.000_001)
        assertCoreInvariants(first: overlapFirst, second: overlapSecond, name: "overlapping collinear")
    }

    func testTranslationRotationAndUniformScaleCovariance() {
        let first = capsule((-1, 0, 0), (1, 0, 0), radius: 0.25)
        let second = capsule((0, -1, 2), (0, 1, 2), radius: 0.5)
        let baseline = CollisionQueries.capsuleCapsule(first, second)

        let translation = Vector3(13, -7, 5)
        let translated = CollisionQueries.capsuleCapsule(
            translatedCapsule(first, by: translation),
            translatedCapsule(second, by: translation)
        )
        XCTAssertEqual(translated.signedSeparation, baseline.signedSeparation, accuracy: 0.000_01)
        assertVector(translated.normal, baseline.normal)
        assertVector(
            translated.closestAxisPointOnFirst,
            baseline.closestAxisPointOnFirst + translation,
            accuracy: 0.000_01
        )
        assertVector(
            translated.closestAxisPointOnSecond,
            baseline.closestAxisPointOnSecond + translation,
            accuracy: 0.000_01
        )
        assertVector(translated.surfacePointOnFirst, baseline.surfacePointOnFirst + translation, accuracy: 0.000_01)
        assertVector(translated.surfacePointOnSecond, baseline.surfacePointOnSecond + translation, accuracy: 0.000_01)

        let rotated = CollisionQueries.capsuleCapsule(
            rotatedCapsule90Z(first),
            rotatedCapsule90Z(second)
        )
        XCTAssertEqual(rotated.signedSeparation, baseline.signedSeparation, accuracy: 0.000_01)
        assertVector(rotated.normal, rotate90Z(baseline.normal))
        assertVector(rotated.closestAxisPointOnFirst, rotate90Z(baseline.closestAxisPointOnFirst))
        assertVector(rotated.closestAxisPointOnSecond, rotate90Z(baseline.closestAxisPointOnSecond))
        assertVector(rotated.surfacePointOnFirst, rotate90Z(baseline.surfacePointOnFirst))
        assertVector(rotated.surfacePointOnSecond, rotate90Z(baseline.surfacePointOnSecond))

        for scale: Float in [0.0001, 10_000] {
            let scaled = CollisionQueries.capsuleCapsule(
                scaledCapsule(first, by: scale),
                scaledCapsule(second, by: scale)
            )
            let accuracy = max(0.000_000_1, scale * 0.000_002)
            XCTAssertEqual(scaled.signedSeparation, baseline.signedSeparation * scale, accuracy: accuracy)
            assertVector(scaled.normal, baseline.normal, accuracy: 0.000_01)
            assertVector(
                scaled.closestAxisPointOnFirst,
                baseline.closestAxisPointOnFirst * scale,
                accuracy: accuracy
            )
            assertVector(
                scaled.closestAxisPointOnSecond,
                baseline.closestAxisPointOnSecond * scale,
                accuracy: accuracy
            )
            assertFiniteUnitAndProjection(scaled, accuracy: accuracy)
        }
    }

    func testCertifiedBoundsContainAnalyticPointPointPointSegmentAndRadiusCases() {
        let smallest = Float.leastNonzeroMagnitude
        let cases: [(String, Capsule3, Capsule3, Double)] = [
            (
                "3-4-5 points",
                capsule((0, 0, 0), (0, 0, 0)),
                capsule((3, 4, 0), (3, 4, 0)),
                5
            ),
            (
                "coincident unequal spheres",
                capsule((2, 3, 4), (2, 3, 4), radius: 1),
                capsule((2, 3, 4), (2, 3, 4), radius: 2),
                -3
            ),
            (
                "smallest Float point delta",
                capsule((0, 0, 0), (0, 0, 0)),
                capsule((smallest, 0, 0), (smallest, 0, 0)),
                Double(smallest)
            ),
            (
                "point to segment interior",
                capsule((0, 2, 0), (0, 2, 0)),
                capsule((-1, 0, 0), (1, 0, 0)),
                2
            ),
            (
                "point to segment start",
                capsule((-2, 0, 0), (-2, 0, 0)),
                capsule((0, 0, 0), (1, 0, 0)),
                2
            ),
            (
                "point to segment end",
                capsule((3, 0, 0), (3, 0, 0)),
                capsule((0, 0, 0), (1, 0, 0)),
                2
            ),
            (
                "unequal radii",
                capsule((0, 0, 0), (0, 0, 0), radius: 1),
                capsule((3, 4, 0), (3, 4, 0), radius: 0.5),
                3.5
            ),
            (
                "zero radii",
                capsule((0, 0, 0), (0, 0, 0)),
                capsule((0, 2, 0), (0, 2, 0)),
                2
            ),
            (
                "tiny radii",
                capsule((0, 0, 0), (0, 0, 0), radius: smallest),
                capsule((smallest, 0, 0), (smallest, 0, 0), radius: smallest),
                -Double(smallest)
            )
        ]

        for (name, first, second, exact) in cases {
            assertCertifiedBoundsContain(exact, first: first, second: second, name: name)
        }
    }

    func testDirectedProductExpandsTowardPositiveExactResidual() {
        let factor = Double(1).nextUp
        let roundedProduct = factor * factor

        // The exact product lies above the rounded product. This specifically guards the receiver
        // semantics of `addingProduct`: `(-roundedProduct).addingProduct(factor, factor)` is the
        // product residual, while `factor.addingProduct(factor, -roundedProduct)` is not.
        XCTAssertEqual(
            DirectedRounding.multiplyDown(factor, factor),
            roundedProduct
        )
        XCTAssertEqual(
            DirectedRounding.multiplyUp(factor, factor),
            roundedProduct.nextUp
        )
    }

    func testDirectedProductExpandsWhenFMAResidualUnderflowsToZero() {
        let tiny = Double.leastNonzeroMagnitude

        // The exact positive product is half of the least subnormal. Both the rounded product and
        // its FMA residual are zero, so a zero residual must not be interpreted as exactness.
        XCTAssertEqual(DirectedRounding.multiplyDown(tiny, 0.5), -tiny)
        XCTAssertEqual(DirectedRounding.multiplyUp(tiny, 0.5), tiny)
    }

    func testCertifiedKernelAcceptsIntervalEnclosedEndpointsAndRadii() {
        let zero = DirectedInterval(exact: 0)
        let firstPoint = DirectedInterval3(
            x: DirectedInterval(lower: 0, upper: 0.25),
            y: zero,
            z: zero
        )
        let secondPoint = DirectedInterval3(
            x: DirectedInterval(exact: 2),
            y: zero,
            z: zero
        )
        let first = DirectedCapsule3(
            start: firstPoint,
            end: firstPoint,
            radius: DirectedInterval(lower: 0.25, upper: 0.5)
        )
        let second = DirectedCapsule3(
            start: secondPoint,
            end: secondPoint,
            radius: DirectedInterval(lower: 0.25, upper: 0.5)
        )

        let bounds = CollisionQueries.capsuleCapsuleSeparationBounds(first, second)
        assertBoundsOrderedFinite(bounds)
        XCTAssertLessThanOrEqual(bounds.lowerBound, 0.75)
        XCTAssertGreaterThanOrEqual(bounds.upperBound, 1.5)

        let exactFirst = capsule((0, 0, 0), (0, 0, 0), radius: 0.25)
        let exactSecond = capsule((2, 0, 0), (2, 0, 0), radius: 0.5)
        XCTAssertEqual(
            CollisionQueries.capsuleCapsuleSeparationBounds(exactFirst, exactSecond),
            CollisionQueries.capsuleCapsuleSeparationBounds(
                DirectedCapsule3(exact: exactFirst),
                DirectedCapsule3(exact: exactSecond)
            )
        )
    }

    func testCertifiedBoundsContainAllConstrainedRectangleActiveSets() {
        let cases: [(String, Capsule3, Capsule3, Double)] = [
            ("interior/interior", capsule((-1, 0, 0), (1, 0, 0)), capsule((0, -1, 1), (0, 1, 1)), 1),
            ("A interior/B start", capsule((-1, 0, 0), (1, 0, 0)), capsule((0, 1, 1), (0, 2, 1)), sqrt(2)),
            ("A interior/B end", capsule((-1, 0, 0), (1, 0, 0)), capsule((0, -2, 1), (0, -1, 1)), sqrt(2)),
            ("A start/B interior", capsule((0, 0, 0), (1, 0, 0)), capsule((-1, -1, 1), (-1, 1, 1)), sqrt(2)),
            ("A end/B interior", capsule((-1, 0, 0), (0, 0, 0)), capsule((1, -1, 1), (1, 1, 1)), sqrt(2)),
            ("A start/B start", capsule((0, 0, 0), (1, 0, 0)), capsule((-1, 1, 1), (-1, 2, 1)), sqrt(3)),
            ("A start/B end", capsule((0, 0, 0), (1, 0, 0)), capsule((-1, 2, 1), (-1, 1, 1)), sqrt(3)),
            ("A end/B start", capsule((-1, 0, 0), (0, 0, 0)), capsule((1, 1, 1), (1, 2, 1)), sqrt(3)),
            ("A end/B end", capsule((-1, 0, 0), (0, 0, 0)), capsule((1, 2, 1), (1, 1, 1)), sqrt(3))
        ]
        for (name, first, second, exact) in cases {
            assertCertifiedBoundsContain(exact, first: first, second: second, name: name)
        }
    }

    func testCertifiedBoundsContainParallelCollinearCrossingSkewAndNearParallelCases() {
        let cases: [(String, Capsule3, Capsule3, Double)] = [
            (
                "parallel overlap",
                capsule((0, 0, 0), (4, 0, 0)),
                capsule((1, 2, 0), (3, 2, 0)),
                2
            ),
            (
                "antiparallel overlap",
                capsule((0, 0, 0), (4, 0, 0)),
                capsule((3, 2, 0), (1, 2, 0)),
                2
            ),
            (
                "parallel disjoint",
                capsule((0, 0, 0), (1, 0, 0)),
                capsule((2, 2, 0), (3, 2, 0)),
                sqrt(5)
            ),
            (
                "collinear partial overlap",
                capsule((0, 0, 0), (3, 0, 0)),
                capsule((2, 0, 0), (5, 0, 0)),
                0
            ),
            (
                "collinear disjoint",
                capsule((0, 0, 0), (1, 0, 0)),
                capsule((2, 0, 0), (3, 0, 0)),
                1
            ),
            (
                "collinear contained",
                capsule((0, 0, 0), (5, 0, 0)),
                capsule((2, 0, 0), (3, 0, 0)),
                0
            ),
            (
                "collinear identical",
                capsule((0, 0, 0), (3, 0, 0)),
                capsule((3, 0, 0), (0, 0, 0)),
                0
            ),
            (
                "perpendicular crossing",
                capsule((-1, 0, 0), (1, 0, 0), radius: 0.2),
                capsule((0, -1, 0), (0, 1, 0), radius: 0.3),
                -Double(Float(0.2)) - Double(Float(0.3))
            ),
            (
                "known skew",
                capsule((-1, 0, 0), (1, 0, 0), radius: 0.25),
                capsule((0, -1, 2), (0, 1, 2), radius: 0.5),
                1.25
            ),
            (
                "long near parallel",
                capsule((0, 0, 0), (1_000_000, 0, 0)),
                capsule((0, 1, 0), (1_000_000, 1.1, 0)),
                1
            )
        ]
        for (name, first, second, exact) in cases {
            assertCertifiedBoundsContain(exact, first: first, second: second, name: name)
        }
    }

    func testCertifiedBoundsStayFiniteAtFloatExtremesAndContainHugeRadii() {
        let maximum = Float.greatestFiniteMagnitude
        let oppositePoints = (
            capsule((-maximum, 0, 0), (-maximum, 0, 0)),
            capsule((maximum, 0, 0), (maximum, 0, 0))
        )
        assertCertifiedBoundsContain(
            Double(maximum) * 2,
            first: oppositePoints.0,
            second: oppositePoints.1,
            name: "opposite Float extremes"
        )

        let firstRadius = maximum
        let secondRadius = maximum.nextDown
        assertCertifiedBoundsContain(
            -Double(firstRadius) - Double(secondRadius),
            first: capsule((0, 0, 0), (0, 0, 0), radius: firstRadius),
            second: capsule((0, 0, 0), (0, 0, 0), radius: secondRadius),
            name: "huge coincident radii"
        )
    }

    func testCertifiedBoundsAreBitStableUnderSwapEndpointReversalAndReplay() {
        let cases = [
            (
                capsule((-1, 0, 0), (1, 0, 0), radius: 0.25),
                capsule((0, -1, 2), (0, 1, 2), radius: 0.5)
            ),
            (
                capsule((0, 0, 0), (1_000_000, 0, 0)),
                capsule((0, 1, 0), (1_000_000, 1.1, 0))
            ),
            (
                capsule((2, 3, 4), (2, 3, 4), radius: 1),
                capsule((2, 3, 4), (2, 3, 4), radius: 2)
            ),
            (
                capsule((0, 0, 0), (0, 0, 0), radius: Float.leastNonzeroMagnitude),
                capsule((1, 0, 0), (1, 0, 0), radius: Float.greatestFiniteMagnitude)
            )
        ]
        for (first, second) in cases {
            let baseline = CollisionQueries.capsuleCapsuleSeparationBounds(first, second)
            XCTAssertEqual(
                baseline,
                CollisionQueries.capsuleCapsuleSeparationBounds(first, second)
            )
            XCTAssertEqual(
                baseline,
                CollisionQueries.capsuleCapsuleSeparationBounds(second, first)
            )
            let reversedFirst = Capsule3(start: first.end, end: first.start, radius: first.radius)!
            let reversedSecond = Capsule3(start: second.end, end: second.start, radius: second.radius)!
            XCTAssertEqual(
                baseline,
                CollisionQueries.capsuleCapsuleSeparationBounds(reversedFirst, second)
            )
            XCTAssertEqual(
                baseline,
                CollisionQueries.capsuleCapsuleSeparationBounds(first, reversedSecond)
            )
            XCTAssertEqual(
                baseline,
                CollisionQueries.capsuleCapsuleSeparationBounds(reversedFirst, reversedSecond)
            )
        }
    }

    func testCertifiedBoundsTranslationRotationPowerOfTwoScaleAndDetachedUse() async {
        let first = capsule((-1, 0, 0), (1, 0, 0), radius: 0.25)
        let second = capsule((0, -1, 2), (0, 1, 2), radius: 0.5)
        let baseline = CollisionQueries.capsuleCapsuleSeparationBounds(first, second)

        let translation = Vector3(8, -4, 2)
        let translated = CollisionQueries.capsuleCapsuleSeparationBounds(
            translatedCapsule(first, by: translation),
            translatedCapsule(second, by: translation)
        )
        assertCertifiedBoundsContain(1.25, first: translatedCapsule(first, by: translation), second: translatedCapsule(second, by: translation), name: "translated covariance")
        XCTAssertEqual(translated.lowerBound, baseline.lowerBound, accuracy: 2e-15)
        XCTAssertEqual(translated.upperBound, baseline.upperBound, accuracy: 2e-15)

        let rotated = CollisionQueries.capsuleCapsuleSeparationBounds(
            rotatedCapsule90Z(first),
            rotatedCapsule90Z(second)
        )
        assertCertifiedBoundsContain(1.25, first: rotatedCapsule90Z(first), second: rotatedCapsule90Z(second), name: "rotated covariance")
        XCTAssertEqual(rotated.lowerBound, baseline.lowerBound, accuracy: 2e-15)
        XCTAssertEqual(rotated.upperBound, baseline.upperBound, accuracy: 2e-15)

        let scale: Float = 8
        let scaled = CollisionQueries.capsuleCapsuleSeparationBounds(
            scaledCapsule(first, by: scale),
            scaledCapsule(second, by: scale)
        )
        XCTAssertEqual(scaled.lowerBound, baseline.lowerBound * Double(scale), accuracy: 1e-12)
        XCTAssertEqual(scaled.upperBound, baseline.upperBound * Double(scale), accuracy: 1e-12)
        assertBoundsOrderedFinite(scaled)

        let detached = await Task.detached {
            CollisionQueries.capsuleCapsuleSeparationBounds(first, second)
        }.value
        XCTAssertEqual(detached, baseline)
    }

    func testDetachedTaskHasNoWorldOrActorRequirement() async throws {
        let first = capsule((-1, 0, 0), (1, 0, 0), radius: 0.5)
        let second = capsule((-1, 3, 0), (1, 3, 0), radius: 0.5)
        let result = await Task.detached {
            CollisionQueries.capsuleCapsule(first, second)
        }.value
        XCTAssertEqual(result.signedSeparation, 2, accuracy: 0.000_001)
        XCTAssertEqual(result.normal, Vector3(0, 1, 0))
    }

    private func assertCertifiedBoundsContain(
        _ exactSeparation: Double,
        first: Capsule3,
        second: Capsule3,
        name: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let bounds = CollisionQueries.capsuleCapsuleSeparationBounds(first, second)
        assertBoundsOrderedFinite(bounds, name: name, file: file, line: line)
        XCTAssertLessThanOrEqual(
            bounds.lowerBound,
            exactSeparation,
            "\(name): lower bound must not exceed the analytic value",
            file: file,
            line: line
        )
        XCTAssertGreaterThanOrEqual(
            bounds.upperBound,
            exactSeparation,
            "\(name): upper bound must not fall below the analytic value",
            file: file,
            line: line
        )
    }

    private func assertBoundsOrderedFinite(
        _ bounds: CapsulePairSeparationBounds,
        name: String = "",
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertTrue(bounds.lowerBound.isFinite, "\(name): finite lower", file: file, line: line)
        XCTAssertTrue(bounds.upperBound.isFinite, "\(name): finite upper", file: file, line: line)
        XCTAssertLessThanOrEqual(bounds.lowerBound, bounds.upperBound, name, file: file, line: line)
    }

    private func assertCoreInvariants(
        first: Capsule3,
        second: Capsule3,
        name: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let result = CollisionQueries.capsuleCapsule(first, second)
        XCTAssertEqual(
            result,
            CollisionQueries.capsuleCapsule(first, second),
            "\(name): repeated call must be bit-identical",
            file: file,
            line: line
        )
        assertFiniteUnitAndProjection(result, name: name, file: file, line: line)

        let swapped = CollisionQueries.capsuleCapsule(second, first)
        XCTAssertEqual(result.signedSeparation, swapped.signedSeparation, accuracy: 0.000_01, name, file: file, line: line)
        assertVector(result.normal, -swapped.normal, name, accuracy: 0.000_01, file: file, line: line)
        assertVector(result.closestAxisPointOnFirst, swapped.closestAxisPointOnSecond, name, file: file, line: line)
        assertVector(result.closestAxisPointOnSecond, swapped.closestAxisPointOnFirst, name, file: file, line: line)
        assertVector(result.surfacePointOnFirst, swapped.surfacePointOnSecond, name, file: file, line: line)
        assertVector(result.surfacePointOnSecond, swapped.surfacePointOnFirst, name, file: file, line: line)

        let reversedFirst = Capsule3(start: first.end, end: first.start, radius: first.radius)!
        let reversedSecond = Capsule3(start: second.end, end: second.start, radius: second.radius)!
        assertEquivalentGeometryResult(
            result,
            CollisionQueries.capsuleCapsule(reversedFirst, second),
            "\(name): reverse first",
            file: file,
            line: line
        )
        assertEquivalentGeometryResult(
            result,
            CollisionQueries.capsuleCapsule(first, reversedSecond),
            "\(name): reverse second",
            file: file,
            line: line
        )
        assertEquivalentGeometryResult(
            result,
            CollisionQueries.capsuleCapsule(reversedFirst, reversedSecond),
            "\(name): reverse both",
            file: file,
            line: line
        )
    }

    private func assertEquivalentGeometryResult(
        _ lhs: CapsulePairQueryResult,
        _ rhs: CapsulePairQueryResult,
        _ message: String,
        file: StaticString,
        line: UInt
    ) {
        XCTAssertEqual(lhs.signedSeparation, rhs.signedSeparation, accuracy: 0.000_01, message, file: file, line: line)
        assertVector(lhs.normal, rhs.normal, message, file: file, line: line)
        assertVector(lhs.closestAxisPointOnFirst, rhs.closestAxisPointOnFirst, message, file: file, line: line)
        assertVector(lhs.closestAxisPointOnSecond, rhs.closestAxisPointOnSecond, message, file: file, line: line)
        assertVector(lhs.surfacePointOnFirst, rhs.surfacePointOnFirst, message, file: file, line: line)
        assertVector(lhs.surfacePointOnSecond, rhs.surfacePointOnSecond, message, file: file, line: line)
    }

    private func assertFiniteUnitAndProjection(
        _ result: CapsulePairQueryResult,
        name: String = "",
        accuracy: Float = 0.000_02,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertTrue(result.signedSeparation.isFinite, name, file: file, line: line)
        for value in [
            result.closestAxisPointOnFirst,
            result.closestAxisPointOnSecond,
            result.surfacePointOnFirst,
            result.surfacePointOnSecond,
            result.normal
        ] {
            XCTAssertTrue(value.x.isFinite && value.y.isFinite && value.z.isFinite, name, file: file, line: line)
        }
        XCTAssertEqual(result.normal.length(), 1, accuracy: 0.000_01, name, file: file, line: line)
        let projection = Vector3.dot(
            result.surfacePointOnSecond - result.surfacePointOnFirst,
            result.normal
        )
        XCTAssertEqual(projection, result.signedSeparation, accuracy: accuracy, name, file: file, line: line)
    }

    private func assertVector(
        _ actual: Vector3,
        _ expected: Vector3,
        _ message: String = "",
        accuracy: Float = 0.000_01,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, message, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, message, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, message, file: file, line: line)
    }

    private func capsule(
        _ start: (Float, Float, Float),
        _ end: (Float, Float, Float),
        radius: Float = 0
    ) -> Capsule3 {
        Capsule3(
            start: Vector3(start.0, start.1, start.2),
            end: Vector3(end.0, end.1, end.2),
            radius: radius
        )!
    }

    private func translatedCapsule(_ capsule: Capsule3, by offset: Vector3) -> Capsule3 {
        Capsule3(start: capsule.start + offset, end: capsule.end + offset, radius: capsule.radius)!
    }

    private func rotatedCapsule90Z(_ capsule: Capsule3) -> Capsule3 {
        Capsule3(start: rotate90Z(capsule.start), end: rotate90Z(capsule.end), radius: capsule.radius)!
    }

    private func rotate90Z(_ value: Vector3) -> Vector3 {
        Vector3(-value.y, value.x, value.z)
    }

    private func scaledCapsule(_ capsule: Capsule3, by scale: Float) -> Capsule3 {
        Capsule3(start: capsule.start * scale, end: capsule.end * scale, radius: capsule.radius * scale)!
    }

    private struct ReferenceCandidate {
        var first: SIMD3<Double>
        var second: SIMD3<Double>

        var distanceSquared: Double {
            let delta = second - first
            return simd_dot(delta, delta)
        }
    }

    /// Independent exhaustive reference used only by adversarial near-parallel tests. It evaluates
    /// the four endpoint projections and the unconstrained interior stationary point, then selects the
    /// strict minimum without the production query's parallel or deterministic-tie policies.
    private func referenceClosestAxisPair(
        _ first: Capsule3,
        _ second: Capsule3
    ) -> (first: Vector3, second: Vector3) {
        let firstStart = doubleVector(first.start)
        let firstEnd = doubleVector(first.end)
        let secondStart = doubleVector(second.start)
        let secondEnd = doubleVector(second.end)
        let firstAxis = firstEnd - firstStart
        let secondAxis = secondEnd - secondStart
        let firstLengthSquared = simd_dot(firstAxis, firstAxis)
        let secondLengthSquared = simd_dot(secondAxis, secondAxis)

        func projected(_ point: SIMD3<Double>, start: SIMD3<Double>, axis: SIMD3<Double>, lengthSquared: Double) -> SIMD3<Double> {
            guard lengthSquared > 0 else { return start }
            let parameter = min(1, max(0, simd_dot(point - start, axis) / lengthSquared))
            return start + axis * parameter
        }

        var candidates: [ReferenceCandidate] = [
            .init(
                first: firstStart,
                second: projected(firstStart, start: secondStart, axis: secondAxis, lengthSquared: secondLengthSquared)
            ),
            .init(
                first: firstEnd,
                second: projected(firstEnd, start: secondStart, axis: secondAxis, lengthSquared: secondLengthSquared)
            ),
            .init(
                first: projected(secondStart, start: firstStart, axis: firstAxis, lengthSquared: firstLengthSquared),
                second: secondStart
            ),
            .init(
                first: projected(secondEnd, start: firstStart, axis: firstAxis, lengthSquared: firstLengthSquared),
                second: secondEnd
            )
        ]
        if firstLengthSquared > 0, secondLengthSquared > 0 {
            let crossAxis = simd_cross(firstAxis, secondAxis)
            let determinant = simd_dot(crossAxis, crossAxis)
            if determinant > 0 {
                let axisDot = simd_dot(firstAxis, secondAxis)
                let offset = firstStart - secondStart
                let firstOffsetDot = simd_dot(firstAxis, offset)
                let secondOffsetDot = simd_dot(secondAxis, offset)
                let firstParameter = (
                    axisDot * secondOffsetDot - secondLengthSquared * firstOffsetDot
                ) / determinant
                let secondParameter = (
                    firstLengthSquared * secondOffsetDot - axisDot * firstOffsetDot
                ) / determinant
                if firstParameter >= 0, firstParameter <= 1,
                   secondParameter >= 0, secondParameter <= 1 {
                    candidates.append(.init(
                        first: firstStart + firstAxis * firstParameter,
                        second: secondStart + secondAxis * secondParameter
                    ))
                }
            }
        }
        let best = candidates.min { $0.distanceSquared < $1.distanceSquared }!
        return (vector3(best.first), vector3(best.second))
    }

    private func doubleVector(_ value: Vector3) -> SIMD3<Double> {
        SIMD3<Double>(Double(value.x), Double(value.y), Double(value.z))
    }

    private func vector3(_ value: SIMD3<Double>) -> Vector3 {
        Vector3(Float(value.x), Float(value.y), Float(value.z))
    }

    private func referenceAccuracy(_ value: Vector3) -> Float {
        let magnitude = max(abs(value.x), max(abs(value.y), abs(value.z)))
        return max(0.000_001, magnitude * Float.ulpOfOne * 4)
    }
}
