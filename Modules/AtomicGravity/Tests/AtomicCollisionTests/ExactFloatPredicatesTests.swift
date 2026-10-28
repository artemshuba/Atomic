import AtomicCollision
import Foundation
import XCTest

final class ExactFloatPredicatesTests: XCTestCase {
    func testBasicSignsAndResolutionEvidence() throws {
        let counterclockwise = try ExactFloatPredicates.orient2D(
            SIMD2<Float>(0, 0),
            SIMD2<Float>(1, 0),
            SIMD2<Float>(0, 1)
        )
        XCTAssertEqual(counterclockwise.sign, .positive)
        XCTAssertEqual(counterclockwise.resolution, .fastFilter)
        XCTAssertFalse(counterclockwise.fastFilterWasUncertain)
        XCTAssertEqual(counterclockwise.fastDeterminant, 1)

        let clockwise = try ExactFloatPredicates.orient2D(
            SIMD2<Float>(0, 0),
            SIMD2<Float>(0, 1),
            SIMD2<Float>(1, 0)
        )
        XCTAssertEqual(clockwise.sign, .negative)
        XCTAssertEqual(clockwise.resolution, .fastFilter)

        let collinear = try ExactFloatPredicates.orient2D(
            SIMD2<Float>(-2, -2),
            SIMD2<Float>(0, 0),
            SIMD2<Float>(3, 3)
        )
        XCTAssertEqual(collinear.sign, .zero)
        XCTAssertEqual(collinear.resolution, .exactFallback)
        XCTAssertTrue(collinear.fastFilterWasUncertain)

        let first = SIMD3<Float>(0, 0, 0)
        let second = SIMD3<Float>(1, 0, 0)
        let third = SIMD3<Float>(0, 1, 0)
        let fourth = SIMD3<Float>(0, 0, 1)
        let tetrahedron = try ExactFloatPredicates.orient3D(first, second, third, fourth)
        XCTAssertEqual(tetrahedron.sign, .negative)
        XCTAssertEqual(tetrahedron.resolution, .fastFilter)
        try assertOrient3DMatchesOracle(second, first, third, fourth, context: "swapped tetrahedron")
    }

    func testNonfiniteCoordinatesProducePointAndComponentSpecificErrors() {
        assertPredicateError(
            .nonFiniteCoordinate(pointIndex: 1, componentIndex: 0)
        ) {
            try ExactFloatPredicates.orient2D(
                .zero,
                SIMD2<Float>(.nan, 0),
                .zero
            )
        }
        assertPredicateError(
            .nonFiniteCoordinate(pointIndex: 2, componentIndex: 1)
        ) {
            try ExactFloatPredicates.orient2D(
                .zero,
                .zero,
                SIMD2<Float>(0, .infinity)
            )
        }
        assertPredicateError(
            .nonFiniteCoordinate(pointIndex: 3, componentIndex: 2)
        ) {
            try ExactFloatPredicates.orient3D(
                .zero,
                .zero,
                .zero,
                SIMD3<Float>(0, 0, -.infinity)
            )
        }
    }

    func testMaximumVersusSubnormalLostTailsUseExactFallback() throws {
        let maximum = Float.greatestFiniteMagnitude
        let subnormal = Float.leastNonzeroMagnitude

        let first2D = SIMD2<Float>(0, subnormal)
        let second2D = SIMD2<Float>(subnormal, 0)
        let third2D = SIMD2<Float>(-maximum, -maximum)
        XCTAssertEqual(naiveOrient2D(first2D, second2D, third2D), 0)
        let exact2D = try ExactFloatPredicates.orient2D(first2D, second2D, third2D)
        XCTAssertEqual(exact2D.sign, .negative)
        XCTAssertEqual(exact2D.resolution, .exactFallback)
        XCTAssertEqual(exact2D.fastDeterminant, 0)
        XCTAssertTrue(exact2D.fastFilterWasUncertain)
        XCTAssertEqual(
            try ExactFloatPredicates.orient2D(first2D, second2D, third2D),
            exact2D
        )
        XCTAssertEqual(
            try ExactFloatPredicates.orient2D(second2D, first2D, third2D).sign,
            .positive
        )
        try assertOrient2DMatchesOracle(first2D, second2D, third2D, context: "2D lost tail")

        let first3D = SIMD3<Float>(0, subnormal, 0)
        let second3D = SIMD3<Float>(subnormal, 0, 0)
        let third3D = SIMD3<Float>(0, 0, subnormal)
        let fourth3D = SIMD3<Float>(-maximum, -maximum, -maximum)
        XCTAssertEqual(naiveOrient3D(first3D, second3D, third3D, fourth3D), 0)
        let exact3D = try ExactFloatPredicates.orient3D(first3D, second3D, third3D, fourth3D)
        XCTAssertEqual(exact3D.sign, .negative)
        XCTAssertEqual(exact3D.resolution, .exactFallback)
        XCTAssertTrue(exact3D.fastFilterWasUncertain)
        XCTAssertEqual(
            try ExactFloatPredicates.orient3D(first3D, second3D, third3D, fourth3D),
            exact3D
        )
        XCTAssertEqual(
            try ExactFloatPredicates.orient3D(second3D, first3D, third3D, fourth3D).sign,
            .positive
        )
        try assertOrient3DMatchesOracle(
            first3D,
            second3D,
            third3D,
            fourth3D,
            context: "3D lost tail"
        )
    }

    func testAuditCancellationFixturesUseExactFallback() throws {
        let height = Float(bitPattern: UInt32(227) << 23) // Exactly 2^100.
        let first2D = SIMD2<Float>(0, 1)
        let second2D = SIMD2<Float>(1, 0)
        let third2D = SIMD2<Float>(-height, -height)
        XCTAssertEqual(naiveOrient2D(first2D, second2D, third2D), 0)
        let exact2D = try ExactFloatPredicates.orient2D(first2D, second2D, third2D)
        XCTAssertEqual(exact2D.sign, .negative)
        XCTAssertEqual(exact2D.resolution, .exactFallback)
        XCTAssertEqual(exact2D.fastDeterminant, 0)
        try assertOrient2DMatchesOracle(
            first2D,
            second2D,
            third2D,
            context: "2^100 cancellation audit"
        )

        let first3D = SIMD3<Float>(1_000_000, 999_999, 123_457)
        let second3D = SIMD3<Float>(1_000_001, 1_000_000, 1_000_321)
        let third3D = SIMD3<Float>(2_000_001, 1_999_999, 1_123_779)
        let fourth3D = SIMD3<Float>(0, 0, 0)
        let exact3D = try ExactFloatPredicates.orient3D(first3D, second3D, third3D, fourth3D)
        XCTAssertEqual(exact3D.sign, .positive)
        XCTAssertEqual(exact3D.resolution, .exactFallback)
        XCTAssertEqual(exact3D.fastDeterminant, 1)
        try assertOrient3DMatchesOracle(
            first3D,
            second3D,
            third3D,
            fourth3D,
            context: "unit orient3D cancellation audit"
        )
    }

    func testFixedLimbOracleMultiplicationPropagatesEveryCarry() {
        let maximum = UInt64.max
        let oneWord = OracleInteger.auditProductWords([maximum], [maximum])
        XCTAssertFalse(oneWord.overflowed)
        XCTAssertEqual(Array(oneWord.limbs.prefix(3)), [1, maximum - 1, 0])

        let twoWords = OracleInteger.auditProductWords(
            [maximum, maximum],
            [maximum, maximum]
        )
        XCTAssertFalse(twoWords.overflowed)
        XCTAssertEqual(
            Array(twoWords.limbs.prefix(5)),
            [1, 0, maximum - 1, maximum, 0]
        )

        let threeWords = OracleInteger.auditProductWords(
            [maximum, maximum, maximum],
            [maximum, maximum, maximum]
        )
        XCTAssertFalse(threeWords.overflowed)
        XCTAssertEqual(
            Array(threeWords.limbs.prefix(7)),
            [1, 0, 0, maximum - 1, maximum, maximum, 0]
        )

        let capacityEdge = OracleInteger.auditProductWords(
            Array(repeating: 0, count: 13) + [maximum],
            [2]
        )
        XCTAssertTrue(capacityEdge.overflowed)
    }

    func testSignedZerosSubnormalsAndAdjacentULPsRetainExactSigns() throws {
        let negativeZero = Float(bitPattern: 0x8000_0000)
        let subnormal = Float.leastNonzeroMagnitude
        let maximum = Float.greatestFiniteMagnitude

        let signedZero2D = try ExactFloatPredicates.orient2D(
            SIMD2<Float>(negativeZero, 0),
            SIMD2<Float>(0, negativeZero),
            SIMD2<Float>(negativeZero, negativeZero)
        )
        XCTAssertEqual(signedZero2D.sign, .zero)
        XCTAssertEqual(signedZero2D.resolution, .exactFallback)

        try assertOrient2DMatchesOracle(
            SIMD2<Float>(0, 0),
            SIMD2<Float>(subnormal, 0),
            SIMD2<Float>(0, subnormal),
            context: "least-subnormal triangle"
        )
        try assertOrient3DMatchesOracle(
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(subnormal, 0, 0),
            SIMD3<Float>(0, subnormal, 0),
            SIMD3<Float>(0, 0, subnormal),
            context: "least-subnormal tetrahedron"
        )
        try assertOrient2DMatchesOracle(
            SIMD2<Float>(maximum, maximum),
            SIMD2<Float>(-maximum, maximum),
            SIMD2<Float>(-maximum, -maximum),
            context: "finite-extreme triangle"
        )
        try assertOrient3DMatchesOracle(
            SIMD3<Float>(maximum, maximum, maximum),
            SIMD3<Float>(-maximum, -maximum, maximum),
            SIMD3<Float>(-maximum, maximum, -maximum),
            SIMD3<Float>(maximum, -maximum, -maximum),
            context: "finite-extreme tetrahedron"
        )

        let one = Float(1)
        try assertOrient2DMatchesOracle(
            SIMD2<Float>(0, 0),
            SIMD2<Float>(one, one),
            SIMD2<Float>(one.nextUp, one),
            context: "one-ULP 2D separation"
        )
        try assertOrient3DMatchesOracle(
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(one, one, one),
            SIMD3<Float>(one.nextUp, one, one),
            SIMD3<Float>(one, one.nextUp, one.nextDown),
            context: "adjacent-ULP 3D separation"
        )
    }

    func testIntegerGridMatchesIndependentFixedLimbOracleIn2D() throws {
        let coordinates: [Float] = [-1, 0, 1]
        var points: [SIMD2<Float>] = []
        for x in coordinates {
            for y in coordinates {
                points.append(SIMD2<Float>(x, y))
            }
        }

        for first in points {
            for second in points {
                for third in points {
                    try assertOrient2DMatchesOracle(
                        first,
                        second,
                        third,
                        context: "2D grid \(first), \(second), \(third)"
                    )
                }
            }
        }
    }

    func testIntegerGridMatchesIndependentFixedLimbOracleIn3D() throws {
        let coordinates: [Float] = [-1, 1]
        var points: [SIMD3<Float>] = []
        for x in coordinates {
            for y in coordinates {
                for z in coordinates {
                    points.append(SIMD3<Float>(x, y, z))
                }
            }
        }

        for first in points {
            for second in points {
                for third in points {
                    for fourth in points {
                        try assertOrient3DMatchesOracle(
                            first,
                            second,
                            third,
                            fourth,
                            context: "3D grid \(first), \(second), \(third), \(fourth)"
                        )
                    }
                }
            }
        }
    }

    func testSeededExponentFuzzMatchesIndependentFixedLimbOracle() throws {
        var fallbackCount = 0
        for seed in UInt64(1)...UInt64(16) {
            var generator = ExponentGenerator(state: seed)
            for iteration in 0..<512 {
                let first2D = SIMD2<Float>(generator.nextFloat(), generator.nextFloat())
                let second2D = SIMD2<Float>(generator.nextFloat(), generator.nextFloat())
                let generatedThird2D = SIMD2<Float>(generator.nextFloat(), generator.nextFloat())
                let third2D = iteration.isMultiple(of: 29) ? first2D : generatedThird2D
                let evidence2D = try assertOrient2DMatchesOracle(
                    first2D,
                    second2D,
                    third2D,
                    context: "2D seed \(seed), iteration \(iteration)"
                )
                if evidence2D.resolution == .exactFallback { fallbackCount += 1 }

                let first3D = SIMD3<Float>(
                    generator.nextFloat(),
                    generator.nextFloat(),
                    generator.nextFloat()
                )
                let second3D = SIMD3<Float>(
                    generator.nextFloat(),
                    generator.nextFloat(),
                    generator.nextFloat()
                )
                let third3D = SIMD3<Float>(
                    generator.nextFloat(),
                    generator.nextFloat(),
                    generator.nextFloat()
                )
                let generatedFourth3D = SIMD3<Float>(
                    generator.nextFloat(),
                    generator.nextFloat(),
                    generator.nextFloat()
                )
                let fourth3D = iteration.isMultiple(of: 31) ? first3D : generatedFourth3D
                let evidence3D = try assertOrient3DMatchesOracle(
                    first3D,
                    second3D,
                    third3D,
                    fourth3D,
                    context: "3D seed \(seed), iteration \(iteration)"
                )
                if evidence3D.resolution == .exactFallback { fallbackCount += 1 }
            }
        }
        XCTAssertEqual(fallbackCount, 1_224)
    }

    func testPublicEvidenceCanCrossDetachedTaskBoundary() async throws {
        let evidence = try await Task.detached {
            try ExactFloatPredicates.orient3D(
                SIMD3<Float>(0, 0, 0),
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(0, 1, 0),
                SIMD3<Float>(0, 0, 1)
            )
        }.value
        XCTAssertEqual(evidence.sign, .negative)
        XCTAssertEqual(evidence.resolution, .fastFilter)
    }

    @discardableResult
    private func assertOrient2DMatchesOracle(
        _ first: SIMD2<Float>,
        _ second: SIMD2<Float>,
        _ third: SIMD2<Float>,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws -> ExactPredicateEvidence {
        let oracle = oracleOrient2D(first, second, third)
        XCTAssertFalse(oracle.overflowed, "oracle overflow: \(context)", file: file, line: line)
        let evidence = try ExactFloatPredicates.orient2D(first, second, third)
        XCTAssertEqual(evidence.sign, oracle.sign, context, file: file, line: line)
        assertEvidenceInvariants(evidence, context: context, file: file, line: line)
        return evidence
    }

    @discardableResult
    private func assertOrient3DMatchesOracle(
        _ first: SIMD3<Float>,
        _ second: SIMD3<Float>,
        _ third: SIMD3<Float>,
        _ fourth: SIMD3<Float>,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws -> ExactPredicateEvidence {
        let oracle = oracleOrient3D(first, second, third, fourth)
        XCTAssertFalse(oracle.overflowed, "oracle overflow: \(context)", file: file, line: line)
        let evidence = try ExactFloatPredicates.orient3D(first, second, third, fourth)
        XCTAssertEqual(evidence.sign, oracle.sign, context, file: file, line: line)
        assertEvidenceInvariants(evidence, context: context, file: file, line: line)
        return evidence
    }

    private func assertEvidenceInvariants(
        _ evidence: ExactPredicateEvidence,
        context: String,
        file: StaticString,
        line: UInt
    ) {
        XCTAssertTrue(evidence.fastDeterminant.isFinite, context, file: file, line: line)
        XCTAssertTrue(evidence.fastUncertaintyBound.isFinite, context, file: file, line: line)
        XCTAssertGreaterThanOrEqual(
            evidence.fastUncertaintyBound,
            0,
            context,
            file: file,
            line: line
        )
        switch evidence.resolution {
        case .fastFilter:
            XCTAssertFalse(evidence.fastFilterWasUncertain, context, file: file, line: line)
            XCTAssertGreaterThan(
                abs(evidence.fastDeterminant),
                evidence.fastUncertaintyBound,
                context,
                file: file,
                line: line
            )
            let fastSign: ExactPredicateSign = evidence.fastDeterminant > 0 ? .positive : .negative
            XCTAssertEqual(evidence.sign, fastSign, context, file: file, line: line)
        case .exactFallback:
            XCTAssertTrue(evidence.fastFilterWasUncertain, context, file: file, line: line)
            XCTAssertLessThanOrEqual(
                abs(evidence.fastDeterminant),
                evidence.fastUncertaintyBound,
                context,
                file: file,
                line: line
            )
        }
    }

    private func assertPredicateError(
        _ expected: ExactFloatPredicateError,
        file: StaticString = #filePath,
        line: UInt = #line,
        operation: () throws -> ExactPredicateEvidence
    ) {
        XCTAssertThrowsError(try operation(), file: file, line: line) { error in
            XCTAssertEqual(error as? ExactFloatPredicateError, expected, file: file, line: line)
        }
    }

    private func naiveOrient2D(
        _ first: SIMD2<Float>,
        _ second: SIMD2<Float>,
        _ third: SIMD2<Float>
    ) -> Double {
        let acx = Double(first.x) - Double(third.x)
        let acy = Double(first.y) - Double(third.y)
        let bcx = Double(second.x) - Double(third.x)
        let bcy = Double(second.y) - Double(third.y)
        return acx * bcy - acy * bcx
    }

    private func naiveOrient3D(
        _ first: SIMD3<Float>,
        _ second: SIMD3<Float>,
        _ third: SIMD3<Float>,
        _ fourth: SIMD3<Float>
    ) -> Double {
        let adx = Double(first.x) - Double(fourth.x)
        let ady = Double(first.y) - Double(fourth.y)
        let adz = Double(first.z) - Double(fourth.z)
        let bdx = Double(second.x) - Double(fourth.x)
        let bdy = Double(second.y) - Double(fourth.y)
        let bdz = Double(second.z) - Double(fourth.z)
        let cdx = Double(third.x) - Double(fourth.x)
        let cdy = Double(third.y) - Double(fourth.y)
        let cdz = Double(third.z) - Double(fourth.z)
        return adz * (bdx * cdy - cdx * bdy)
            + bdz * (cdx * ady - adx * cdy)
            + cdz * (adx * bdy - bdx * ady)
    }
}

private struct OraclePredicateResult {
    let sign: ExactPredicateSign
    let overflowed: Bool
}

private func oracleOrient2D(
    _ first: SIMD2<Float>,
    _ second: SIMD2<Float>,
    _ third: SIMD2<Float>
) -> OraclePredicateResult {
    let ax = OracleInteger(first.x)
    let ay = OracleInteger(first.y)
    let bx = OracleInteger(second.x)
    let by = OracleInteger(second.y)
    let cx = OracleInteger(third.x)
    let cy = OracleInteger(third.y)
    let determinant = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
    return OraclePredicateResult(sign: determinant.exactSign, overflowed: determinant.overflowed)
}

private func oracleOrient3D(
    _ first: SIMD3<Float>,
    _ second: SIMD3<Float>,
    _ third: SIMD3<Float>,
    _ fourth: SIMD3<Float>
) -> OraclePredicateResult {
    let adx = OracleInteger(first.x) - OracleInteger(fourth.x)
    let ady = OracleInteger(first.y) - OracleInteger(fourth.y)
    let adz = OracleInteger(first.z) - OracleInteger(fourth.z)
    let bdx = OracleInteger(second.x) - OracleInteger(fourth.x)
    let bdy = OracleInteger(second.y) - OracleInteger(fourth.y)
    let bdz = OracleInteger(second.z) - OracleInteger(fourth.z)
    let cdx = OracleInteger(third.x) - OracleInteger(fourth.x)
    let cdy = OracleInteger(third.y) - OracleInteger(fourth.y)
    let cdz = OracleInteger(third.z) - OracleInteger(fourth.z)
    let determinant = adz * (bdx * cdy - cdx * bdy)
        + bdz * (cdx * ady - adx * cdy)
        + cdz * (adx * bdy - bdx * ady)
    return OraclePredicateResult(sign: determinant.exactSign, overflowed: determinant.overflowed)
}

/// Independent test-only integer oracle. A finite Float is decoded as one signed integer in units
/// of 2^-149. Fourteen UInt64 limbs cover the complete binary32 orient3D determinant range.
private struct OracleInteger {
    private static let limbCount = 14

    private var signum: Int
    private var limbs: [UInt64]
    private(set) var overflowed: Bool

    var exactSign: ExactPredicateSign {
        if signum > 0 { return .positive }
        if signum < 0 { return .negative }
        return .zero
    }

    init(_ value: Float) {
        let bits = value.bitPattern
        let exponent = Int((bits >> 23) & 0xff)
        let fraction = bits & 0x007f_ffff
        let significand: UInt64
        let shift: Int
        if exponent == 0 {
            significand = UInt64(fraction)
            shift = 0
        } else {
            significand = UInt64(0x0080_0000 | fraction)
            shift = exponent - 1
        }

        var storage = Array(repeating: UInt64(0), count: Self.limbCount)
        if significand != 0 {
            let word = shift / 64
            let bit = shift % 64
            storage[word] = significand << bit
            if bit != 0 {
                storage[word + 1] = significand >> (64 - bit)
            }
        }
        signum = significand == 0 ? 0 : ((bits & 0x8000_0000) == 0 ? 1 : -1)
        limbs = storage
        overflowed = exponent == 0xff
    }

    private init(signum: Int, limbs: [UInt64], overflowed: Bool) {
        self.signum = limbs.allSatisfy { $0 == 0 } ? 0 : signum
        self.limbs = limbs
        self.overflowed = overflowed
    }

    static func auditProductWords(
        _ first: [UInt64],
        _ second: [UInt64]
    ) -> (limbs: [UInt64], overflowed: Bool) {
        multiplyMagnitudes(padded(first), padded(second))
    }

    static prefix func - (value: Self) -> Self {
        Self(signum: -value.signum, limbs: value.limbs, overflowed: value.overflowed)
    }

    static func + (first: Self, second: Self) -> Self {
        let inheritedOverflow = first.overflowed || second.overflowed
        if first.signum == 0 {
            return Self(
                signum: second.signum,
                limbs: second.limbs,
                overflowed: inheritedOverflow
            )
        }
        if second.signum == 0 {
            return Self(
                signum: first.signum,
                limbs: first.limbs,
                overflowed: inheritedOverflow
            )
        }
        if first.signum == second.signum {
            let sum = addMagnitudes(first.limbs, second.limbs)
            return Self(
                signum: first.signum,
                limbs: sum.limbs,
                overflowed: inheritedOverflow || sum.overflowed
            )
        }

        switch compareMagnitudes(first.limbs, second.limbs) {
        case 0:
            return Self(
                signum: 0,
                limbs: Array(repeating: 0, count: limbCount),
                overflowed: inheritedOverflow
            )
        case let order where order > 0:
            return Self(
                signum: first.signum,
                limbs: subtractMagnitudes(first.limbs, second.limbs),
                overflowed: inheritedOverflow
            )
        default:
            return Self(
                signum: second.signum,
                limbs: subtractMagnitudes(second.limbs, first.limbs),
                overflowed: inheritedOverflow
            )
        }
    }

    static func - (first: Self, second: Self) -> Self {
        first + (-second)
    }

    static func * (first: Self, second: Self) -> Self {
        if first.signum == 0 || second.signum == 0 {
            return Self(
                signum: 0,
                limbs: Array(repeating: 0, count: limbCount),
                overflowed: first.overflowed || second.overflowed
            )
        }
        let product = multiplyMagnitudes(first.limbs, second.limbs)
        return Self(
            signum: first.signum * second.signum,
            limbs: product.limbs,
            overflowed: first.overflowed || second.overflowed || product.overflowed
        )
    }

    private static func compareMagnitudes(_ first: [UInt64], _ second: [UInt64]) -> Int {
        for index in stride(from: limbCount - 1, through: 0, by: -1) {
            if first[index] < second[index] { return -1 }
            if first[index] > second[index] { return 1 }
        }
        return 0
    }

    private static func addMagnitudes(
        _ first: [UInt64],
        _ second: [UInt64]
    ) -> (limbs: [UInt64], overflowed: Bool) {
        var result = Array(repeating: UInt64(0), count: limbCount)
        var carry = false
        for index in 0..<limbCount {
            let (partial, firstOverflow) = first[index].addingReportingOverflow(second[index])
            let (value, secondOverflow) = partial.addingReportingOverflow(carry ? 1 : 0)
            result[index] = value
            carry = firstOverflow || secondOverflow
        }
        return (result, carry)
    }

    private static func subtractMagnitudes(
        _ larger: [UInt64],
        _ smaller: [UInt64]
    ) -> [UInt64] {
        var result = Array(repeating: UInt64(0), count: limbCount)
        var borrow = false
        for index in 0..<limbCount {
            let (partial, firstBorrow) = larger[index].subtractingReportingOverflow(smaller[index])
            let (value, secondBorrow) = partial.subtractingReportingOverflow(borrow ? 1 : 0)
            result[index] = value
            borrow = firstBorrow || secondBorrow
        }
        return result
    }

    private static func multiplyMagnitudes(
        _ first: [UInt64],
        _ second: [UInt64]
    ) -> (limbs: [UInt64], overflowed: Bool) {
        var result = Array(repeating: UInt64(0), count: limbCount)
        var overflowed = false
        for firstIndex in 0..<limbCount where first[firstIndex] != 0 {
            for secondIndex in 0..<limbCount where second[secondIndex] != 0 {
                let resultIndex = firstIndex + secondIndex
                let product = first[firstIndex].multipliedFullWidth(by: second[secondIndex])
                overflowed = addWord(product.low, at: resultIndex, to: &result)
                    || overflowed
                overflowed = addWord(product.high, at: resultIndex + 1, to: &result)
                    || overflowed
            }
        }
        return (result, overflowed)
    }

    private static func addWord(
        _ word: UInt64,
        at initialIndex: Int,
        to limbs: inout [UInt64]
    ) -> Bool {
        var carry = word
        var index = initialIndex
        while carry != 0, index < limbCount {
            let (sum, overflow) = limbs[index].addingReportingOverflow(carry)
            limbs[index] = sum
            carry = overflow ? 1 : 0
            index += 1
        }
        return carry != 0
    }

    private static func padded(_ words: [UInt64]) -> [UInt64] {
        if words.count >= limbCount { return Array(words.prefix(limbCount)) }
        return words + Array(repeating: 0, count: limbCount - words.count)
    }
}

private struct ExponentGenerator {
    var state: UInt64

    mutating func nextFloat() -> Float {
        let sign = next() & 1 == 0 ? UInt32(0) : UInt32(0x8000_0000)
        let exponent = UInt32(next() % 255)
        var fraction = UInt32(truncatingIfNeeded: next()) & 0x007f_ffff
        if exponent == 0, next() & 7 == 0 { fraction = 0 }
        return Float(bitPattern: sign | (exponent << 23) | fraction)
    }

    private mutating func next() -> UInt64 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return state
    }
}
