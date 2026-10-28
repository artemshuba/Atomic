import Foundation

/// The exact sign of an orientation determinant.
public enum ExactPredicateSign: Int8, Sendable, Equatable {
    case negative = -1
    case zero = 0
    case positive = 1
}

/// The path which established an exact predicate sign.
public enum ExactPredicateResolution: Sendable, Equatable {
    /// A conservative roundoff bound proved the sign of the fast determinant.
    case fastFilter
    /// The fast determinant was inside its conservative bound, so an exact expansion was used.
    case exactFallback
}

/// Identifies an exact predicate when reporting an internal arithmetic invariant failure.
public enum ExactFloatPredicateKind: String, Sendable, Equatable {
    case orient2D
    case orient3D
}

/// Auditable evidence for one exact orientation result.
///
/// `fastDeterminant` and `fastUncertaintyBound` are always finite. They are diagnostic evidence,
/// not a tolerance: `.fastFilter` means the determinant was strictly outside the bound, while
/// `.exactFallback` means its sign was established by exact expansion arithmetic.
public struct ExactPredicateEvidence: Sendable, Equatable {
    public let sign: ExactPredicateSign
    public let resolution: ExactPredicateResolution
    public let fastDeterminant: Double
    public let fastUncertaintyBound: Double

    public var fastFilterWasUncertain: Bool { resolution == .exactFallback }

    init(
        sign: ExactPredicateSign,
        resolution: ExactPredicateResolution,
        fastDeterminant: Double,
        fastUncertaintyBound: Double
    ) {
        self.sign = sign
        self.resolution = resolution
        self.fastDeterminant = fastDeterminant
        self.fastUncertaintyBound = fastUncertaintyBound
    }
}

/// Typed failures from exact Float predicates.
public enum ExactFloatPredicateError: LocalizedError, Sendable, Equatable {
    case nonFiniteCoordinate(pointIndex: Int, componentIndex: Int)
    case arithmeticInvariantFailure(predicate: ExactFloatPredicateKind)

    public var errorDescription: String? {
        switch self {
        case let .nonFiniteCoordinate(pointIndex, componentIndex):
            return "Predicate point \(pointIndex) has a nonfinite component \(componentIndex)"
        case .arithmeticInvariantFailure(let predicate):
            return "Exact arithmetic invariant failed while evaluating \(predicate.rawValue)"
        }
    }
}

/// Deterministic exact-sign orientation predicates for finite binary32 coordinates.
///
/// Each predicate first evaluates a Double determinant with a conservative roundoff filter. An
/// uncertain filter result falls back to a floating-point expansion of the absolute-coordinate
/// homogeneous determinant. The fallback never forms a rounded coordinate difference, so finite
/// Float extremes and subnormal tails retain their exact binary32 meaning.
public enum ExactFloatPredicates {
    public static func orient2D(
        _ first: SIMD2<Float>,
        _ second: SIMD2<Float>,
        _ third: SIMD2<Float>
    ) throws -> ExactPredicateEvidence {
        try validate([first, second, third])

        let ax = Double(first.x)
        let ay = Double(first.y)
        let bx = Double(second.x)
        let by = Double(second.y)
        let cx = Double(third.x)
        let cy = Double(third.y)

        let acx = ax - cx
        let bcx = bx - cx
        let acy = ay - cy
        let bcy = by - cy
        let left = acx * bcy
        let right = acy * bcx
        let determinant = left - right
        let permanent = abs(left) + abs(right)
        let uncertaintyBound = orient2DErrorBoundA * permanent

        guard determinant.isFinite, uncertaintyBound.isFinite else {
            throw ExactFloatPredicateError.arithmeticInvariantFailure(predicate: .orient2D)
        }
        if determinant > uncertaintyBound || -determinant > uncertaintyBound {
            return ExactPredicateEvidence(
                sign: sign(of: determinant),
                resolution: .fastFilter,
                fastDeterminant: determinant,
                fastUncertaintyBound: uncertaintyBound
            )
        }

        let exact = exactOrient2D(ax, ay, bx, by, cx, cy)
        guard exact.allSatisfy(\.isFinite) else {
            throw ExactFloatPredicateError.arithmeticInvariantFailure(predicate: .orient2D)
        }
        return ExactPredicateEvidence(
            sign: Expansion.sign(of: exact),
            resolution: .exactFallback,
            fastDeterminant: determinant,
            fastUncertaintyBound: uncertaintyBound
        )
    }

    public static func orient3D(
        _ first: SIMD3<Float>,
        _ second: SIMD3<Float>,
        _ third: SIMD3<Float>,
        _ fourth: SIMD3<Float>
    ) throws -> ExactPredicateEvidence {
        try validate([first, second, third, fourth])

        let ax = Double(first.x)
        let ay = Double(first.y)
        let az = Double(first.z)
        let bx = Double(second.x)
        let by = Double(second.y)
        let bz = Double(second.z)
        let cx = Double(third.x)
        let cy = Double(third.y)
        let cz = Double(third.z)
        let dx = Double(fourth.x)
        let dy = Double(fourth.y)
        let dz = Double(fourth.z)

        let adx = ax - dx
        let bdx = bx - dx
        let cdx = cx - dx
        let ady = ay - dy
        let bdy = by - dy
        let cdy = cy - dy
        let adz = az - dz
        let bdz = bz - dz
        let cdz = cz - dz

        let bdxcdy = bdx * cdy
        let cdxbdy = cdx * bdy
        let cdxady = cdx * ady
        let adxcdy = adx * cdy
        let adxbdy = adx * bdy
        let bdxady = bdx * ady
        let firstTerm = adz * (bdxcdy - cdxbdy)
        let secondTerm = bdz * (cdxady - adxcdy)
        let thirdTerm = cdz * (adxbdy - bdxady)
        let determinant = (firstTerm + secondTerm) + thirdTerm
        let permanent = (abs(bdxcdy) + abs(cdxbdy)) * abs(adz)
            + (abs(cdxady) + abs(adxcdy)) * abs(bdz)
            + (abs(adxbdy) + abs(bdxady)) * abs(cdz)
        let uncertaintyBound = orient3DErrorBoundA * permanent

        guard determinant.isFinite, uncertaintyBound.isFinite else {
            throw ExactFloatPredicateError.arithmeticInvariantFailure(predicate: .orient3D)
        }
        if determinant > uncertaintyBound || -determinant > uncertaintyBound {
            return ExactPredicateEvidence(
                sign: sign(of: determinant),
                resolution: .fastFilter,
                fastDeterminant: determinant,
                fastUncertaintyBound: uncertaintyBound
            )
        }

        let exact = exactOrient3D(
            SIMD3<Double>(ax, ay, az),
            SIMD3<Double>(bx, by, bz),
            SIMD3<Double>(cx, cy, cz),
            SIMD3<Double>(dx, dy, dz)
        )
        guard exact.allSatisfy(\.isFinite) else {
            throw ExactFloatPredicateError.arithmeticInvariantFailure(predicate: .orient3D)
        }
        return ExactPredicateEvidence(
            sign: Expansion.sign(of: exact),
            resolution: .exactFallback,
            fastDeterminant: determinant,
            fastUncertaintyBound: uncertaintyBound
        )
    }

    // The adaptive error bounds below and the splitter-based expansion primitives are adapted from
    // Jonathan Richard Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust
    // Geometric Predicates" and its public-domain robust-predicates source code:
    // https://www.cs.cmu.edu/~quake/robust.html
    private static let unitRoundoff = 0x1.0p-53
    private static let orient2DErrorBoundA = (3 + 16 * unitRoundoff) * unitRoundoff
    private static let orient3DErrorBoundA = (7 + 56 * unitRoundoff) * unitRoundoff

    private static func validate(_ points: [SIMD2<Float>]) throws {
        for (pointIndex, point) in points.enumerated() {
            for componentIndex in 0..<2 where !point[componentIndex].isFinite {
                throw ExactFloatPredicateError.nonFiniteCoordinate(
                    pointIndex: pointIndex,
                    componentIndex: componentIndex
                )
            }
        }
    }

    private static func validate(_ points: [SIMD3<Float>]) throws {
        for (pointIndex, point) in points.enumerated() {
            for componentIndex in 0..<3 where !point[componentIndex].isFinite {
                throw ExactFloatPredicateError.nonFiniteCoordinate(
                    pointIndex: pointIndex,
                    componentIndex: componentIndex
                )
            }
        }
    }

    private static func sign(of value: Double) -> ExactPredicateSign {
        if value > 0 { return .positive }
        if value < 0 { return .negative }
        return .zero
    }

    private static func exactOrient2D(
        _ ax: Double,
        _ ay: Double,
        _ bx: Double,
        _ by: Double,
        _ cx: Double,
        _ cy: Double
    ) -> [Double] {
        var determinant: [Double] = []
        determinant = Expansion.add(determinant, Expansion.product(ax, by))
        determinant = Expansion.add(determinant, Expansion.product(ay, cx))
        determinant = Expansion.add(determinant, Expansion.product(bx, cy))
        determinant = Expansion.subtract(determinant, Expansion.product(ay, bx))
        determinant = Expansion.subtract(determinant, Expansion.product(ax, cy))
        determinant = Expansion.subtract(determinant, Expansion.product(by, cx))
        return determinant
    }

    private static func exactOrient3D(
        _ first: SIMD3<Double>,
        _ second: SIMD3<Double>,
        _ third: SIMD3<Double>,
        _ fourth: SIMD3<Double>
    ) -> [Double] {
        var determinant: [Double] = []
        determinant = Expansion.subtract(
            determinant,
            exactDeterminant3(second, third, fourth)
        )
        determinant = Expansion.add(
            determinant,
            exactDeterminant3(first, third, fourth)
        )
        determinant = Expansion.subtract(
            determinant,
            exactDeterminant3(first, second, fourth)
        )
        determinant = Expansion.add(
            determinant,
            exactDeterminant3(first, second, third)
        )
        return determinant
    }

    private static func exactDeterminant3(
        _ first: SIMD3<Double>,
        _ second: SIMD3<Double>,
        _ third: SIMD3<Double>
    ) -> [Double] {
        var determinant: [Double] = []
        determinant = Expansion.add(
            determinant,
            Expansion.product(first.x, second.y, third.z)
        )
        determinant = Expansion.add(
            determinant,
            Expansion.product(first.y, second.z, third.x)
        )
        determinant = Expansion.add(
            determinant,
            Expansion.product(first.z, second.x, third.y)
        )
        determinant = Expansion.subtract(
            determinant,
            Expansion.product(first.z, second.y, third.x)
        )
        determinant = Expansion.subtract(
            determinant,
            Expansion.product(first.y, second.x, third.z)
        )
        determinant = Expansion.subtract(
            determinant,
            Expansion.product(first.x, second.z, third.y)
        )
        return determinant
    }
}

/// Small exact expansion primitives adapted from Shewchuk's public-domain robust-predicates code.
/// Every caller stays within Double's finite exponent range for finite binary32 inputs; the public
/// predicate checks that invariant before returning evidence.
private enum Expansion {
    private static let splitter = 134_217_729.0

    static func product(_ first: Double, _ second: Double) -> [Double] {
        let (value, error) = twoProduct(first, second)
        return expansion(error: error, value: value)
    }

    static func product(_ first: Double, _ second: Double, _ third: Double) -> [Double] {
        multiply(product(first, second), by: third)
    }

    static func add(_ first: [Double], _ second: [Double]) -> [Double] {
        var result = first
        for component in second {
            result = grow(result, by: component)
        }
        return result
    }

    static func subtract(_ first: [Double], _ second: [Double]) -> [Double] {
        var result = first
        for component in second {
            result = grow(result, by: -component)
        }
        return result
    }

    static func sign(of expansion: [Double]) -> ExactPredicateSign {
        for component in expansion.reversed() {
            if component > 0 { return .positive }
            if component < 0 { return .negative }
        }
        return .zero
    }

    private static func multiply(_ expansion: [Double], by scalar: Double) -> [Double] {
        var result: [Double] = []
        for component in expansion {
            let (value, error) = twoProduct(component, scalar)
            result = grow(result, by: error)
            result = grow(result, by: value)
        }
        return result
    }

    private static func grow(_ expansion: [Double], by scalar: Double) -> [Double] {
        var result: [Double] = []
        result.reserveCapacity(expansion.count + 1)
        var accumulator = scalar
        for component in expansion {
            let (sum, error) = twoSum(accumulator, component)
            if error != 0 { result.append(error) }
            accumulator = sum
        }
        if accumulator != 0 || result.isEmpty { result.append(accumulator) }
        return result
    }

    private static func expansion(error: Double, value: Double) -> [Double] {
        if error != 0 { return [error, value] }
        if value != 0 { return [value] }
        return []
    }

    private static func twoSum(_ first: Double, _ second: Double) -> (Double, Double) {
        let value = first + second
        let secondVirtual = value - first
        let firstVirtual = value - secondVirtual
        let secondRoundoff = second - secondVirtual
        let firstRoundoff = first - firstVirtual
        return (value, firstRoundoff + secondRoundoff)
    }

    private static func twoProduct(_ first: Double, _ second: Double) -> (Double, Double) {
        let value = first * second
        let (firstHigh, firstLow) = split(first)
        let (secondHigh, secondLow) = split(second)
        let firstError = value - firstHigh * secondHigh
        let secondError = firstError - firstLow * secondHigh
        let thirdError = secondError - firstHigh * secondLow
        let error = firstLow * secondLow - thirdError
        return (value, error)
    }

    private static func split(_ value: Double) -> (Double, Double) {
        let product = splitter * value
        let large = product - value
        let high = product - large
        return (high, value - high)
    }
}
