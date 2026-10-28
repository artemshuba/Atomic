import AtomicBase
import Foundation

/// Conservative Double bounds for the mathematical signed separation of two capsules.
///
/// Float capsule components are treated as exact real inputs. The lower bound never exceeds the
/// exact separation and the upper bound never falls below it. These bounds are computed independently
/// of the public Float witnesses returned by ``CollisionQueries/capsuleCapsule(_:_:)``.
public struct CapsulePairSeparationBounds: Sendable, Equatable {
    /// A conservative lower bound on axis distance minus both radii.
    public let lowerBound: Double
    /// A conservative upper bound on axis distance minus both radii.
    public let upperBound: Double

    internal init(lowerBound: Double, upperBound: Double) {
        precondition(lowerBound.isFinite && upperBound.isFinite && lowerBound <= upperBound)
        self.lowerBound = lowerBound
        self.upperBound = upperBound
    }
}

/// Internal interval enclosure of one capsule used by certified queries.
///
/// Every component interval contains the corresponding mathematical real input. It need not be a
/// realizable public `Capsule3`; in particular, endpoint-linear motion samples retain their Double
/// interpolation uncertainty here instead of first rounding the endpoints to Float.
struct DirectedCapsule3: Sendable, Equatable {
    let start: DirectedInterval3
    let end: DirectedInterval3
    let radius: DirectedInterval

    init(start: DirectedInterval3, end: DirectedInterval3, radius: DirectedInterval) {
        precondition(radius.lower >= 0)
        self.start = start
        self.end = end
        self.radius = radius
    }

    init(exact capsule: Capsule3) {
        start = DirectedInterval3(
            exactX: Double(capsule.start.x),
            y: Double(capsule.start.y),
            z: Double(capsule.start.z)
        )
        end = DirectedInterval3(
            exactX: Double(capsule.end.x),
            y: Double(capsule.end.y),
            z: Double(capsule.end.z)
        )
        radius = DirectedInterval(exact: Double(capsule.radius))
    }
}

/// The signed discrete relationship and deterministic witnesses for two capsules.
///
/// `signedSeparation` is the distance between the axis witnesses minus both radii: positive means
/// separated, zero tangent, and negative overlapping. `normal` is finite and unit length. It points
/// from the first axis witness to the second when they differ. At exact coincidence it is an arbitrary
/// deterministic direction; no temporal continuity is promised. Surface witnesses are directional
/// witnesses during overlap, not unique closest points on intersecting surfaces.
public struct CapsulePairQueryResult: Sendable, Equatable {
    /// Axis distance minus both radii; positive separated, zero tangent, negative overlapping.
    public let signedSeparation: Float
    /// Closest representative on the first capsule's axis segment.
    public let closestAxisPointOnFirst: Vector3
    /// Closest representative on the second capsule's axis segment.
    public let closestAxisPointOnSecond: Vector3
    /// First directional surface witness: `axisA + normal * radiusA`.
    public let surfacePointOnFirst: Vector3
    /// Second directional surface witness: `axisB - normal * radiusB`.
    public let surfacePointOnSecond: Vector3
    /// Finite unit direction from first to second, or the documented deterministic degenerate fallback.
    public let normal: Vector3

    /// `true` only when the two capsules have positive signed separation.
    public var isSeparated: Bool { signedSeparation > 0 }

    /// Overlap depth, or zero for tangent/separated capsules.
    public var penetrationDepth: Float { max(0, -signedSeparation) }

}

/// Stateless collision geometry queries independent of `PhysicsWorld`, stepping, and actor isolation.
public enum CollisionQueries {
    /// Returns certified signed-separation bounds for two capsules at one instant.
    ///
    /// The proof does not assume that the nominal closest-feature branch is correct. Every nominal
    /// parameter pair is merely a feasible upper witness. A supporting plane of the convex squared
    /// segment-distance function supplies a global lower bound over the complete parameter square;
    /// all arithmetic that contributes to either certificate is rounded outwards.
    public static func capsuleCapsuleSeparationBounds(
        _ first: Capsule3,
        _ second: Capsule3
    ) -> CapsulePairSeparationBounds {
        capsuleCapsuleSeparationBounds(
            DirectedCapsule3(exact: first),
            DirectedCapsule3(exact: second)
        )
    }

    /// Certified kernel for capsule endpoints and radii enclosed by directed intervals.
    ///
    /// Candidate parameters affect tightness only. Evaluating each feasible parameter through the
    /// input intervals gives an upper certificate for every enclosed geometry, while the interval
    /// supporting plane is a global lower certificate over the complete parameter square.
    static func capsuleCapsuleSeparationBounds(
        _ first: DirectedCapsule3,
        _ second: DirectedCapsule3
    ) -> CapsulePairSeparationBounds {
        var canonicalFirst = CertifiedCapsule(first)
        var canonicalSecond = CertifiedCapsule(second)
        // Both capsule order and authored endpoint order are canonical before doing any arithmetic.
        // This makes swap/reversal replay bit-identical instead of merely mathematically equivalent.
        if canonicalSecond.key < canonicalFirst.key {
            swap(&canonicalFirst, &canonicalSecond)
        }

        let firstLow = canonicalFirst.low
        let firstAxis = canonicalFirst.high - firstLow
        let secondLow = canonicalSecond.low
        let secondAxis = canonicalSecond.high - secondLow

        var bestSquaredLower = 0.0
        var bestSquaredUpper = Double.infinity
        for candidate in certifiedParameterCandidates(canonicalFirst, canonicalSecond) {
            let firstPoint = firstLow
                + firstAxis * DirectedInterval(exact: candidate.firstParameter)
            let secondPoint = secondLow
                + secondAxis * DirectedInterval(exact: candidate.secondParameter)
            let delta = firstPoint - secondPoint
            let squaredAtCandidate = delta.squaredNorm()
            let firstGradient = DirectedInterval3.dot(delta, firstAxis)
                * DirectedInterval(exact: 2)
            let secondGradient = DirectedInterval3.dot(delta, secondAxis)
                * DirectedInterval(exact: -2)
            let firstLinearMinimum = minimumLinearContribution(
                gradient: firstGradient,
                parameter: candidate.firstParameter
            )
            let secondLinearMinimum = minimumLinearContribution(
                gradient: secondGradient,
                parameter: candidate.secondParameter
            )
            let tangentLower = DirectedRounding.addDown(
                DirectedRounding.addDown(squaredAtCandidate.lower, firstLinearMinimum),
                secondLinearMinimum
            )
            bestSquaredLower = max(bestSquaredLower, max(0, tangentLower))
            bestSquaredUpper = min(bestSquaredUpper, squaredAtCandidate.upper)
        }

        // A parameter candidate is always feasible, whereas zero is always a valid squared-distance
        // lower bound. Falling back to zero on an impossible rounded ordering preserves safety rather
        // than publishing a malformed interval.
        if bestSquaredLower > bestSquaredUpper {
            bestSquaredLower = 0
        }
        precondition(bestSquaredLower.isFinite && bestSquaredUpper.isFinite)

        let axisDistanceLower = max(0, DirectedRounding.sqrtDown(bestSquaredLower))
        let axisDistanceUpper = DirectedRounding.sqrtUp(bestSquaredUpper)
        let radiusSum = canonicalFirst.radius + canonicalSecond.radius
        var signedLower = DirectedRounding.subtractDown(axisDistanceLower, radiusSum.upper)
        let signedUpper = DirectedRounding.subtractUp(axisDistanceUpper, radiusSum.lower)
        if signedLower > signedUpper {
            signedLower = DirectedRounding.subtractDown(0, radiusSum.upper)
        }
        precondition(signedLower.isFinite && signedUpper.isFinite && signedLower <= signedUpper)
        return CapsulePairSeparationBounds(lowerBound: signedLower, upperBound: signedUpper)
    }

    /// Evaluates the closest witnesses and signed separation of two capsules at one instant.
    ///
    /// The query is discrete: it performs no sweep/TOI/CCD, response, mutation, or no-penetration
    /// guarantee. Reversing either authored capsule axis does not change the geometric result. For
    /// nonidentical capsules, swapping arguments preserves separation, swaps witnesses, and negates
    /// the normal. Identical coincident values use one positive canonical fallback because a stateless
    /// function cannot negate an output when its ordered inputs are indistinguishable.
    public static func capsuleCapsule(
        _ first: Capsule3,
        _ second: Capsule3
    ) -> CapsulePairQueryResult {
        let canonicalFirst = CanonicalCapsule(first)
        let canonicalSecond = CanonicalCapsule(second)
        let candidate = closestAxisCandidate(canonicalFirst, canonicalSecond)

        // The public witness points are Float-valued. Recompute distance/normal from those exact
        // outputs so the result definition remains internally consistent after Double-to-Float
        // conversion.
        let axisPointOnFirst = candidate.pointOnFirst.vector3
        let axisPointOnSecond = candidate.pointOnSecond.vector3
        let outputFirst = Double3(axisPointOnFirst)
        let outputSecond = Double3(axisPointOnSecond)
        let delta = outputSecond - outputFirst
        let axisDistanceSquared = delta.lengthSquared
        let axisDistance = sqrt(max(0, axisDistanceSquared))
        let normalDouble = deterministicNormal(
            delta: delta,
            distanceSquared: axisDistanceSquared,
            first: canonicalFirst,
            second: canonicalSecond
        )
        let normal = normalDouble.vector3
        let signedSeparation = Float(
            axisDistance - Double(first.radius) - Double(second.radius)
        )
        let surfacePointOnFirst = axisPointOnFirst + normal * first.radius
        let surfacePointOnSecond = axisPointOnSecond - normal * second.radius

        return CapsulePairQueryResult(
            signedSeparation: signedSeparation,
            closestAxisPointOnFirst: axisPointOnFirst,
            closestAxisPointOnSecond: axisPointOnSecond,
            surfacePointOnFirst: surfacePointOnFirst,
            surfacePointOnSecond: surfacePointOnSecond,
            normal: normal
        )
    }

    // Capsule endpoints are Float values evaluated in Double. The smallest possible nonzero relative
    // angle between finite Float axes is still vastly larger than Double.leastNormalMagnitude, so this
    // scale-relative threshold classifies every representably nonparallel input through the complete
    // rectangle solve while reserving the canonical interval path for truly parallel axes.
    private static let parallelRelativeTolerance = Double.leastNormalMagnitude
    private static let candidateTieRelativeTolerance = 128 * Double.ulpOfOne

    private static func certifiedParameterCandidates(
        _ first: CertifiedCapsule,
        _ second: CertifiedCapsule
    ) -> [ParameterCandidate] {
        var candidates = [
            ParameterCandidate(firstParameter: 0, secondParameter: 0),
            ParameterCandidate(firstParameter: 0, secondParameter: 1),
            ParameterCandidate(firstParameter: 1, secondParameter: 0),
            ParameterCandidate(firstParameter: 1, secondParameter: 1),
            ParameterCandidate(firstParameter: 0.5, secondParameter: 0.5)
        ]

        if second.representativeLengthSquared > 0 {
            candidates.append(ParameterCandidate(
                firstParameter: 0,
                secondParameter: projectionParameter(first.representativeLow, on: second)
            ))
            candidates.append(ParameterCandidate(
                firstParameter: 1,
                secondParameter: projectionParameter(first.representativeHigh, on: second)
            ))
        }
        if first.representativeLengthSquared > 0 {
            candidates.append(ParameterCandidate(
                firstParameter: projectionParameter(second.representativeLow, on: first),
                secondParameter: 0
            ))
            candidates.append(ParameterCandidate(
                firstParameter: projectionParameter(second.representativeHigh, on: first),
                secondParameter: 1
            ))
        }

        if first.representativeLengthSquared > 0,
           second.representativeLengthSquared > 0 {
            let axisDot = Double3.dot(first.representativeAxis, second.representativeAxis)
            let determinant = Double3.cross(
                first.representativeAxis,
                second.representativeAxis
            ).lengthSquared
            if determinant > 0, determinant.isFinite {
                let offset = first.representativeLow - second.representativeLow
                let firstOffsetDot = Double3.dot(first.representativeAxis, offset)
                let secondOffsetDot = Double3.dot(second.representativeAxis, offset)
                let firstParameter = (
                    axisDot * secondOffsetDot
                        - second.representativeLengthSquared * firstOffsetDot
                ) / determinant
                let secondParameter = (
                    first.representativeLengthSquared * secondOffsetDot
                        - axisDot * firstOffsetDot
                ) / determinant
                if firstParameter.isFinite, secondParameter.isFinite,
                   firstParameter >= 0, firstParameter <= 1,
                   secondParameter >= 0, secondParameter <= 1 {
                    candidates.append(ParameterCandidate(
                        firstParameter: firstParameter,
                        secondParameter: secondParameter
                    ))
                }
            }
        }
        return candidates
    }

    private static func projectionParameter(
        _ point: Double3,
        on segment: CertifiedCapsule
    ) -> Double {
        clamp01(
            Double3.dot(
                point - segment.representativeLow,
                segment.representativeAxis
            ) / segment.representativeLengthSquared
        )
    }

    private static func minimumLinearContribution(
        gradient: DirectedInterval,
        parameter: Double
    ) -> Double {
        let displacement = DirectedInterval(
            lower: DirectedRounding.subtractDown(0, parameter),
            upper: DirectedRounding.subtractUp(1, parameter)
        )
        return (gradient * displacement).lower
    }

    private static func closestAxisCandidate(
        _ first: CanonicalCapsule,
        _ second: CanonicalCapsule
    ) -> AxisCandidate {
        let lengthSquaredFirst = first.lengthSquared
        let lengthSquaredSecond = second.lengthSquared

        if lengthSquaredFirst == 0, lengthSquaredSecond == 0 {
            return AxisCandidate(pointOnFirst: first.low, pointOnSecond: second.low)
        }
        if lengthSquaredFirst == 0 {
            return AxisCandidate(
                pointOnFirst: first.low,
                pointOnSecond: closestPoint(first.low, on: second)
            )
        }
        if lengthSquaredSecond == 0 {
            return AxisCandidate(
                pointOnFirst: closestPoint(second.low, on: first),
                pointOnSecond: second.low
            )
        }

        let axisDot = Double3.dot(first.axis, second.axis)
        // |u × v|² is the line determinant without the catastrophic cancellation in
        // |u|²|v|² - dot(u,v)² for long, nearly parallel segments.
        let determinant = Double3.cross(first.axis, second.axis).lengthSquared
        let lengthProduct = lengthSquaredFirst * lengthSquaredSecond
        if determinant <= lengthProduct * parallelRelativeTolerance {
            return closestParallelCandidate(first, second)
        }

        let firstStartOnSecond = AxisCandidate(
            pointOnFirst: first.low,
            pointOnSecond: closestPoint(first.low, on: second)
        )
        var selector = AxisCandidateSelector(initial: firstStartOnSecond)
        selector.consider(AxisCandidate(
            pointOnFirst: first.high,
            pointOnSecond: closestPoint(first.high, on: second)
        ))
        selector.consider(AxisCandidate(
            pointOnFirst: closestPoint(second.low, on: first),
            pointOnSecond: second.low
        ))
        selector.consider(AxisCandidate(
            pointOnFirst: closestPoint(second.high, on: first),
            pointOnSecond: second.high
        ))

        let offset = first.low - second.low
        let firstOffsetDot = Double3.dot(first.axis, offset)
        let secondOffsetDot = Double3.dot(second.axis, offset)
        let firstParameter = (
            axisDot * secondOffsetDot - lengthSquaredSecond * firstOffsetDot
        ) / determinant
        let secondParameter = (
            lengthSquaredFirst * secondOffsetDot - axisDot * firstOffsetDot
        ) / determinant
        if firstParameter >= 0, firstParameter <= 1,
           secondParameter >= 0, secondParameter <= 1 {
            selector.consider(AxisCandidate(
                pointOnFirst: first.low + first.axis * firstParameter,
                pointOnSecond: second.low + second.axis * secondParameter
            ))
        }
        return selector.best
    }

    /// Parallelism is scale-relative. For overlapping projected intervals the midpoint is a
    /// canonical representative of the non-unique closest set; offset lines retain their transverse
    /// distance because each witness is reconstructed on its own line.
    private static func closestParallelCandidate(
        _ first: CanonicalCapsule,
        _ second: CanonicalCapsule
    ) -> AxisCandidate {
        let referenceAxis: Double3
        if first.lengthSquared > second.lengthSquared {
            referenceAxis = first.axis
        } else if second.lengthSquared > first.lengthSquared {
            referenceAxis = second.axis
        } else if first.key < second.key {
            referenceAxis = first.axis
        } else {
            referenceAxis = second.axis
        }
        let unitAxis = referenceAxis / sqrt(referenceAxis.lengthSquared)
        let firstLowProjection = Double3.dot(first.low, unitAxis)
        let firstHighProjection = Double3.dot(first.high, unitAxis)
        let secondLowProjection = Double3.dot(second.low, unitAxis)
        let secondHighProjection = Double3.dot(second.high, unitAxis)
        let firstMinimum = min(firstLowProjection, firstHighProjection)
        let firstMaximum = max(firstLowProjection, firstHighProjection)
        let secondMinimum = min(secondLowProjection, secondHighProjection)
        let secondMaximum = max(secondLowProjection, secondHighProjection)
        let overlapLow = max(firstMinimum, secondMinimum)
        let overlapHigh = min(firstMaximum, secondMaximum)

        if overlapLow <= overlapHigh {
            let representative = (overlapLow + overlapHigh) * 0.5
            return AxisCandidate(
                pointOnFirst: point(on: first, atProjection: representative, axis: unitAxis),
                pointOnSecond: point(on: second, atProjection: representative, axis: unitAxis)
            )
        }

        if firstMaximum < secondMinimum {
            return AxisCandidate(
                pointOnFirst: endpoint(on: first, choosingMaximumProjectionAlong: unitAxis),
                pointOnSecond: endpoint(on: second, choosingMinimumProjectionAlong: unitAxis)
            )
        }
        return AxisCandidate(
            pointOnFirst: endpoint(on: first, choosingMinimumProjectionAlong: unitAxis),
            pointOnSecond: endpoint(on: second, choosingMaximumProjectionAlong: unitAxis)
        )
    }

    private static func closestPoint(_ point: Double3, on segment: CanonicalCapsule) -> Double3 {
        let parameter = clamp01(
            Double3.dot(point - segment.low, segment.axis) / segment.lengthSquared
        )
        return segment.low + segment.axis * parameter
    }

    private static func point(
        on segment: CanonicalCapsule,
        atProjection projection: Double,
        axis: Double3
    ) -> Double3 {
        let denominator = Double3.dot(segment.axis, axis)
        let parameter = clamp01(
            (projection - Double3.dot(segment.low, axis)) / denominator
        )
        return segment.low + segment.axis * parameter
    }

    private static func endpoint(
        on segment: CanonicalCapsule,
        choosingMinimumProjectionAlong axis: Double3
    ) -> Double3 {
        let lowProjection = Double3.dot(segment.low, axis)
        let highProjection = Double3.dot(segment.high, axis)
        if lowProjection < highProjection { return segment.low }
        if highProjection < lowProjection { return segment.high }
        return lexicographicallyLess(segment.low, segment.high) ? segment.low : segment.high
    }

    private static func endpoint(
        on segment: CanonicalCapsule,
        choosingMaximumProjectionAlong axis: Double3
    ) -> Double3 {
        let lowProjection = Double3.dot(segment.low, axis)
        let highProjection = Double3.dot(segment.high, axis)
        if lowProjection > highProjection { return segment.low }
        if highProjection > lowProjection { return segment.high }
        return lexicographicallyLess(segment.low, segment.high) ? segment.high : segment.low
    }

    private static func deterministicNormal(
        delta: Double3,
        distanceSquared: Double,
        first: CanonicalCapsule,
        second: CanonicalCapsule
    ) -> Double3 {
        // Exact equality here is deliberate and scale-independent: these are the already-rounded
        // public Float witnesses converted to Double. Every distinct finite Float pair can be safely
        // normalized in Double. Treating a representable delta as zero would both discard direction
        // and violate dot(surfaceB - surfaceA, normal) == signedSeparation.
        if distanceSquared > 0 {
            return delta / sqrt(distanceSquared)
        }

        if first.lengthSquared > 0, second.lengthSquared > 0 {
            let cross = Double3.cross(first.axis, second.axis)
            let crossLengthSquared = cross.lengthSquared
            let scale = first.lengthSquared * second.lengthSquared
            if crossLengthSquared > scale * parallelRelativeTolerance {
                return cross / sqrt(crossLengthSquared)
            }
        }

        let base: Double3
        if first.lengthSquared == 0, second.lengthSquared == 0 {
            base = Double3(1, 0, 0)
        } else {
            let chosenAxis: Double3
            if first.lengthSquared > second.lengthSquared {
                chosenAxis = first.axis
            } else if second.lengthSquared > first.lengthSquared {
                chosenAxis = second.axis
            } else if first.key < second.key {
                chosenAxis = first.axis
            } else {
                chosenAxis = second.axis
            }
            base = stablePerpendicular(to: chosenAxis)
        }

        if second.key < first.key {
            return -base
        }
        // Equal keys mean geometrically identical capsules. The positive deterministic fallback is
        // the documented unavoidable antisymmetry exception for indistinguishable ordered inputs.
        return base
    }

    private static func stablePerpendicular(to axis: Double3) -> Double3 {
        let unit = axis / sqrt(axis.lengthSquared)
        let absoluteX = abs(unit.x)
        let absoluteY = abs(unit.y)
        let absoluteZ = abs(unit.z)
        let basis: Double3
        if absoluteX <= absoluteY, absoluteX <= absoluteZ {
            basis = Double3(1, 0, 0)
        } else if absoluteY <= absoluteZ {
            basis = Double3(0, 1, 0)
        } else {
            basis = Double3(0, 0, 1)
        }
        let perpendicular = Double3.cross(unit, basis)
        return perpendicular / sqrt(perpendicular.lengthSquared)
    }

    private static func clamp01(_ value: Double) -> Double {
        min(1, max(0, value))
    }

    private static func representative(_ value: DirectedInterval3) -> Double3 {
        Double3(
            representative(value.x),
            representative(value.y),
            representative(value.z)
        )
    }

    private static func representative(_ value: DirectedInterval) -> Double {
        if value.lower == value.upper { return value.lower }
        return value.lower + (value.upper - value.lower) * 0.5
    }

    private static func lexicographicallyLess(_ lhs: Double3, _ rhs: Double3) -> Bool {
        if lhs.x != rhs.x { return lhs.x < rhs.x }
        if lhs.y != rhs.y { return lhs.y < rhs.y }
        return lhs.z < rhs.z
    }

    private static func candidatePrecedes(_ lhs: AxisCandidate, _ rhs: AxisCandidate) -> Bool {
        let lhsMidpoint = (lhs.pointOnFirst + lhs.pointOnSecond) * 0.5
        let rhsMidpoint = (rhs.pointOnFirst + rhs.pointOnSecond) * 0.5
        if lhsMidpoint != rhsMidpoint {
            return lexicographicallyLess(lhsMidpoint, rhsMidpoint)
        }

        let lhsLow: Double3
        let lhsHigh: Double3
        if lexicographicallyLess(lhs.pointOnFirst, lhs.pointOnSecond) {
            lhsLow = lhs.pointOnFirst
            lhsHigh = lhs.pointOnSecond
        } else {
            lhsLow = lhs.pointOnSecond
            lhsHigh = lhs.pointOnFirst
        }
        let rhsLow: Double3
        let rhsHigh: Double3
        if lexicographicallyLess(rhs.pointOnFirst, rhs.pointOnSecond) {
            rhsLow = rhs.pointOnFirst
            rhsHigh = rhs.pointOnSecond
        } else {
            rhsLow = rhs.pointOnSecond
            rhsHigh = rhs.pointOnFirst
        }
        if lhsLow != rhsLow { return lexicographicallyLess(lhsLow, rhsLow) }
        return lexicographicallyLess(lhsHigh, rhsHigh)
    }

    private struct AxisCandidateSelector {
        var best: AxisCandidate

        init(initial: AxisCandidate) {
            best = initial
        }

        mutating func consider(_ candidate: AxisCandidate) {
            let candidateDistance = candidate.distanceSquared
            let bestDistance = best.distanceSquared
            // Only arithmetic on the quantities being compared bounds a distance tie. Segment length
            // is intentionally absent: a kilometre-long pair must not turn centimetre-scale distance
            // differences into a lexicographic tie.
            let magnitude = max(abs(candidateDistance), abs(bestDistance))
            let tolerance = magnitude * CollisionQueries.candidateTieRelativeTolerance
            if candidateDistance < bestDistance - tolerance {
                best = candidate
            } else if abs(candidateDistance - bestDistance) <= tolerance,
                      CollisionQueries.candidatePrecedes(candidate, best) {
                best = candidate
            }
        }
    }

    private struct AxisCandidate {
        let pointOnFirst: Double3
        let pointOnSecond: Double3

        var distanceSquared: Double {
            (pointOnSecond - pointOnFirst).lengthSquared
        }
    }

    private struct ParameterCandidate {
        let firstParameter: Double
        let secondParameter: Double
    }

    private struct CertifiedCapsule {
        let low: DirectedInterval3
        let high: DirectedInterval3
        let representativeLow: Double3
        let representativeHigh: Double3
        let representativeAxis: Double3
        let representativeLengthSquared: Double
        let radius: DirectedInterval
        let key: CertifiedGeometryKey

        init(_ capsule: DirectedCapsule3) {
            let startKey = DirectedVectorKey(capsule.start)
            let endKey = DirectedVectorKey(capsule.end)
            if endKey < startKey {
                low = capsule.end
                high = capsule.start
            } else {
                low = capsule.start
                high = capsule.end
            }
            representativeLow = CollisionQueries.representative(low)
            representativeHigh = CollisionQueries.representative(high)
            representativeAxis = representativeHigh - representativeLow
            representativeLengthSquared = representativeAxis.lengthSquared
            radius = capsule.radius
            key = CertifiedGeometryKey(
                low: DirectedVectorKey(low),
                high: DirectedVectorKey(high),
                radius: radius
            )
        }
    }

    private struct DirectedVectorKey: Equatable, Comparable {
        let value: DirectedInterval3

        init(_ value: DirectedInterval3) {
            self.value = value
        }

        static func < (lhs: DirectedVectorKey, rhs: DirectedVectorKey) -> Bool {
            let left = lhs.value
            let right = rhs.value
            for (first, second) in [
                (left.x, right.x),
                (left.y, right.y),
                (left.z, right.z)
            ] {
                if first.lower != second.lower { return first.lower < second.lower }
                if first.upper != second.upper { return first.upper < second.upper }
            }
            return false
        }
    }

    private struct CertifiedGeometryKey: Equatable, Comparable {
        let low: DirectedVectorKey
        let high: DirectedVectorKey
        let radius: DirectedInterval

        static func < (lhs: CertifiedGeometryKey, rhs: CertifiedGeometryKey) -> Bool {
            if lhs.low != rhs.low { return lhs.low < rhs.low }
            if lhs.high != rhs.high { return lhs.high < rhs.high }
            if lhs.radius.lower != rhs.radius.lower {
                return lhs.radius.lower < rhs.radius.lower
            }
            return lhs.radius.upper < rhs.radius.upper
        }
    }

    private struct CanonicalCapsule {
        let low: Double3
        let high: Double3
        let axis: Double3
        let lengthSquared: Double
        let key: GeometryKey

        init(_ capsule: Capsule3) {
            let authoredStart = Double3(capsule.start)
            let authoredEnd = Double3(capsule.end)
            if CollisionQueries.lexicographicallyLess(authoredEnd, authoredStart) {
                low = authoredEnd
                high = authoredStart
            } else {
                low = authoredStart
                high = authoredEnd
            }
            axis = high - low
            lengthSquared = axis.lengthSquared
            key = GeometryKey(low: low, high: high, radius: Double(capsule.radius))
        }
    }

    private struct GeometryKey: Equatable, Comparable {
        let low: Double3
        let high: Double3
        let radius: Double

        static func < (lhs: GeometryKey, rhs: GeometryKey) -> Bool {
            if lhs.low != rhs.low {
                return CollisionQueries.lexicographicallyLess(lhs.low, rhs.low)
            }
            if lhs.high != rhs.high {
                return CollisionQueries.lexicographicallyLess(lhs.high, rhs.high)
            }
            return lhs.radius < rhs.radius
        }
    }

    private struct Double3: Equatable {
        let x: Double
        let y: Double
        let z: Double

        init(_ x: Double, _ y: Double, _ z: Double) {
            self.x = x
            self.y = y
            self.z = z
        }

        init(_ value: Vector3) {
            self.init(Double(value.x), Double(value.y), Double(value.z))
        }

        var vector3: Vector3 { Vector3(Float(x), Float(y), Float(z)) }
        var lengthSquared: Double { Self.dot(self, self) }

        static prefix func - (value: Double3) -> Double3 {
            Double3(-value.x, -value.y, -value.z)
        }

        static func + (lhs: Double3, rhs: Double3) -> Double3 {
            Double3(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z)
        }

        static func - (lhs: Double3, rhs: Double3) -> Double3 {
            Double3(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z)
        }

        static func * (lhs: Double3, rhs: Double) -> Double3 {
            Double3(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs)
        }

        static func / (lhs: Double3, rhs: Double) -> Double3 {
            Double3(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs)
        }

        static func dot(_ lhs: Double3, _ rhs: Double3) -> Double {
            lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z
        }

        static func cross(_ lhs: Double3, _ rhs: Double3) -> Double3 {
            Double3(
                lhs.y * rhs.z - lhs.z * rhs.y,
                lhs.z * rhs.x - lhs.x * rhs.z,
                lhs.x * rhs.y - lhs.y * rhs.x
            )
        }
    }
}
