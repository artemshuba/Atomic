import AtomicBase

/// One capsule whose authored endpoints move linearly over normalized time `0...1`.
///
/// `initial.start` always maps to `final.start`, and likewise for `end`. The axis may therefore
/// rotate, stretch, shrink, or become a point. This is endpoint-linear motion, not a quaternion
/// rigid-body sweep. The radius is fixed for the complete interval.
public struct CapsuleLinearMotion: Sendable, Equatable {
    public let initial: Capsule3
    public let final: Capsule3

    /// Creates endpoint-linear motion, or returns `nil` when the radius changes.
    ///
    /// `Capsule3` already guarantees finite endpoints and a finite nonnegative radius. Radius
    /// equality is exact so that the swept-distance Lipschitz proof never silently ignores radial
    /// motion.
    public init?(initial: Capsule3, final: Capsule3) {
        guard initial.radius == final.radius else { return nil }
        self.initial = initial
        self.final = final
    }

    /// Samples the endpoint-linear path as a diagnostic public Float `Capsule3`.
    ///
    /// Certified swept decisions use ``certifiedCapsule(at:)`` instead. This Float sample exists for
    /// witnesses and display only; each interpolated component is clamped to the convex range of its
    /// authored endpoints so rounding cannot manufacture an infinity outside that range.
    internal func capsule(at normalizedTime: Double) -> Capsule3? {
        guard normalizedTime.isFinite,
              normalizedTime >= 0,
              normalizedTime <= 1 else {
            return nil
        }
        if normalizedTime == 0 { return initial }
        if normalizedTime == 1 { return final }

        let start = Self.interpolate(
            from: initial.start,
            to: final.start,
            at: normalizedTime
        )
        let end = Self.interpolate(
            from: initial.end,
            to: final.end,
            at: normalizedTime
        )
        return Capsule3(start: start, end: end, radius: initial.radius)
    }

    /// Encloses the mathematical Double endpoint-linear capsule before any Float witness sampling.
    ///
    /// Exact endpoint paths avoid needless interval width. Interior samples evaluate the documented
    /// `(1-t)*initial + t*final` expression with outward rounding at every operation.
    internal func certifiedCapsule(at normalizedTime: Double) -> DirectedCapsule3? {
        guard normalizedTime.isFinite,
              normalizedTime >= 0,
              normalizedTime <= 1 else {
            return nil
        }
        if normalizedTime == 0 { return DirectedCapsule3(exact: initial) }
        if normalizedTime == 1 { return DirectedCapsule3(exact: final) }

        let time = DirectedInterval(exact: normalizedTime)
        let initialWeight = DirectedInterval(exact: 1) - time
        return DirectedCapsule3(
            start: Self.certifiedInterpolate(
                from: initial.start,
                to: final.start,
                initialWeight: initialWeight,
                time: time
            ),
            end: Self.certifiedInterpolate(
                from: initial.end,
                to: final.end,
                initialWeight: initialWeight,
                time: time
            ),
            radius: DirectedInterval(exact: Double(initial.radius))
        )
    }

    private static func interpolate(
        from initial: Vector3,
        to final: Vector3,
        at time: Double
    ) -> Vector3 {
        let initialWeight = 1 - time
        return Vector3(
            interpolatedFloat(
                from: initial.x,
                to: final.x,
                initialWeight: initialWeight,
                time: time
            ),
            interpolatedFloat(
                from: initial.y,
                to: final.y,
                initialWeight: initialWeight,
                time: time
            ),
            interpolatedFloat(
                from: initial.z,
                to: final.z,
                initialWeight: initialWeight,
                time: time
            )
        )
    }

    private static func interpolatedFloat(
        from initial: Float,
        to final: Float,
        initialWeight: Double,
        time: Double
    ) -> Float {
        let initialDouble = Double(initial)
        let finalDouble = Double(final)
        let value = initialWeight * initialDouble + time * finalDouble
        let clamped = min(max(initialDouble, finalDouble), max(min(initialDouble, finalDouble), value))
        return Float(clamped)
    }

    private static func certifiedInterpolate(
        from initial: Vector3,
        to final: Vector3,
        initialWeight: DirectedInterval,
        time: DirectedInterval
    ) -> DirectedInterval3 {
        let initialVector = DirectedInterval3(
            exactX: Double(initial.x),
            y: Double(initial.y),
            z: Double(initial.z)
        )
        let finalVector = DirectedInterval3(
            exactX: Double(final.x),
            y: Double(final.y),
            z: Double(final.z)
        )
        return initialVector * initialWeight + finalVector * time
    }
}

/// Budgets and contact tolerance for one swept capsule-pair query.
///
/// Separation samples are internally certified against the mathematical Double endpoint-linear path;
/// callers do not supply a numerical uncertainty estimate.
public struct SweptCapsuleQuerySettings: Sendable, Equatable {
    public let contactTolerance: Float
    public let timeTolerance: Double
    public let maxAdvancementIterations: Int
    public let maxSubdivisionDepth: Int
    public let maxIntervalEvaluations: Int

    public init?(
        contactTolerance: Float = 0,
        timeTolerance: Double = 1e-5,
        maxAdvancementIterations: Int = 64,
        maxSubdivisionDepth: Int = 32,
        maxIntervalEvaluations: Int = 4_096
    ) {
        guard contactTolerance.isFinite,
              contactTolerance >= 0,
              timeTolerance.isFinite,
              timeTolerance > 0,
              timeTolerance <= 1,
              maxAdvancementIterations > 0,
              maxSubdivisionDepth > 0,
              maxIntervalEvaluations > 0 else {
            return nil
        }

        self.contactTolerance = contactTolerance
        self.timeTolerance = timeTolerance
        self.maxAdvancementIterations = maxAdvancementIterations
        self.maxSubdivisionDepth = maxSubdivisionDepth
        self.maxIntervalEvaluations = maxIntervalEvaluations
    }
}

/// One discrete distance sample on an endpoint-linear capsule path.
public struct SweptCapsuleContactSample: Sendable, Equatable {
    public let normalizedTime: Double
    /// Authoritative certified separation interval for the mathematical motion sample.
    public let separationBounds: CapsulePairSeparationBounds
    /// Diagnostic Float witnesses; never used to classify contact or safety.
    public let query: CapsulePairQueryResult
}

/// A conservative earliest-contact bracket rather than an exact scalar TOI claim.
///
/// Evidence writers should persist the settings, especially `contactTolerance`, alongside this
/// payload so that the bracket remains independently auditable.
public struct SweptCapsuleHit: Sendable, Equatable {
    public let timeBracket: ClosedRange<Double>
    public let contactSample: SweptCapsuleContactSample
    public let evaluations: Int
    public let lipschitzBound: Double
}

/// Proof that this one capsule pair stays outside the contact band over `0...1`.
///
/// It says nothing about omitted pairs, broadphase completeness, meshes, garments, or later frames.
public struct SweptCapsuleNoHitCertificate: Sendable, Equatable {
    public let normalizedTimeRange: ClosedRange<Double>
    public let minimumSeparationLowerBound: Double
    public let contactTolerance: Float
    public let evaluations: Int
    public let lipschitzBound: Double
}

/// Why the query deliberately refused to manufacture a hit/no-hit answer.
public enum SweptCapsuleInconclusiveReason: Sendable, Equatable {
    case advancementIterationLimit
    case subdivisionDepthLimit
    case intervalEvaluationLimit
    case ambiguousGrazing
    case distanceUncertainty
    case nonFiniteComputation
}

/// Diagnostic evidence retained when the swept query cannot certify an answer.
public struct SweptCapsuleInconclusive: Sendable, Equatable {
    public let reason: SweptCapsuleInconclusiveReason
    public let unresolvedTimeRange: ClosedRange<Double>
    public let earliestKnownContact: SweptCapsuleContactSample?
    public let closestSample: SweptCapsuleContactSample
    public let evaluations: Int
    public let lipschitzBound: Double
}

/// Certified or explicitly inconclusive outcome for one pair over one normalized interval.
public enum SweptCapsulePairResult: Sendable, Equatable {
    case initialOverlap(SweptCapsuleContactSample)
    case initialContact(SweptCapsuleContactSample)
    case hit(SweptCapsuleHit)
    case noHit(SweptCapsuleNoHitCertificate)
    case inconclusive(SweptCapsuleInconclusive)
}
