import AtomicBase
import Foundation

extension CollisionQueries {
    /// Conservatively evaluates one endpoint-linear capsule pair over normalized time `0...1`.
    ///
    /// The query is pure and independent of `PhysicsWorld`. Every sample carries intrinsic certified
    /// separation bounds for the mathematical endpoint-linear path. Budget exhaustion and unresolved
    /// grazing return `.inconclusive`; neither is converted into a no-hit claim.
    public static func sweptCapsuleCapsule(
        _ first: CapsuleLinearMotion,
        _ second: CapsuleLinearMotion,
        settings: SweptCapsuleQuerySettings
    ) -> SweptCapsulePairResult {
        var solver = SweptCapsulePairSolver(first: first, second: second, settings: settings)
        return solver.solve()
    }
}

private struct SweptCapsulePairSolver {
    private let first: CapsuleLinearMotion
    private let second: CapsuleLinearMotion
    private let settings: SweptCapsuleQuerySettings
    private let contactTolerance: Double
    private let lipschitzBound: Double

    private var cache: [Double: SweptCapsuleContactSample] = [:]
    private var evaluations = 0
    private var closestSample: SweptCapsuleContactSample?
    private var earliestKnownContact: SweptCapsuleContactSample?

    init(
        first: CapsuleLinearMotion,
        second: CapsuleLinearMotion,
        settings: SweptCapsuleQuerySettings
    ) {
        self.first = first
        self.second = second
        self.settings = settings
        contactTolerance = Double(settings.contactTolerance)
        lipschitzBound = Self.relativeSpeedUpperBound(first: first, second: second)
    }

    mutating func solve() -> SweptCapsulePairResult {
        let initialFetch = fetchSample(at: 0)
        let initial: SweptCapsuleContactSample
        switch initialFetch {
        case let .sample(sample):
            initial = sample
        case let .nonFinite(sample):
            return inconclusive(
                reason: .nonFiniteComputation,
                range: 0...1,
                fallback: sample
            )
        case .evaluationLimit:
            preconditionFailure("Validated settings always permit the initial evaluation")
        }

        guard lipschitzBound.isFinite else {
            return inconclusive(
                reason: .nonFiniteComputation,
                range: 0...1,
                fallback: initial
            )
        }
        let initialBounds = initial.separationBounds

        if initialBounds.upperBound < 0 {
            return .initialOverlap(initial)
        }
        if initialBounds.upperBound <= contactTolerance {
            return .initialContact(initial)
        }
        guard initialBounds.lowerBound > contactTolerance else {
            return inconclusive(
                reason: .distanceUncertainty,
                range: 0...1,
                fallback: initial
            )
        }

        if lipschitzBound == 0 {
            return makeNoHit(
                minimumLowerBound: initialBounds.lowerBound,
                fallback: initial
            )
        }

        if let advancementResult = advanceForEarlyNoHit(
            from: initial,
            initialLowerBound: initialBounds.lowerBound
        ) {
            return advancementResult
        }

        return subdivideCompleteInterval(fallback: initial)
    }

    /// Conservative advancement is an acceleration/proof pass. Hit brackets are intentionally built
    /// by the chronological subdivision below, so returned brackets remain independent of arbitrary
    /// advancement step locations.
    private mutating func advanceForEarlyNoHit(
        from initial: SweptCapsuleContactSample,
        initialLowerBound: Double
    ) -> SweptCapsulePairResult? {
        var current = initial
        var currentLowerBound = initialLowerBound
        var certifiedPrefixMinimum = Double.infinity

        for iteration in 0..<settings.maxAdvancementIterations {
            let remaining = Rounding.positiveDifferenceUp(1, current.normalizedTime)
            let suffixLowerBound = Rounding.subtractDown(
                currentLowerBound,
                Rounding.multiplyUp(lipschitzBound, remaining)
            )
            guard suffixLowerBound.isFinite else {
                return inconclusive(
                    reason: .nonFiniteComputation,
                    range: current.normalizedTime...1,
                    fallback: current
                )
            }
            if suffixLowerBound > contactTolerance {
                let minimum = min(certifiedPrefixMinimum, suffixLowerBound)
                return makeNoHit(
                    minimumLowerBound: minimum,
                    fallback: current
                )
            }

            let margin = Rounding.subtractDown(currentLowerBound, contactTolerance)
            guard margin > 0, margin.isFinite else { return nil }
            var step = Rounding.divideDown(margin, lipschitzBound)
            step = Rounding.multiplyDown(step, 0.5)
            guard step.isFinite, step > settings.timeTolerance else { return nil }

            let nextTime = min(1, Rounding.addDown(current.normalizedTime, step))
            guard nextTime > current.normalizedTime else { return nil }
            let coveredWidth = Rounding.positiveDifferenceUp(
                nextTime,
                current.normalizedTime
            )
            let coveredLowerBound = Rounding.subtractDown(
                currentLowerBound,
                Rounding.multiplyUp(lipschitzBound, coveredWidth)
            )
            guard coveredLowerBound > contactTolerance else { return nil }
            certifiedPrefixMinimum = min(certifiedPrefixMinimum, coveredLowerBound)

            switch fetchSample(at: nextTime) {
            case .evaluationLimit:
                return inconclusive(
                    reason: .intervalEvaluationLimit,
                    range: current.normalizedTime...1,
                    fallback: current
                )
            case let .nonFinite(sample):
                return inconclusive(
                    reason: .nonFiniteComputation,
                    range: current.normalizedTime...1,
                    fallback: sample
                )
            case let .sample(sample):
                let bounds = sample.separationBounds
                if bounds.upperBound <= contactTolerance {
                    rememberContact(sample)
                    return nil
                }
                guard bounds.lowerBound > contactTolerance else { return nil }
                current = sample
                currentLowerBound = bounds.lowerBound
            }

            if nextTime == 1 {
                return makeNoHit(
                    minimumLowerBound: min(certifiedPrefixMinimum, currentLowerBound),
                    fallback: current
                )
            }

            if iteration == settings.maxAdvancementIterations - 1 {
                return inconclusive(
                    reason: .advancementIterationLimit,
                    range: current.normalizedTime...1,
                    fallback: current
                )
            }
        }
        return nil
    }

    private mutating func subdivideCompleteInterval(
        fallback: SweptCapsuleContactSample
    ) -> SweptCapsulePairResult {
        var stack = [TimeInterval(lower: 0, upper: 1, depth: 0)]
        var certifiedMinimum = Double.infinity
        var earliestUnresolved: TimeInterval?

        while let interval = stack.popLast() {
            if let unresolved = earliestUnresolved,
               Rounding.positiveDifferenceUp(interval.lower, unresolved.lower)
                   > settings.timeTolerance {
                return inconclusive(
                    reason: .ambiguousGrazing,
                    range: unresolved.range,
                    fallback: fallback
                )
            }
            let width = Rounding.positiveDifferenceUp(interval.upper, interval.lower)
            guard width.isFinite, width > 0 else {
                return inconclusive(
                    reason: .distanceUncertainty,
                    range: interval.range,
                    fallback: fallback
                )
            }
            let midpoint = interval.lower + (interval.upper - interval.lower) * 0.5
            guard midpoint > interval.lower, midpoint < interval.upper else {
                return inconclusive(
                    reason: .distanceUncertainty,
                    range: interval.range,
                    fallback: fallback
                )
            }

            var samples: [SweptCapsuleContactSample] = []
            for time in [interval.lower, midpoint, interval.upper] {
                switch fetchSample(at: time) {
                case .evaluationLimit:
                    return inconclusive(
                        reason: .intervalEvaluationLimit,
                        range: interval.range,
                        fallback: fallback
                    )
                case let .nonFinite(sample):
                    return inconclusive(
                        reason: .nonFiniteComputation,
                        range: interval.range,
                        fallback: sample
                    )
                case let .sample(sample):
                    samples.append(sample)
                }
            }

            var intervalLowerBound = -Double.infinity
            var contactInInterval: SweptCapsuleContactSample?
            for sample in samples {
                let bounds = sample.separationBounds
                if bounds.upperBound <= contactTolerance {
                    rememberContact(sample)
                    if contactInInterval == nil
                        || sample.normalizedTime < contactInInterval!.normalizedTime {
                        contactInInterval = sample
                    }
                }
                let timeRadius = max(
                    Rounding.positiveDifferenceUp(sample.normalizedTime, interval.lower),
                    Rounding.positiveDifferenceUp(interval.upper, sample.normalizedTime)
                )
                let candidate = Rounding.subtractDown(
                    bounds.lowerBound,
                    Rounding.multiplyUp(lipschitzBound, timeRadius)
                )
                intervalLowerBound = max(intervalLowerBound, candidate)
            }

            let knownContactInInterval = contactInInterval ?? knownContact(inside: interval)
            if let unresolved = earliestUnresolved,
               let laterContact = earliestKnownContact,
               laterContact.normalizedTime >= unresolved.lower,
               Rounding.positiveDifferenceUp(
                   laterContact.normalizedTime,
                   unresolved.lower
               ) <= settings.timeTolerance {
                // Chronological traversal has certified every earlier interval. The unresolved leaf
                // and this later certified-contact sample therefore form an honest transition bracket.
                return .hit(SweptCapsuleHit(
                    timeBracket: unresolved.lower...laterContact.normalizedTime,
                    contactSample: laterContact,
                    evaluations: evaluations,
                    lipschitzBound: lipschitzBound
                ))
            }
            if intervalLowerBound > contactTolerance, knownContactInInterval == nil {
                certifiedMinimum = min(certifiedMinimum, intervalLowerBound)
                continue
            }

            if earliestUnresolved == nil,
               let knownContactInInterval,
               knownContactInInterval.normalizedTime == interval.upper,
               interval.upper < 1 {
                // A dyadic contact sample belongs to both adjacent children. Returning only the
                // left child makes an isolated tangency choose the pre-contact side in both forward
                // and reversed time. Refine until the two-child bracket fits the tolerance, then
                // return their symmetric union. Everything before `interval.lower` is already safe.
                let rawWidth = Rounding.positiveDifferenceUp(
                    interval.upper,
                    interval.lower
                )
                let symmetricUpper = Rounding.addUp(interval.upper, rawWidth)
                let symmetricWidth = Rounding.positiveDifferenceUp(
                    symmetricUpper,
                    interval.lower
                )
                if symmetricUpper <= 1,
                   symmetricWidth <= settings.timeTolerance {
                    return .hit(SweptCapsuleHit(
                        timeBracket: interval.lower...symmetricUpper,
                        contactSample: knownContactInInterval,
                        evaluations: evaluations,
                        lipschitzBound: lipschitzBound
                    ))
                }
            } else if earliestUnresolved == nil,
                      width <= settings.timeTolerance,
                      let knownContactInInterval {
                return .hit(SweptCapsuleHit(
                    timeBracket: interval.range,
                    contactSample: knownContactInInterval,
                    evaluations: evaluations,
                    lipschitzBound: lipschitzBound
                ))
            }

            if width <= settings.timeTolerance, knownContactInInterval == nil {
                if let laterContact = earliestKnownContact,
                   laterContact.normalizedTime > interval.upper {
                    let combinedWidth = Rounding.positiveDifferenceUp(
                        laterContact.normalizedTime,
                        interval.lower
                    )
                    if combinedWidth <= settings.timeTolerance {
                        return .hit(SweptCapsuleHit(
                            timeBracket: interval.lower...laterContact.normalizedTime,
                            contactSample: laterContact,
                            evaluations: evaluations,
                            lipschitzBound: lipschitzBound
                        ))
                    }
                }
                if earliestUnresolved == nil {
                    earliestUnresolved = interval
                }
                continue
            }

            guard interval.depth < settings.maxSubdivisionDepth else {
                return inconclusive(
                    reason: .subdivisionDepthLimit,
                    range: interval.range,
                    fallback: fallback
                )
            }

            let nextDepth = interval.depth + 1
            // LIFO order is right then left so every earlier interval is resolved first.
            stack.append(TimeInterval(lower: midpoint, upper: interval.upper, depth: nextDepth))
            stack.append(TimeInterval(lower: interval.lower, upper: midpoint, depth: nextDepth))
        }

        if let unresolved = earliestUnresolved {
            return inconclusive(
                reason: .ambiguousGrazing,
                range: unresolved.range,
                fallback: fallback
            )
        }

        guard certifiedMinimum.isFinite,
              certifiedMinimum > contactTolerance else {
            return inconclusive(
                reason: .distanceUncertainty,
                range: 0...1,
                fallback: fallback
            )
        }
        return makeNoHit(
            minimumLowerBound: certifiedMinimum,
            fallback: fallback
        )
    }

    private mutating func fetchSample(at time: Double) -> SampleFetch {
        if let cached = cache[time] { return finiteFetch(for: cached) }
        guard evaluations < settings.maxIntervalEvaluations else {
            return .evaluationLimit
        }
        // Build the authoritative Double-path enclosures before creating diagnostic Float witnesses.
        guard let certifiedFirst = first.certifiedCapsule(at: time),
              let certifiedSecond = second.certifiedCapsule(at: time),
              let firstCapsule = first.capsule(at: time),
              let secondCapsule = second.capsule(at: time) else {
            return .nonFinite(closestSample ?? diagnosticFallback(at: time))
        }
        evaluations += 1
        let separationBounds = CollisionQueries.capsuleCapsuleSeparationBounds(
            certifiedFirst,
            certifiedSecond
        )
        let query = CollisionQueries.capsuleCapsule(firstCapsule, secondCapsule)
        let sample = SweptCapsuleContactSample(
            normalizedTime: time,
            separationBounds: separationBounds,
            query: query
        )
        cache[time] = sample
        rememberClosest(sample)
        return finiteFetch(for: sample)
    }

    private func finiteFetch(for sample: SweptCapsuleContactSample) -> SampleFetch {
        let bounds = sample.separationBounds
        let finite = sample.normalizedTime.isFinite
            && bounds.lowerBound.isFinite
            && bounds.upperBound.isFinite
            && bounds.lowerBound <= bounds.upperBound
        return finite ? .sample(sample) : .nonFinite(sample)
    }

    private mutating func rememberClosest(_ sample: SweptCapsuleContactSample) {
        guard let current = closestSample else {
            closestSample = sample
            return
        }
        let candidate = sample.separationBounds.upperBound
        let best = current.separationBounds.upperBound
        if candidate < best
            || (candidate == best
                && sample.separationBounds.lowerBound < current.separationBounds.lowerBound)
            || (candidate == best
                && sample.separationBounds.lowerBound == current.separationBounds.lowerBound
                && sample.normalizedTime < current.normalizedTime) {
            closestSample = sample
        }
    }

    private mutating func rememberContact(_ sample: SweptCapsuleContactSample) {
        if earliestKnownContact == nil
            || sample.normalizedTime < earliestKnownContact!.normalizedTime {
            earliestKnownContact = sample
        }
    }

    private func knownContact(inside interval: TimeInterval) -> SweptCapsuleContactSample? {
        guard let contact = earliestKnownContact,
              interval.range.contains(contact.normalizedTime) else {
            return nil
        }
        return contact
    }

    private func makeNoHit(
        minimumLowerBound: Double,
        fallback: SweptCapsuleContactSample
    ) -> SweptCapsulePairResult {
        guard minimumLowerBound.isFinite,
              minimumLowerBound > contactTolerance else {
            return inconclusive(
                reason: .distanceUncertainty,
                range: 0...1,
                fallback: fallback
            )
        }
        return .noHit(SweptCapsuleNoHitCertificate(
            normalizedTimeRange: 0...1,
            minimumSeparationLowerBound: minimumLowerBound,
            contactTolerance: settings.contactTolerance,
            evaluations: evaluations,
            lipschitzBound: lipschitzBound
        ))
    }

    private func inconclusive(
        reason: SweptCapsuleInconclusiveReason,
        range: ClosedRange<Double>,
        fallback: SweptCapsuleContactSample
    ) -> SweptCapsulePairResult {
        .inconclusive(SweptCapsuleInconclusive(
            reason: reason,
            unresolvedTimeRange: range,
            earliestKnownContact: earliestKnownContact,
            closestSample: closestSample ?? fallback,
            evaluations: evaluations,
            lipschitzBound: lipschitzBound
        ))
    }

    private func diagnosticFallback(at time: Double) -> SweptCapsuleContactSample {
        // Only reachable after a valid t=0 sample has populated `closestSample`.
        preconditionFailure("A finite diagnostic sample must exist before interpolation can fail at \(time)")
    }

    /// For fixed segment parameters, relative point velocity is a convex combination of the four
    /// endpoint-relative velocities. Their maximum norm therefore bounds every point-pair velocity.
    /// Reusing closest parameters between two times proves `|d(t2)-d(t1)| <= L*|t2-t1|`; fixed radii
    /// do not change the bound.
    private static func relativeSpeedUpperBound(
        first: CapsuleLinearMotion,
        second: CapsuleLinearMotion
    ) -> Double {
        let firstStart = ExactDisplacement(first.initial.start, first.final.start)
        let firstEnd = ExactDisplacement(first.initial.end, first.final.end)
        let secondStart = ExactDisplacement(second.initial.start, second.final.start)
        let secondEnd = ExactDisplacement(second.initial.end, second.final.end)
        return max(
            relativeNormUpper(firstStart, secondStart),
            relativeNormUpper(firstStart, secondEnd),
            relativeNormUpper(firstEnd, secondStart),
            relativeNormUpper(firstEnd, secondEnd)
        )
    }

    private static func relativeNormUpper(
        _ first: ExactDisplacement,
        _ second: ExactDisplacement
    ) -> Double {
        let x = relativeComponentMagnitudeUpper(first.x, second.x)
        let y = relativeComponentMagnitudeUpper(first.y, second.y)
        let z = relativeComponentMagnitudeUpper(first.z, second.z)
        let scale = max(x, y, z)
        guard scale > 0 else { return 0 }
        guard scale.isFinite else { return .infinity }
        let nx = Rounding.divideUp(x, scale)
        let ny = Rounding.divideUp(y, scale)
        let nz = Rounding.divideUp(z, scale)
        let sum = Rounding.addUp(
            Rounding.addUp(Rounding.squareUp(nx), Rounding.squareUp(ny)),
            Rounding.squareUp(nz)
        )
        let normalized = sqrt(sum).nextUp
        return Rounding.multiplyUp(scale, normalized)
    }

    private static func relativeComponentMagnitudeUpper(
        _ first: ExactDifference,
        _ second: ExactDifference
    ) -> Double {
        if first == second { return 0 }
        return max(
            directedRelativeComponentMagnitudeUpper(first, second),
            directedRelativeComponentMagnitudeUpper(second, first)
        )
    }

    /// Evaluating both operand orders above makes the stored upper bound bit-stable when callers swap
    /// the two capsules; either directed interval alone is conservative, but their last-bit rounding
    /// need not be identical.
    private static func directedRelativeComponentMagnitudeUpper(
        _ first: ExactDifference,
        _ second: ExactDifference
    ) -> Double {
        var lower = first.high
        var upper = first.high
        for term in [first.low, -second.high, -second.low] {
            lower = Rounding.addDown(lower, term)
            upper = Rounding.addUp(upper, term)
        }
        return max(abs(lower), abs(upper))
    }
}

private enum SampleFetch {
    case sample(SweptCapsuleContactSample)
    case nonFinite(SweptCapsuleContactSample)
    case evaluationLimit
}

private struct TimeInterval {
    let lower: Double
    let upper: Double
    let depth: Int

    var range: ClosedRange<Double> { lower...upper }
}

private struct ExactDisplacement {
    let x: ExactDifference
    let y: ExactDifference
    let z: ExactDifference

    init(_ initial: Vector3, _ final: Vector3) {
        x = ExactDifference(Double(final.x), Double(initial.x))
        y = ExactDifference(Double(final.y), Double(initial.y))
        z = ExactDifference(Double(final.z), Double(initial.z))
    }
}

/// A two-term, error-free representation of `minuend - subtrahend` for finite Float-derived Doubles.
private struct ExactDifference: Equatable {
    let high: Double
    let low: Double

    init(_ minuend: Double, _ subtrahend: Double) {
        let addend = -subtrahend
        let sum = minuend + addend
        let virtualAddend = sum - minuend
        let error = (minuend - (sum - virtualAddend)) + (addend - virtualAddend)
        high = sum
        low = error
    }
}

private enum Rounding {
    static func addDown(_ first: Double, _ second: Double) -> Double {
        let value = first + second
        guard value.isFinite else { return value }
        if second == 0 { return value }
        return value.nextDown
    }

    static func addUp(_ first: Double, _ second: Double) -> Double {
        let value = first + second
        guard value.isFinite else { return value }
        if second == 0 { return value }
        return value.nextUp
    }

    static func subtractDown(_ first: Double, _ second: Double) -> Double {
        addDown(first, -second)
    }

    static func multiplyDown(_ first: Double, _ second: Double) -> Double {
        let value = first * second
        guard value.isFinite else { return value }
        if first == 0 || second == 0 { return value }
        return value.nextDown
    }

    static func multiplyUp(_ first: Double, _ second: Double) -> Double {
        let value = first * second
        guard value.isFinite else { return value }
        if first == 0 || second == 0 { return value }
        return value.nextUp
    }

    static func squareUp(_ value: Double) -> Double {
        multiplyUp(value, value)
    }

    static func divideDown(_ numerator: Double, _ denominator: Double) -> Double {
        let value = numerator / denominator
        guard value.isFinite else { return value }
        if numerator == 0 { return value }
        return value.nextDown
    }

    static func divideUp(_ numerator: Double, _ denominator: Double) -> Double {
        let value = numerator / denominator
        guard value.isFinite else { return value }
        if numerator == 0 { return value }
        return value.nextUp
    }

    static func positiveDifferenceUp(_ greater: Double, _ lesser: Double) -> Double {
        if greater == lesser { return 0 }
        let value = greater - lesser
        guard value.isFinite else { return value }
        return value > 0 ? value.nextUp : 0
    }
}
