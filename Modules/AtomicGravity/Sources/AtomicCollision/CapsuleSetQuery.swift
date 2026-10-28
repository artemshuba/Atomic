/// One capsule associated with a caller-owned semantic region.
///
/// `Capsule3` already guarantees finite endpoints and a finite nonnegative radius. Uniqueness of
/// `semanticID` is a set-level invariant checked by ``CollisionQueries/capsuleSet(_:filter:contactTolerance:)``.
public struct SemanticCapsule3: Sendable, Equatable {
    public let semanticID: CollisionSemanticID
    public let capsule: Capsule3

    public init(semanticID: CollisionSemanticID, capsule: Capsule3) {
        self.semanticID = semanticID
        self.capsule = capsule
    }
}

/// One endpoint-linear capsule motion associated with a caller-owned semantic region.
///
/// Uniqueness of `semanticID` is checked by
/// ``CollisionQueries/sweptCapsuleSet(_:filter:settings:)`` before any pair is evaluated.
public struct SemanticCapsuleLinearMotion: Sendable, Equatable {
    public let semanticID: CollisionSemanticID
    public let motion: CapsuleLinearMotion

    public init(semanticID: CollisionSemanticID, motion: CapsuleLinearMotion) {
        self.semanticID = semanticID
        self.motion = motion
    }
}

/// Typed validation failures for exhaustive capsule-set queries.
public enum CapsuleSetQueryError: Error, Sendable, Equatable {
    /// More than one supplied value used the same caller-owned semantic ID.
    case duplicateSemanticID(CollisionSemanticID)
    /// The static contact tolerance was negative or nonfinite.
    case invalidStaticContactTolerance
}

/// Exact pair totals derived from one ordered evidence list.
///
/// The initializer is intentionally not public: callers receive values recomputed from report
/// entries and cannot manufacture totals that disagree with the evidence.
public struct CapsuleSetPairCounts: Sendable, Equatable {
    public let total: Int
    public let tested: Int
    public let skipped: Int

    internal init(total: Int, tested: Int, skipped: Int) {
        precondition(total >= 0 && tested >= 0 && skipped >= 0)
        precondition(total == tested + skipped)
        self.total = total
        self.tested = tested
        self.skipped = skipped
    }
}

/// Certified static classification for one tested capsule pair.
public enum StaticCapsulePairClassification: Sendable, Equatable {
    case overlap
    case contact
    case safe
    case uncertainty
}

/// Authoritative and diagnostic evidence for one tested static pair.
///
/// Classification is computed internally from `separationBounds` with the report's declared
/// contact tolerance. `diagnosticQuery` is retained for witnesses only and never classifies.
public struct StaticCapsulePairTestEvidence: Sendable, Equatable {
    public let separationBounds: CapsulePairSeparationBounds
    public let diagnosticQuery: CapsulePairQueryResult
    public let classification: StaticCapsulePairClassification

    internal init(
        separationBounds: CapsulePairSeparationBounds,
        diagnosticQuery: CapsulePairQueryResult,
        contactTolerance: Double
    ) {
        self.separationBounds = separationBounds
        self.diagnosticQuery = diagnosticQuery
        classification = classifyStaticCapsulePair(
            separationBounds,
            contactTolerance: contactTolerance
        )
    }
}

/// Evidence for exactly one canonical unordered static pair.
///
/// A `.skip` decision always has `testEvidence == nil`; a `.test` decision always carries evidence.
/// The initializer is internal so that callers cannot forge a contradictory entry.
public struct StaticCapsuleSetPairEvidence: Sendable, Equatable {
    public let pair: CollisionSemanticPair
    public let decision: CollisionPairDecision
    public let testEvidence: StaticCapsulePairTestEvidence?

    public var wasTested: Bool { testEvidence != nil }

    internal init(
        pair: CollisionSemanticPair,
        decision: CollisionPairDecision,
        testEvidence: StaticCapsulePairTestEvidence?
    ) {
        switch decision {
        case .test:
            precondition(testEvidence != nil)
        case .skip:
            precondition(testEvidence == nil)
        }
        self.pair = pair
        self.decision = decision
        self.testEvidence = testEvidence
    }
}

/// Exact static outcome totals derived from tested evidence.
public struct StaticCapsuleSetClassificationCounts: Sendable, Equatable {
    public let overlap: Int
    public let contact: Int
    public let safe: Int
    public let uncertainty: Int

    public var total: Int { overlap + contact + safe + uncertainty }

    internal init(overlap: Int, contact: Int, safe: Int, uncertainty: Int) {
        precondition(overlap >= 0 && contact >= 0 && safe >= 0 && uncertainty >= 0)
        self.overlap = overlap
        self.contact = contact
        self.safe = safe
        self.uncertainty = uncertainty
    }
}

/// Ordered exhaustive evidence for one caller-supplied static capsule set.
///
/// Exhaustive means that every unordered pair in this supplied, unique-ID set appears exactly once,
/// including caller-filtered skips. This is not a scene broadphase, whole-mesh query, response or
/// projection solver, or global nonpenetration guarantee.
public struct StaticCapsuleSetQueryReport: Sendable, Equatable {
    /// Canonical raw-ID-ordered snapshot of the complete caller-supplied set.
    public let capsules: [SemanticCapsule3]
    public let contactTolerance: Float
    public let entries: [StaticCapsuleSetPairEvidence]

    public var pairCounts: CapsuleSetPairCounts {
        var tested = 0
        for entry in entries where entry.wasTested {
            tested += 1
        }
        let total = completeUnorderedPairCount(capsules.count)
        return CapsuleSetPairCounts(
            total: total,
            tested: tested,
            skipped: total - tested
        )
    }

    public var classificationCounts: StaticCapsuleSetClassificationCounts {
        var overlap = 0
        var contact = 0
        var safe = 0
        var uncertainty = 0
        for entry in entries {
            guard let evidence = entry.testEvidence else { continue }
            switch evidence.classification {
            case .overlap:
                overlap += 1
            case .contact:
                contact += 1
            case .safe:
                safe += 1
            case .uncertainty:
                uncertainty += 1
            }
        }
        return StaticCapsuleSetClassificationCounts(
            overlap: overlap,
            contact: contact,
            safe: safe,
            uncertainty: uncertainty
        )
    }

    public var totalPairCount: Int { pairCounts.total }
    public var testedPairCount: Int { pairCounts.tested }
    public var skippedPairCount: Int { pairCounts.skipped }

    internal init(
        capsules: [SemanticCapsule3],
        contactTolerance: Float,
        entries: [StaticCapsuleSetPairEvidence]
    ) {
        precondition(contactTolerance.isFinite && contactTolerance >= 0)
        let expectedPairs = canonicalUnorderedPairs(capsules.map(\.semanticID))
        precondition(entries.count == completeUnorderedPairCount(capsules.count))
        precondition(entries.map(\.pair) == expectedPairs)
        self.capsules = capsules
        self.contactTolerance = contactTolerance
        self.entries = entries
    }
}

/// Evidence for exactly one canonical unordered swept pair.
///
/// A `.skip` decision always has `result == nil`; a `.test` decision carries the existing per-pair
/// `SweptCapsulePairResult` unchanged, including every inconclusive reason and evaluation count.
public struct SweptCapsuleSetPairEvidence: Sendable, Equatable {
    public let pair: CollisionSemanticPair
    public let decision: CollisionPairDecision
    public let result: SweptCapsulePairResult?

    public var wasTested: Bool { result != nil }

    internal init(
        pair: CollisionSemanticPair,
        decision: CollisionPairDecision,
        result: SweptCapsulePairResult?
    ) {
        switch decision {
        case .test:
            precondition(result != nil)
        case .skip:
            precondition(result == nil)
        }
        self.pair = pair
        self.decision = decision
        self.result = result
    }
}

/// Exact swept outcome totals derived from tested evidence.
public struct SweptCapsuleSetOutcomeCounts: Sendable, Equatable {
    public let initialOverlap: Int
    public let initialContact: Int
    public let hit: Int
    public let noHit: Int
    public let inconclusive: Int

    public var total: Int { initialOverlap + initialContact + hit + noHit + inconclusive }

    internal init(
        initialOverlap: Int,
        initialContact: Int,
        hit: Int,
        noHit: Int,
        inconclusive: Int
    ) {
        precondition(
            initialOverlap >= 0 && initialContact >= 0 && hit >= 0
                && noHit >= 0 && inconclusive >= 0
        )
        self.initialOverlap = initialOverlap
        self.initialContact = initialContact
        self.hit = hit
        self.noHit = noHit
        self.inconclusive = inconclusive
    }
}

/// Ordered exhaustive evidence for one caller-supplied endpoint-linear capsule-motion set.
///
/// Every unordered pair in the supplied, unique-ID set is recorded exactly once. The caller's filter
/// may explicitly skip a pair, but no pair silently disappears. `settings` records the exact per-pair
/// tolerance and budgets. The report claims no broadphase completeness beyond this supplied set, no
/// mesh or cloth CCD, no response/projection, and no global nonpenetration guarantee.
public struct SweptCapsuleSetQueryReport: Sendable, Equatable {
    /// Canonical raw-ID-ordered snapshot of the complete caller-supplied motion set.
    public let motions: [SemanticCapsuleLinearMotion]
    public let settings: SweptCapsuleQuerySettings
    public let entries: [SweptCapsuleSetPairEvidence]

    public var pairCounts: CapsuleSetPairCounts {
        var tested = 0
        for entry in entries where entry.wasTested {
            tested += 1
        }
        let total = completeUnorderedPairCount(motions.count)
        return CapsuleSetPairCounts(
            total: total,
            tested: tested,
            skipped: total - tested
        )
    }

    public var outcomeCounts: SweptCapsuleSetOutcomeCounts {
        var initialOverlap = 0
        var initialContact = 0
        var hit = 0
        var noHit = 0
        var inconclusive = 0
        for entry in entries {
            guard let result = entry.result else { continue }
            switch result {
            case .initialOverlap:
                initialOverlap += 1
            case .initialContact:
                initialContact += 1
            case .hit:
                hit += 1
            case .noHit:
                noHit += 1
            case .inconclusive:
                inconclusive += 1
            }
        }
        return SweptCapsuleSetOutcomeCounts(
            initialOverlap: initialOverlap,
            initialContact: initialContact,
            hit: hit,
            noHit: noHit,
            inconclusive: inconclusive
        )
    }

    public var totalPairCount: Int { pairCounts.total }
    public var testedPairCount: Int { pairCounts.tested }
    public var skippedPairCount: Int { pairCounts.skipped }

    internal init(
        motions: [SemanticCapsuleLinearMotion],
        settings: SweptCapsuleQuerySettings,
        entries: [SweptCapsuleSetPairEvidence]
    ) {
        let expectedPairs = canonicalUnorderedPairs(motions.map(\.semanticID))
        precondition(entries.count == completeUnorderedPairCount(motions.count))
        precondition(entries.map(\.pair) == expectedPairs)
        self.motions = motions
        self.settings = settings
        self.entries = entries
    }
}

extension CollisionQueries {
    /// Evaluates every unordered pair in a caller-supplied static capsule set in O(n²) time.
    ///
    /// Input is canonicalized by semantic raw value before enumeration, making pair order and query
    /// argument order independent of input permutation. Every filter decision is retained as evidence.
    /// Exhaustiveness applies only to this supplied unique capsule set and caller-authored filter; it
    /// does not imply scene broadphase, mesh, response, or whole-body completeness.
    public static func capsuleSet(
        _ capsules: [SemanticCapsule3],
        filter: CollisionSemanticFilter = CollisionSemanticFilter(),
        contactTolerance: Float = 0
    ) throws -> StaticCapsuleSetQueryReport {
        guard contactTolerance.isFinite, contactTolerance >= 0 else {
            throw CapsuleSetQueryError.invalidStaticContactTolerance
        }

        let canonical = try canonicalStaticCapsules(capsules)
        var entries: [StaticCapsuleSetPairEvidence] = []
        let tolerance = Double(contactTolerance)
        for firstIndex in canonical.indices {
            for secondIndex in (firstIndex + 1)..<canonical.endIndex {
                let first = canonical[firstIndex]
                let second = canonical[secondIndex]
                let pair = CollisionSemanticPair(first.semanticID, second.semanticID)
                let decision = filter.decision(for: first.semanticID, and: second.semanticID)
                switch decision {
                case .skip:
                    entries.append(StaticCapsuleSetPairEvidence(
                        pair: pair,
                        decision: decision,
                        testEvidence: nil
                    ))
                case .test:
                    let bounds = capsuleCapsuleSeparationBounds(first.capsule, second.capsule)
                    let evidence = StaticCapsulePairTestEvidence(
                        separationBounds: bounds,
                        diagnosticQuery: capsuleCapsule(first.capsule, second.capsule),
                        contactTolerance: tolerance
                    )
                    entries.append(StaticCapsuleSetPairEvidence(
                        pair: pair,
                        decision: decision,
                        testEvidence: evidence
                    ))
                }
            }
        }
        return StaticCapsuleSetQueryReport(
            capsules: canonical,
            contactTolerance: contactTolerance,
            entries: entries
        )
    }

    /// Evaluates every unordered pair in a caller-supplied capsule-motion set in O(n²) time.
    ///
    /// Tested entries preserve ``sweptCapsuleCapsule(_:_:settings:)`` results verbatim; skipped pairs
    /// remain ordered evidence with no result. Exhaustiveness applies only to this supplied unique set
    /// and caller-authored filter, not to a scene broadphase, mesh/cloth geometry, collision response,
    /// or global nonpenetration.
    public static func sweptCapsuleSet(
        _ motions: [SemanticCapsuleLinearMotion],
        filter: CollisionSemanticFilter = CollisionSemanticFilter(),
        settings: SweptCapsuleQuerySettings
    ) throws -> SweptCapsuleSetQueryReport {
        let canonical = try canonicalMotions(motions)
        var entries: [SweptCapsuleSetPairEvidence] = []
        for firstIndex in canonical.indices {
            for secondIndex in (firstIndex + 1)..<canonical.endIndex {
                let first = canonical[firstIndex]
                let second = canonical[secondIndex]
                let pair = CollisionSemanticPair(first.semanticID, second.semanticID)
                let decision = filter.decision(for: first.semanticID, and: second.semanticID)
                switch decision {
                case .skip:
                    entries.append(SweptCapsuleSetPairEvidence(
                        pair: pair,
                        decision: decision,
                        result: nil
                    ))
                case .test:
                    entries.append(SweptCapsuleSetPairEvidence(
                        pair: pair,
                        decision: decision,
                        result: sweptCapsuleCapsule(
                            first.motion,
                            second.motion,
                            settings: settings
                        )
                    ))
                }
            }
        }
        return SweptCapsuleSetQueryReport(
            motions: canonical,
            settings: settings,
            entries: entries
        )
    }
}

private func classifyStaticCapsulePair(
    _ bounds: CapsulePairSeparationBounds,
    contactTolerance: Double
) -> StaticCapsulePairClassification {
    if bounds.upperBound < 0 {
        return .overlap
    }
    if bounds.upperBound <= contactTolerance {
        return .contact
    }
    if bounds.lowerBound > contactTolerance {
        return .safe
    }
    return .uncertainty
}

private func canonicalStaticCapsules(
    _ capsules: [SemanticCapsule3]
) throws -> [SemanticCapsule3] {
    let canonical = capsules.sorted {
        $0.semanticID.rawValue < $1.semanticID.rawValue
    }
    try rejectDuplicateIDs(in: canonical.map(\.semanticID))
    return canonical
}

private func canonicalMotions(
    _ motions: [SemanticCapsuleLinearMotion]
) throws -> [SemanticCapsuleLinearMotion] {
    let canonical = motions.sorted {
        $0.semanticID.rawValue < $1.semanticID.rawValue
    }
    try rejectDuplicateIDs(in: canonical.map(\.semanticID))
    return canonical
}

private func rejectDuplicateIDs(in canonicalIDs: [CollisionSemanticID]) throws {
    guard canonicalIDs.count > 1 else { return }
    for index in 1..<canonicalIDs.count
    where canonicalIDs[index - 1].rawValue == canonicalIDs[index].rawValue {
        throw CapsuleSetQueryError.duplicateSemanticID(canonicalIDs[index])
    }
}

private func completeUnorderedPairCount(_ valueCount: Int) -> Int {
    precondition(valueCount >= 0)
    guard valueCount > 1 else { return 0 }
    let firstFactor: Int
    let secondFactor: Int
    if valueCount.isMultiple(of: 2) {
        firstFactor = valueCount / 2
        secondFactor = valueCount - 1
    } else {
        firstFactor = valueCount
        secondFactor = (valueCount - 1) / 2
    }
    let (count, overflow) = firstFactor.multipliedReportingOverflow(by: secondFactor)
    precondition(!overflow, "Capsule-set unordered-pair count exceeds Int")
    return count
}

private func canonicalUnorderedPairs(
    _ canonicalIDs: [CollisionSemanticID]
) -> [CollisionSemanticPair] {
    for index in canonicalIDs.indices {
        if index > canonicalIDs.startIndex {
            precondition(
                canonicalIDs[index - 1].rawValue < canonicalIDs[index].rawValue,
                "Capsule-set source snapshot must have unique ascending semantic IDs"
            )
        }
    }

    var pairs: [CollisionSemanticPair] = []
    pairs.reserveCapacity(completeUnorderedPairCount(canonicalIDs.count))
    for firstIndex in canonicalIDs.indices {
        for secondIndex in (firstIndex + 1)..<canonicalIDs.endIndex {
            pairs.append(CollisionSemanticPair(
                canonicalIDs[firstIndex],
                canonicalIDs[secondIndex]
            ))
        }
    }
    return pairs
}
