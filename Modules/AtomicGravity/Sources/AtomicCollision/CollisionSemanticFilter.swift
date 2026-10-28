/// An opaque, caller-owned semantic label used to select collision pairs.
///
/// Every `UInt32` value, including zero, is valid. AtomicCollision assigns no anatomical,
/// adjacency, or versioning meaning to the value.
public struct CollisionSemanticID: RawRepresentable, Hashable, Sendable {
    /// The opaque caller-owned value; zero is valid.
    public let rawValue: UInt32

    /// Creates an ID without assigning domain meaning to its raw value.
    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }
}

/// A canonical unordered pair of semantic IDs.
///
/// `low.rawValue <= high.rawValue`, so construction order does not affect equality or hashing.
/// A pair containing the same ID twice is valid.
public struct CollisionSemanticPair: Hashable, Sendable {
    /// The member with the lower raw value.
    public let low: CollisionSemanticID
    /// The member with the higher raw value, or the same value for a same-ID pair.
    public let high: CollisionSemanticID

    /// Creates a canonical unordered pair.
    public init(_ first: CollisionSemanticID, _ second: CollisionSemanticID) {
        if first.rawValue <= second.rawValue {
            low = first
            high = second
        } else {
            low = second
            high = first
        }
    }
}

/// The caller-authored decision for one semantic collision pair.
public enum CollisionPairDecision: Sendable, Equatable {
    /// Evaluate the pair with the caller's collision query.
    case test
    /// Omit the pair because the caller explicitly authored that policy.
    case skip
}

/// A deterministic unordered-pair policy with a conservative default.
///
/// AtomicCollision has no hard-coded same-region, adjacency, or anatomy rules. Callers provide every
/// exclusion explicitly; with the default initializer, unknown pairs are tested rather than skipped.
public struct CollisionSemanticFilter: Sendable, Equatable {
    /// Decision for every pair absent from ``overrides``.
    public let defaultDecision: CollisionPairDecision
    /// Explicit canonical unordered-pair decisions.
    public let overrides: [CollisionSemanticPair: CollisionPairDecision]

    /// Creates a value filter. The default conservatively tests unknown pairs.
    public init(
        defaultDecision: CollisionPairDecision = .test,
        overrides: [CollisionSemanticPair: CollisionPairDecision] = [:]
    ) {
        self.defaultDecision = defaultDecision
        self.overrides = overrides
    }

    /// Returns the explicit override for the unordered pair, or ``defaultDecision``.
    public func decision(
        for first: CollisionSemanticID,
        and second: CollisionSemanticID
    ) -> CollisionPairDecision {
        overrides[CollisionSemanticPair(first, second)] ?? defaultDecision
    }

    /// Returns whether the unordered pair should reach a collision query.
    public func shouldTest(
        _ first: CollisionSemanticID,
        with second: CollisionSemanticID
    ) -> Bool {
        decision(for: first, and: second) == .test
    }
}
