import Foundation

/// Deterministic seeding for the node kinds that resolve at instantiation.
///
/// Two properties make a seeded recipe worth shipping instead of a baked mesh, and both are decided
/// here rather than at each call site:
///
/// - **Reproducible.** The same recipe, seed and parameters must produce the same geometry on every
///   machine and every launch. Every mix below is fixed integer arithmetic; Swift's `Hasher` is
///   seeded per process and would quietly break this.
/// - **Local.** Editing one slot must not reshuffle its neighbours. A node's randomness therefore
///   comes from *where it is* — a stable path — mixed with the root seed, never from a shared
///   stream whose order any edit can change. This is the discipline Townscaper's cell identity uses,
///   and the reason a recipe stays editable after it looks right.
public struct RecipeSeedContext: Sendable, Equatable {
    /// The placement's seed: the one number an author or host varies to get another instance.
    public let rootSeed: Int
    /// Stable identity of the current node within its document.
    public let path: String

    /// Creates a seeding context for a document root.
    public init(rootSeed: Int, path: String = "") {
        self.rootSeed = rootSeed
        self.path = path
    }

    /// The context for a child identified by `component`.
    ///
    /// Callers pass a node's **name** when it has one and its index otherwise: a name survives
    /// inserting a sibling above it, so naming the parts of an asset is also what pins their
    /// variation. Unnamed nodes fall back to position and do reshuffle when the list around them
    /// changes — documented rather than hidden, because the fix is to name the node.
    public func child(_ component: String) -> RecipeSeedContext {
        RecipeSeedContext(rootSeed: rootSeed, path: path.isEmpty ? component : "\(path)/\(component)")
    }

    /// A seed for this node, optionally salted so one node can draw several independent values
    /// (a scatter's position, its rotation, its scale) without them correlating.
    public func seed(salt: Int = 0) -> Int {
        AssetSeedMixing.mix(rootSeed: rootSeed, path: path, salt: salt)
    }

    /// A deterministic generator for this node.
    public func generator(salt: Int = 0) -> AssetSeededGenerator {
        AssetSeededGenerator(seed: seed(salt: salt))
    }
}

/// The fixed integer mixing the seeded node kinds share.
public enum AssetSeedMixing {
    /// FNV-1a over the path, folded into the root seed and finalized with SplitMix64.
    ///
    /// Fixed constants and no platform-dependent hashing, so two machines loading the same document
    /// place the same rock in the same place.
    public static func mix(rootSeed: Int, path: String, salt: Int = 0) -> Int {
        var hash: UInt64 = 0xCBF2_9CE4_8422_2325
        for byte in path.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01B3
        }
        hash ^= UInt64(bitPattern: Int64(rootSeed)) &* 0x9E37_79B9_7F4A_7C15
        hash ^= UInt64(bitPattern: Int64(salt)) &* 0xC2B2_AE3D_27D4_EB4F
        return Int(finalize(hash) % 2_147_483_647)
    }

    /// SplitMix64's finalizer: the avalanche step that makes neighbouring inputs produce unrelated
    /// outputs, which is what "each copy jittered differently" depends on.
    public static func finalize(_ value: UInt64) -> UInt64 {
        var z = value
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// A small deterministic generator for resolution-time decisions.
///
/// Deliberately not `SystemRandomNumberGenerator` or anything seeded by the platform: a recipe's
/// promise is that a seed reproduces an instance exactly, so the sequence has to be ours.
public struct AssetSeededGenerator: Sendable {
    private var state: UInt64

    /// Creates a generator from a seed. A zero seed is offset so it still produces a full sequence
    /// rather than a degenerate one.
    public init(seed: Int) {
        state = UInt64(bitPattern: Int64(seed)) &+ 0x9E37_79B9_7F4A_7C15
    }

    /// The next raw value in the sequence.
    public mutating func next() -> UInt64 {
        state = state &+ 0x9E37_79B9_7F4A_7C15
        return AssetSeedMixing.finalize(state)
    }

    /// The next value in `0..<1`.
    public mutating func unitValue() -> Float {
        // 24 bits: exactly what a Float can hold without rounding two adjacent draws together.
        Float(next() >> 40) / Float(1 << 24)
    }

    /// The next value in `range`.
    public mutating func value(in range: ClosedRange<Float>) -> Float {
        guard range.upperBound > range.lowerBound else { return range.lowerBound }
        return range.lowerBound + unitValue() * (range.upperBound - range.lowerBound)
    }

    /// An index into `weights`, chosen proportionally.
    ///
    /// Non-positive weights are treated as zero — an option can be switched off by weighting it `0`
    /// without deleting it, which is how an author auditions a variant. All-zero weights fall back to
    /// a uniform pick rather than failing.
    public mutating func weightedIndex(weights: [Float]) -> Int {
        guard !weights.isEmpty else { return 0 }
        let sanitized = weights.map { max($0, 0) }
        let total = sanitized.reduce(0, +)
        guard total > 0 else { return Int(unitValue() * Float(weights.count)) % weights.count }

        var remaining = unitValue() * total
        for (index, weight) in sanitized.enumerated() {
            remaining -= weight
            if remaining <= 0 { return index }
        }
        return sanitized.count - 1
    }
}
