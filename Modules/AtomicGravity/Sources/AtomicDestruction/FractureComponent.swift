import AtomicBase

/// Material behaviour for fracture: how easily it breaks and what the pieces look/feel like.
public struct FractureProfile: Sendable {
    /// Normal-impulse magnitude (impact strength) required to break.
    public var impactThreshold: Float
    /// Number of Voronoi seeds (≈ chunk count).
    public var chunkCount: Int
    /// Colour of the shards (also baked into chunk vertex colours).
    public var chunkColor: Vector3
    /// Mass per unit chunk volume.
    public var chunkDensity: Float
    /// Shard friction.
    public var chunkFriction: Float
    /// Shard restitution.
    public var chunkRestitution: Float
    /// Outward burst speed (m/s) applied to shards away from the impact point.
    public var explodeSpeed: Float
    /// Stretch factor (>1) applied along a random axis before fracturing, so cells come out as thin
    /// slivers (glass) instead of equiaxed chunks (`1` = chunky/ceramic).
    public var seedAnisotropy: Float
    /// Collision level-of-detail: when true, shards collide as their bounding box (cheap, stable) while
    /// still rendering the detailed convex mesh. Convex-hull collision per shard is far costlier for a
    /// debris pile, so this defaults on; set false only if exact shard collision shape matters.
    public var usesBoxColliders: Bool

    public init(
        impactThreshold: Float,
        chunkCount: Int,
        chunkColor: Vector3,
        chunkDensity: Float,
        chunkFriction: Float,
        chunkRestitution: Float,
        explodeSpeed: Float,
        seedAnisotropy: Float = 1,
        usesBoxColliders: Bool = true
    ) {
        self.impactThreshold = impactThreshold
        self.chunkCount = chunkCount
        self.chunkColor = chunkColor
        self.chunkDensity = chunkDensity
        self.chunkFriction = chunkFriction
        self.chunkRestitution = chunkRestitution
        self.explodeSpeed = explodeSpeed
        self.seedAnisotropy = seedAnisotropy
        self.usesBoxColliders = usesBoxColliders
    }

    /// Brittle glass: breaks on a light impact into many thin, low-bounce slivers.
    public static let glass = FractureProfile(
        impactThreshold: 1.2,
        chunkCount: 32,
        chunkColor: Vector3(0.62, 0.81, 0.95),
        chunkDensity: 1.0,
        chunkFriction: 0.35,
        chunkRestitution: 0.05,
        explodeSpeed: 0.7,
        seedAnisotropy: 2.6
    )
}

/// Marks a node as fracturable and carries its baked convex chunks.
///
/// This is the only thing a fracturable object needs beyond its normal rigid body + collider; the
/// ``DestructionSystem`` (in ``SceneSystemPhase/postSimulation``) does the rest by reacting to the
/// scene's contact bus. Physics has no knowledge of any of this.
@MainActor
public final class FractureComponent: Component {
    public weak var node: Node?
    public var profile: FractureProfile
    /// Pre-baked chunks, in the source object's local space.
    public var chunks: [FractureChunk]
    /// Set once the object has shattered, so it is not fractured twice.
    public private(set) var hasFractured = false

    public init(profile: FractureProfile, chunks: [FractureChunk]) {
        self.profile = profile
        self.chunks = chunks
    }

    func markFractured() {
        hasFractured = true
    }

    /// Convenience: a glass cube of edge `size`, with chunks baked deterministically from `seed`.
    public static func glassCube(size: Float, seed: UInt64 = 0x51ED_5EED) -> FractureComponent {
        let profile = FractureProfile.glass
        let chunks = VoronoiFracture.fractureCube(
            size: size,
            chunkCount: profile.chunkCount,
            color: profile.chunkColor,
            seed: seed,
            anisotropy: profile.seedAnisotropy
        )
        return FractureComponent(profile: profile, chunks: chunks)
    }
}
