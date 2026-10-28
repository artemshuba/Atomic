import AtomicBase
import AtomicGravity

/// Material behaviour for progressive bond-graph fracture: how strong the bonds are and how an impact
/// spreads through them.
public struct StructureProfile: Sendable {
    /// Bond strength per unit shared-face area: a bond `b` breaks when the stress reaching it exceeds
    /// `toughness · b.area`. Low = brittle (glass), high = tough (wood/metal).
    public var toughness: Float
    /// Contact-impulse magnitude below which an impact is ignored entirely.
    public var impactThreshold: Float
    /// Per-ring stress multiplier in `(0, 1]`: stress reaching a bond `r` bonds away from the hit is
    /// `impulse · falloff^r`. Lower = damage stays local; higher = it travels.
    public var falloff: Float
    /// Maximum bond distance an impact propagates from the struck chunk.
    public var maxRingDepth: Int
    /// Mass per unit chunk volume, for the resulting bodies.
    public var chunkDensity: Float
    /// Render colour of the chunks.
    public var chunkColor: Vector3
    /// Friction of the resulting bodies' colliders.
    public var chunkFriction: Float
    /// Restitution of the resulting bodies' colliders.
    public var chunkRestitution: Float

    public init(
        toughness: Float,
        impactThreshold: Float,
        falloff: Float,
        maxRingDepth: Int,
        chunkDensity: Float,
        chunkColor: Vector3,
        chunkFriction: Float,
        chunkRestitution: Float
    ) {
        self.toughness = max(0, toughness)
        self.impactThreshold = max(0, impactThreshold)
        self.falloff = max(0, min(1, falloff))
        self.maxRingDepth = max(0, maxRingDepth)
        self.chunkDensity = max(0, chunkDensity)
        self.chunkColor = chunkColor
        self.chunkFriction = chunkFriction
        self.chunkRestitution = chunkRestitution
    }

    /// Brittle masonry-ish default: bonds break readily, damage stays fairly local.
    public static let brittle = StructureProfile(
        toughness: 0.6,
        impactThreshold: 1.0,
        falloff: 0.45,
        maxRingDepth: 4,
        chunkDensity: 1.0,
        chunkColor: Vector3(0.72, 0.70, 0.66),
        chunkFriction: 0.6,
        chunkRestitution: 0.05
    )

    /// Tougher, more cohesive default (wood/metal): the same hit breaks fewer bonds than ``brittle``.
    public static let tough = StructureProfile(
        toughness: 2.4,
        impactThreshold: 1.0,
        falloff: 0.45,
        maxRingDepth: 4,
        chunkDensity: 1.0,
        chunkColor: Vector3(0.55, 0.40, 0.24),
        chunkFriction: 0.7,
        chunkRestitution: 0.02
    )
}

/// Marks a node as a bonded destructible structure and carries the runtime bond graph for the chunks
/// it currently owns.
///
/// A structure is a single rigid **compound** body (``CollisionShape/compound(children:)``) whose
/// children are its member chunk hulls. The ``BondGraphSystem`` reacts to the scene contact bus: an
/// above-threshold hit propagates stress through ``bonds``, breaks overloaded ones, and re-partitions
/// the structure into fewer, larger compounds (never per-chunk free bodies unless a chunk is fully
/// isolated). Physics has no knowledge of any of this — the system swaps colliders/bodies, exactly as
/// ``DestructionSystem`` does for instant shatter.
///
/// Chunk indices refer to the shared ``chunks`` bake array and stay stable across splits, so a split
/// child keeps the same indices for its members and its induced ``bonds``.
@MainActor
public final class BondedStructureComponent: Component {
    public weak var node: Node?
    public var profile: StructureProfile
    /// The full baked chunk array (shared, immutable); ``members`` indexes into it.
    public let chunks: [FractureChunk]
    /// Chunk indices this structure currently owns.
    public private(set) var members: [Int]
    /// Bonds internal to this structure (both endpoints are members).
    public private(set) var bonds: [FractureBond]
    /// Members anchored to static geometry; a component containing one stays put.
    public private(set) var supported: Set<Int>
    /// Node-local offset of each member chunk's centre (its ``CompoundChild`` centre).
    public private(set) var childOffset: [Int: Vector3]

    /// Authoring initialiser: a whole intact structure from a fracture bake.
    ///
    /// - Parameters:
    ///   - bake: the chunks + adjacency bonds from ``VoronoiFracture/bakeCube(size:chunkCount:color:seed:anisotropy:)``.
    ///   - profile: material behaviour.
    ///   - supported: chunk indices anchored to static geometry (a component containing one becomes an
    ///     immovable body; empty means the whole thing is free to move and fall).
    public convenience init(bake: FractureBake, profile: StructureProfile, supported: Set<Int> = []) {
        let members = Array(bake.chunks.indices)
        var offsets: [Int: Vector3] = [:]
        for index in members { offsets[index] = bake.chunks[index].localCenter }
        self.init(
            chunks: bake.chunks,
            members: members,
            bonds: bake.bonds,
            supported: supported.intersection(members),
            childOffset: offsets,
            profile: profile
        )
    }

    /// Internal initialiser used by the system to build a split-off structure from an explicit
    /// partition. `childOffset` is expressed in the *new* node's local frame.
    init(
        chunks: [FractureChunk],
        members: [Int],
        bonds: [FractureBond],
        supported: Set<Int>,
        childOffset: [Int: Vector3],
        profile: StructureProfile
    ) {
        self.chunks = chunks
        self.members = members
        self.bonds = bonds
        self.supported = supported
        self.childOffset = childOffset
        self.profile = profile
    }

    /// Whether this structure is anchored (any member is supported).
    public var isSupported: Bool { members.contains { supported.contains($0) } }

    /// Total volume of the member chunks (for mass).
    public var totalVolume: Float { members.reduce(0) { $0 + chunks[$1].volume } }

    /// The compound collision shape for the current members.
    func makeCompoundShape() -> CollisionShape {
        .compound(children: members.map { index in
            CompoundChild(shape: .convexHull(chunks[index].hull), center: childOffset[index] ?? .zero)
        })
    }

    /// Replaces the bond graph after an impact that did not split the structure (progressive damage).
    func applyWeakenedBonds(_ survivingBonds: [FractureBond]) {
        bonds = survivingBonds
    }
}
