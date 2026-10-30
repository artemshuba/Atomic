import simd
import AtomicBase
import AtomicCollision

/// Body categories a scene query considers.
///
/// A collider without a ``RigidBodyComponent`` counts as `static`, like a ``RigidBodyType/static``
/// body.
public struct PhysicsQueryBodyTypes: OptionSet, Sendable, Hashable {
    public let rawValue: UInt8

    public init(rawValue: UInt8) {
        self.rawValue = rawValue
    }

    /// Colliders without a rigid body and colliders on ``RigidBodyType/static`` bodies.
    public static let `static` = PhysicsQueryBodyTypes(rawValue: 1 << 0)
    /// Colliders on ``RigidBodyType/kinematic`` bodies.
    public static let kinematic = PhysicsQueryBodyTypes(rawValue: 1 << 1)
    /// Colliders on ``RigidBodyType/dynamic`` bodies.
    public static let dynamic = PhysicsQueryBodyTypes(rawValue: 1 << 2)
    /// Every collider.
    public static let all: PhysicsQueryBodyTypes = [.static, .kinematic, .dynamic]

    init(_ bodyType: RigidBodyType) {
        switch bodyType {
        case .static: self = .static
        case .kinematic: self = .kinematic
        case .dynamic: self = .dynamic
        }
    }
}

/// Selects which colliders a ``PhysicsQuery`` call tests.
public struct PhysicsQueryFilter: Sendable, Equatable {
    /// Body categories to test. Default: all.
    public var bodyTypes: PhysicsQueryBodyTypes
    /// Whether trigger colliders (``ColliderComponent/isTrigger``) are tested. Default: `false`,
    /// because triggers are overlap volumes, not solid geometry.
    public var includesTriggers: Bool
    /// Collider nodes to skip, for example the querying character's own capsule.
    public var excludedNodeIDs: Set<ObjectIdentifier>

    public init(
        bodyTypes: PhysicsQueryBodyTypes = .all,
        includesTriggers: Bool = false,
        excludedNodeIDs: Set<ObjectIdentifier> = []
    ) {
        self.bodyTypes = bodyTypes
        self.includesTriggers = includesTriggers
        self.excludedNodeIDs = excludedNodeIDs
    }

    /// Creates a filter that skips the colliders on `excludedNodes`.
    public init(
        bodyTypes: PhysicsQueryBodyTypes = .all,
        includesTriggers: Bool = false,
        excluding excludedNodes: [Node]
    ) {
        self.init(
            bodyTypes: bodyTypes,
            includesTriggers: includesTriggers,
            excludedNodeIDs: Set(excludedNodes.map(ObjectIdentifier.init))
        )
    }

    func accepts(_ proxy: PhysicsQueryProxy) -> Bool {
        bodyTypes.contains(PhysicsQueryBodyTypes(proxy.bodyType))
            && (includesTriggers || !proxy.isTrigger)
            && !excludedNodeIDs.contains(ObjectIdentifier(proxy.node))
    }
}

/// A world-space capsule for scene queries: the segment `pointA`–`pointB` swept by `radius`.
/// Equal points make a sphere.
public struct PhysicsQueryCapsule: Sendable, Equatable {
    /// Center of the first hemispherical cap.
    public var pointA: Vector3
    /// Center of the second hemispherical cap.
    public var pointB: Vector3
    /// Surface radius around the segment. Queries with a negative or nonfinite radius find nothing.
    public var radius: Float

    public init(pointA: Vector3, pointB: Vector3, radius: Float) {
        self.pointA = pointA
        self.pointB = pointB
        self.radius = radius
    }

    /// A capsule with the ``CollisionShape/capsule(radius:height:)`` convention: centered on
    /// `center`, its axis along `orientation`'s +Y, and `height` the total height including both
    /// caps (at or below `2 * radius` it is a sphere).
    public init(center: Vector3, radius: Float, height: Float, orientation: Quaternion = .identity) {
        let halfSegment = max(0, height * 0.5 - max(0, radius))
        let rotation = simd_quatf(ix: orientation.x, iy: orientation.y, iz: orientation.z, r: orientation.w)
        let lengthSquared = simd_length_squared(rotation.vector)
        let axis = lengthSquared > 0
            ? simd_normalize(rotation).act(SIMD3<Float>(0, halfSegment, 0))
            : SIMD3<Float>(0, halfSegment, 0)
        self.init(
            pointA: (center.simdVector - axis).vector3,
            pointB: (center.simdVector + axis).vector3,
            radius: radius
        )
    }

    /// A sphere of `radius` around `center`.
    public static func sphere(center: Vector3, radius: Float) -> PhysicsQueryCapsule {
        PhysicsQueryCapsule(pointA: center, pointB: center, radius: radius)
    }

    fileprivate var isValid: Bool {
        radius.isFinite && radius >= 0 && pointA.simdVector.isFinite && pointB.simdVector.isFinite
    }
}

/// A ray or capsule-cast hit, in world space.
///
/// `fraction` is the time of impact in `0...1` along the cast (the ray's maximum distance, or the
/// capsule's translation) and `distance` the same in world units. `normal` is the unit surface
/// normal of the hit collider at `point`, facing the caster: move against it to stop, slide along
/// the plane it defines to continue. A ray reports the surface normal (a triangle's face normal turned
/// toward the ray); a capsule cast reports the direction from the collider's closest feature to the
/// capsule, which is the face normal for a face contact and rounds over edges and corners.
///
/// A cast that starts inside or overlapping a collider reports it with `fraction == 0` and
/// `isStartPenetrating == true`. For a capsule, `normal` and `penetrationDepth` then give the
/// minimum translation that separates it (the same values as ``PhysicsQuery/overlaps(_:filter:)``).
/// A ray that starts inside a solid collider (a sphere, capsule, box, hull, or below a plane)
/// reports `normal` opposite the ray and a zero `penetrationDepth`; triangle meshes have no inside.
public struct PhysicsQueryHit: Sendable {
    /// The node owning the hit collider.
    public let node: Node
    /// The hit collider's body category (a collider without a rigid body is `.static`).
    public let bodyType: RigidBodyType
    /// Whether the hit collider is a trigger (only when the filter includes triggers).
    public let isTrigger: Bool
    /// Time of impact in `0...1` along the cast.
    public let fraction: Float
    /// Distance travelled to the hit, in world units (`fraction` times the cast length).
    public let distance: Float
    /// World-space contact point on the hit collider's surface.
    public let point: Vector3
    /// Unit world-space surface normal at `point`, facing the caster.
    public let normal: Vector3
    /// Whether the caster already overlapped this collider at the start of the cast.
    public let isStartPenetrating: Bool
    /// Overlap depth along `normal` for a start-penetrating capsule cast; otherwise zero.
    public let penetrationDepth: Float
    /// Index of the hit triangle in the ``TriangleMeshShape`` index buffer, for mesh colliders.
    public let triangleIndex: Int?
    /// Index of the hit child in a ``CollisionShape/compound(children:)`` collider.
    public let childIndex: Int?

    /// Identity of ``node``, matching ``PhysicsContactEvent/bodyNodeID``.
    public var nodeID: ObjectIdentifier { ObjectIdentifier(node) }
}

/// A collider that overlaps a query capsule, in world space.
///
/// Move the capsule by `normal * penetrationDepth` to separate it from this collider. `point` is the
/// deepest point on the collider's surface. A triangle mesh reports its deepest triangle; resolving
/// several overlaps one at a time and querying again converges in corners.
public struct PhysicsQueryOverlap: Sendable {
    /// The node owning the overlapping collider.
    public let node: Node
    /// The collider's body category (a collider without a rigid body is `.static`).
    public let bodyType: RigidBodyType
    /// Whether the collider is a trigger (only when the filter includes triggers).
    public let isTrigger: Bool
    /// Overlap depth along `normal`; always positive.
    public let penetrationDepth: Float
    /// Unit world-space direction that separates the capsule from the collider.
    public let normal: Vector3
    /// Deepest world-space point on the collider's surface.
    public let point: Vector3
    /// Index of the deepest triangle in the ``TriangleMeshShape`` index buffer, for mesh colliders.
    public let triangleIndex: Int?
    /// Index of the deepest child in a ``CollisionShape/compound(children:)`` collider.
    public let childIndex: Int?

    /// Identity of ``node``, matching ``PhysicsContactEvent/bodyNodeID``.
    public var nodeID: ObjectIdentifier { ObjectIdentifier(node) }
}

/// Ray casts, capsule casts, and overlap tests against a scene's colliders.
///
/// A `PhysicsQuery` is an immutable snapshot of every ``ColliderComponent`` under a root node, read
/// when it is created: each collider's world pose (the node's world position and the composed world
/// orientation, plus ``ColliderComponent/center``), shape, trigger flag, and body category. Static,
/// kinematic, and dynamic colliders are all included; ``PhysicsQueryFilter`` selects among them. The
/// snapshot does not follow later scene edits, so make a new one when poses change — typically once
/// per fixed step, after ``PhysicsSystem`` writes dynamic poses or in `preSimulation` before a
/// character moves. Node scale is ignored, as for every collider.
///
/// Queries are pure functions of the snapshot and their arguments, safe to call from any thread.
/// Results are deterministic: equal inputs give bit-identical hits in the same order. The closest-
/// hit variants pick the smallest `fraction`, then the deeper start penetration, then the earlier
/// collider in scene order (depth-first, children in order), then the lower triangle or child index;
/// the `All` variants and ``overlaps(_:filter:)`` return one entry per collider sorted by that key.
///
/// - Important: The reference solver still poses colliders by their node's local transform, so
///   simulated bodies should stay direct children of the scene root; queries use world poses.
/// - Performance: Creating a snapshot walks the tree once and allocates one entry per collider;
///   triangle meshes share their prebuilt hierarchy. Each query tests every collider's world bounds
///   (linear in the collider count) and then runs exact tests only on overlapping colliders, walking a
///   mesh's hierarchy instead of its triangles. Reuse one snapshot for all queries in a step.
public struct PhysicsQuery: Sendable {
    let proxies: [PhysicsQueryProxy]

    /// Snapshots the colliders of `scene`.
    @MainActor
    public init(scene: Scene) {
        self.init(root: scene.root)
    }

    /// Snapshots the colliders of `root` and its descendants.
    @MainActor
    public init(root: Node) {
        var proxies: [PhysicsQueryProxy] = []
        Self.collect(root, parentRotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), into: &proxies)
        self.proxies = proxies
    }

    /// Number of colliders in the snapshot.
    public var colliderCount: Int { proxies.count }

    // MARK: - Ray casts

    /// The nearest collider hit by the ray from `origin` along `direction` within
    /// `maximumDistance`, or `nil`.
    ///
    /// `direction` is normalized internally. A zero or nonfinite direction, or a `maximumDistance`
    /// that is not a positive finite number, finds nothing.
    public func rayCast(
        from origin: Vector3,
        direction: Vector3,
        maximumDistance: Float,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> PhysicsQueryHit? {
        guard let ray = RayInput(origin: origin, direction: direction, maximumDistance: maximumDistance) else {
            return nil
        }
        var best: Candidate?
        for proxy in proxies where filter.accepts(proxy) {
            let limit = best?.local.fraction ?? 1
            guard proxy.sweepEntry(from: ray.origin, translation: ray.translation, halfExtents: .zero, limit: limit) != nil,
                  let local = proxy.rayCast(ray),
                  local.fraction <= limit else { continue }
            let candidate = Candidate(local: local, order: proxy.order)
            if best.map({ candidate.precedes($0) }) ?? true { best = candidate }
        }
        return best.map { makeHit($0, length: ray.maximumDistance) }
    }

    /// Every collider hit by the ray, one hit per collider at its nearest point, in the
    /// deterministic order described on ``PhysicsQuery``.
    public func rayCastAll(
        from origin: Vector3,
        direction: Vector3,
        maximumDistance: Float,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> [PhysicsQueryHit] {
        guard let ray = RayInput(origin: origin, direction: direction, maximumDistance: maximumDistance) else {
            return []
        }
        var candidates: [Candidate] = []
        for proxy in proxies where filter.accepts(proxy) {
            guard proxy.sweepEntry(from: ray.origin, translation: ray.translation, halfExtents: .zero, limit: 1) != nil,
                  let local = proxy.rayCast(ray) else { continue }
            candidates.append(Candidate(local: local, order: proxy.order))
        }
        return sorted(candidates).map { makeHit($0, length: ray.maximumDistance) }
    }

    // MARK: - Capsule casts

    /// The first collider the capsule touches while translating by `translation`, or `nil`.
    ///
    /// Time of impact is conservative: the capsule moved by `fraction * translation` stays outside
    /// the hit collider by at most a linear tolerance (0.1 mm, more at large coordinates). A capsule
    /// that touches a collider within that tolerance at the start hits it at fraction zero only while
    /// it moves toward the collider; sliding along or leaving it is not a hit. A zero translation
    /// reports start penetrations only. An invalid capsule or nonfinite translation finds nothing.
    public func capsuleCast(
        _ capsule: PhysicsQueryCapsule,
        translation: Vector3,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> PhysicsQueryHit? {
        guard let sweep = CapsuleSweep(capsule: capsule, translation: translation) else { return nil }
        var best: Candidate?
        for proxy in proxies where filter.accepts(proxy) {
            let limit = best?.local.fraction ?? 1
            guard proxy.sweepEntry(
                from: sweep.center, translation: sweep.translation, halfExtents: sweep.halfExtents, limit: limit
            ) != nil,
                let local = proxy.capsuleCast(sweep, limit: limit) else { continue }
            let candidate = Candidate(local: local, order: proxy.order)
            if best.map({ candidate.precedes($0) }) ?? true { best = candidate }
        }
        return best.map { makeHit($0, length: sweep.length) }
    }

    /// Every collider the translating capsule touches, one hit per collider at its first contact, in
    /// the deterministic order described on ``PhysicsQuery``.
    public func capsuleCastAll(
        _ capsule: PhysicsQueryCapsule,
        translation: Vector3,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> [PhysicsQueryHit] {
        guard let sweep = CapsuleSweep(capsule: capsule, translation: translation) else { return [] }
        var candidates: [Candidate] = []
        for proxy in proxies where filter.accepts(proxy) {
            guard proxy.sweepEntry(
                from: sweep.center, translation: sweep.translation, halfExtents: sweep.halfExtents, limit: 1
            ) != nil,
                let local = proxy.capsuleCast(sweep, limit: 1) else { continue }
            candidates.append(Candidate(local: local, order: proxy.order))
        }
        return sorted(candidates).map { makeHit($0, length: sweep.length) }
    }

    // MARK: - Overlaps

    /// Every collider the capsule penetrates (positive depth; touching is not overlap), in scene
    /// order, with the separating direction and depth for each.
    public func overlaps(
        _ capsule: PhysicsQueryCapsule,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> [PhysicsQueryOverlap] {
        guard capsule.isValid else { return [] }
        let a = capsule.pointA.simdVector
        let b = capsule.pointB.simdVector
        let radius = SIMD3<Float>(repeating: capsule.radius)
        let lower = simd_min(a, b) - radius
        let upper = simd_max(a, b) + radius
        var result: [PhysicsQueryOverlap] = []
        for proxy in proxies where filter.accepts(proxy) && proxy.boundsOverlap(lower, upper) {
            guard let local = proxy.overlap(a, b, radius: capsule.radius) else { continue }
            result.append(PhysicsQueryOverlap(
                node: proxy.node,
                bodyType: proxy.bodyType,
                isTrigger: proxy.isTrigger,
                penetrationDepth: local.depth,
                normal: simd_normalize(proxy.directionToWorld(local.normal)).vector3,
                point: proxy.pointToWorld(local.point).vector3,
                triangleIndex: local.triangleIndex,
                childIndex: local.childIndex
            ))
        }
        return result
    }

    // MARK: - Helpers

    private struct Candidate {
        var local: LocalQueryHit
        var order: Int
        var proxy: Int { order }

        func precedes(_ other: Candidate) -> Bool {
            if local.fraction != other.local.fraction { return local.fraction < other.local.fraction }
            if local.depth != other.local.depth { return local.depth > other.local.depth }
            return order < other.order
        }
    }

    private func sorted(_ candidates: [Candidate]) -> [Candidate] {
        candidates.sorted { $0.precedes($1) }
    }

    private func makeHit(_ candidate: Candidate, length: Float) -> PhysicsQueryHit {
        let proxy = proxies[candidate.proxy]
        let local = candidate.local
        return PhysicsQueryHit(
            node: proxy.node,
            bodyType: proxy.bodyType,
            isTrigger: proxy.isTrigger,
            fraction: local.fraction,
            distance: local.fraction * length,
            point: proxy.pointToWorld(local.point).vector3,
            normal: simd_normalize(proxy.directionToWorld(local.normal)).vector3,
            isStartPenetrating: local.isStartPenetrating,
            penetrationDepth: local.depth,
            triangleIndex: local.triangleIndex,
            childIndex: local.childIndex
        )
    }

    @MainActor
    private static func collect(_ node: Node, parentRotation: simd_quatf, into proxies: inout [PhysicsQueryProxy]) {
        let orientation = node.orientation
        let local = simd_quatf(ix: orientation.x, iy: orientation.y, iz: orientation.z, r: orientation.w)
        let composed = parentRotation * local
        let rotation = simd_length_squared(composed.vector) > 0 ? simd_normalize(composed) : parentRotation
        if let collider = node.getComponent(ColliderComponent.self),
           let proxy = PhysicsQueryProxy(
               node: node,
               order: proxies.count,
               bodyType: node.getComponent(RigidBodyComponent.self)?.bodyType ?? .static,
               collider: collider,
               worldPosition: node.worldPosition.simdVector,
               worldRotation: rotation
           ) {
            proxies.append(proxy)
        }
        for child in node.children {
            collect(child, parentRotation: rotation, into: &proxies)
        }
    }
}

// MARK: - Query inputs

extension PhysicsQuery {
    /// A validated world-space ray: unit `direction`, finite positive `maximumDistance`.
    struct RayInput {
        let origin: SIMD3<Float>
        let direction: SIMD3<Float>
        let maximumDistance: Float

        var translation: SIMD3<Float> { direction * maximumDistance }

        init?(origin: Vector3, direction: Vector3, maximumDistance: Float) {
            let start = origin.simdVector
            let heading = direction.simdVector
            let length = simd_length(heading)
            guard start.isFinite, heading.isFinite, length > 0, length.isFinite,
                  maximumDistance.isFinite, maximumDistance > 0 else { return nil }
            self.origin = start
            self.direction = heading / length
            self.maximumDistance = maximumDistance
        }
    }

    /// A validated world-space capsule sweep.
    struct CapsuleSweep {
        let pointA: SIMD3<Float>
        let pointB: SIMD3<Float>
        let radius: Float
        let translation: SIMD3<Float>
        /// Linear tolerance of the time of impact: 0.1 mm, or a few Float steps at large coordinates.
        let tolerance: Float

        var center: SIMD3<Float> { (pointA + pointB) * 0.5 }
        var halfExtents: SIMD3<Float> { simd_abs(pointB - pointA) * 0.5 + SIMD3(repeating: radius) }
        var length: Float { simd_length(translation) }

        init?(capsule: PhysicsQueryCapsule, translation: Vector3) {
            let motion = translation.simdVector
            guard capsule.isValid, motion.isFinite else { return nil }
            pointA = capsule.pointA.simdVector
            pointB = capsule.pointB.simdVector
            radius = capsule.radius
            self.translation = motion
            let magnitude = max(
                simd_reduce_max(simd_abs(pointA)),
                simd_reduce_max(simd_abs(pointB)),
                simd_reduce_max(simd_abs(pointA + motion))
            )
            tolerance = max(1e-4, 8 * magnitude * Float.ulpOfOne)
        }
    }
}

/// One query result in a collider's local frame.
struct LocalQueryHit {
    var fraction: Float
    var normal: SIMD3<Float>
    var point: SIMD3<Float>
    var isStartPenetrating: Bool
    var depth: Float
    var triangleIndex: Int?
    var childIndex: Int?

    /// Whether this hit comes before `other` within one collider: smaller fraction, deeper start
    /// penetration, then lower feature index.
    func precedes(_ other: LocalQueryHit) -> Bool {
        if fraction != other.fraction { return fraction < other.fraction }
        if depth != other.depth { return depth > other.depth }
        return (triangleIndex ?? childIndex ?? 0) < (other.triangleIndex ?? other.childIndex ?? 0)
    }
}

/// One local overlap: separate the caster by `normal * depth`.
struct LocalQueryOverlap {
    var depth: Float
    var normal: SIMD3<Float>
    var point: SIMD3<Float>
    var triangleIndex: Int?
    var childIndex: Int?
}

extension SIMD3 where Scalar == Float {
    var isFinite: Bool { x.isFinite && y.isFinite && z.isFinite }
}
