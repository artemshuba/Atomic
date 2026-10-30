import simd
import AtomicBase

/// The surface under a character capsule, found by a ground probe.
public struct CharacterGround: Sendable {
    /// The node owning the surface's collider.
    public let node: Node
    /// The surface collider's body category (a collider without a rigid body is `.static`).
    public let bodyType: RigidBodyType
    /// World-space contact point on the surface.
    public let point: Vector3
    /// Unit world-space surface normal used for walkability and for walking along the surface.
    ///
    /// Usually the probe's contact normal. Where the capsule's rounded bottom rests on an edge (a
    /// stair nosing, a box top) the contact normal tilts; then, if the face just past the edge in the
    /// walking direction is walkable, this is that face's normal.
    public let normal: Vector3
    /// Whether ``normal`` is within the mover's slope limit, so the character stands rather than
    /// slides.
    public let isWalkable: Bool
    /// How far the capsule travelled down before touching the surface when the probe ran, before
    /// any snap.
    public let distance: Float

    /// Identity of ``node``, matching `PhysicsQueryHit.nodeID`.
    public var nodeID: ObjectIdentifier { ObjectIdentifier(node) }
}

/// A surface the capsule collided with during one ``CharacterMover/move(from:by:ground:in:filter:)``.
public struct CharacterContact: Sendable {
    /// The node owning the collider that was hit.
    public let node: Node
    /// The hit collider's body category (a collider without a rigid body is `.static`).
    public let bodyType: RigidBodyType
    /// World-space contact point on the collider's surface.
    public let point: Vector3
    /// Unit normal reported by the query, facing the character.
    public let surfaceNormal: Vector3
    /// Unit normal of the plane the capsule slid along: ``surfaceNormal``, except that an unwalkable
    /// surface met while walking is flattened to horizontal, so the character is stopped by a steep
    /// slope instead of climbing it. Remove the velocity component against this normal.
    public let normal: Vector3
    /// Whether ``surfaceNormal`` is within the mover's slope limit (a floor rather than a wall or a
    /// ceiling).
    public let isWalkable: Bool

    /// Identity of ``node``, matching `PhysicsQueryHit.nodeID`.
    public var nodeID: ObjectIdentifier { ObjectIdentifier(node) }
}

/// The outcome of one ``CharacterMover/move(from:by:ground:in:filter:)``.
public struct CharacterMoveResult: Sendable {
    /// Final world-space position of the capsule's bottom (the character's feet).
    public var position: Vector3
    /// The surface under the capsule after the move, or `nil` when nothing is within the probe
    /// distance. It may be unwalkable (a steep slope the character slides on).
    public var ground: CharacterGround?
    /// Surfaces hit while sliding, in the order they were met. A step the mover climbed is not a
    /// contact.
    public var contacts: [CharacterContact]
    /// World-space offset applied before moving to push the capsule out of colliders it started in.
    public var depenetration: Vector3
    /// Whether the move climbed a step.
    public var didStepUp: Bool
    /// Whether the capsule still overlapped a collider after the depenetration iterations ran out.
    public var isPenetrating: Bool

    /// Whether the character stands on walkable ground after the move.
    public var isGrounded: Bool { ground?.isWalkable ?? false }
}

/// A kinematic capsule mover: moves an upright capsule through a ``PhysicsQuery`` snapshot with
/// collide-and-slide, climbs steps, respects a walkable slope limit, and keeps a walking character
/// on the ground.
///
/// The mover is a pure value type with no velocity, gravity, or input of its own — it turns a
/// requested displacement into the displacement the scene allows. ``CharacterControllerComponent``
/// builds walking, jumping and falling on it; any other controller (third-person, scripted, AI) can
/// call it directly.
///
/// **Capsule.** The capsule stands on the character's feet: its bottom is at the position passed
/// to ``move(from:by:ground:in:filter:)``, its axis is world +Y regardless of any node orientation,
/// and ``height`` is the total height including both caps, as for ``CollisionShape/capsule(radius:height:)``.
///
/// **One move**:
/// 1. *Depenetration.* A capsule that starts inside colliders is pushed out of the deepest overlap
///    along its separating normal, then queried again, up to ``maximumDepenetrationIterations``.
/// 2. *Walking along the ground.* With walkable `ground`, the horizontal part of the displacement
///    follows the ground plane at unchanged horizontal speed, so ramps neither slow nor launch it.
/// 3. *Collide and slide.* The capsule sweeps along the displacement, stops ``contactOffset`` short
///    of the first surface, and continues with the remainder projected onto that surface's plane —
///    onto the crease of two planes, or nowhere against a third — for at most
///    ``maximumSlideIterations`` sweeps. While walking, an unwalkable surface is first tried as a
///    step: the capsule rises by up to ``stepHeight``, moves forward, and settles back down onto
///    walkable ground no more than ``stepHeight`` above its start; otherwise the surface is treated
///    as a vertical wall, so steep slopes stop the character rather than lift it.
/// 4. *Ground probe and snap.* A walking character probes ``stepHeight`` down and snaps onto
///    walkable ground found there, which keeps it on slopes and carries it down small drops; a
///    falling character probes just past ``contactOffset`` to detect landing. On walkable ground
///    the capsule then rests ``contactOffset`` above it (measured along the contact normal).
///
/// Sweeps are continuous capsule casts, so no speed tunnels through geometry. Every query uses the
/// caller's ``PhysicsQueryFilter``; exclude the character's own colliders there.
///
/// - Important: The mover reads only the snapshot, so it sees colliders where they were when the
///   snapshot was taken, including other characters. Moving platforms do not carry the character.
/// - Performance: One move is one overlap query per depenetration iteration, one capsule cast per
///   slide iteration, three more per step attempt (up, forward, down), a ground cast, and a short
///   ray at edges. Each query is linear in the snapshot's collider count (see ``PhysicsQuery``).
public struct CharacterMover: Sendable, Equatable {
    /// Capsule radius in world units. Default 0.3.
    public var radius: Float
    /// Total capsule height including both caps, in world units; at or below `2 * radius` the
    /// capsule is a sphere. Default 1.8.
    public var height: Float
    /// Highest ledge a walking character climbs, and how far down it follows the ground (stairs,
    /// slopes) before it counts as falling. Default 0.3.
    public var stepHeight: Float
    /// Steepest walkable slope in radians, measured from horizontal. Steeper surfaces are walls: a
    /// walking character cannot climb them and a character standing on one slides. Default `π/4`.
    public var maximumSlopeAngle: Float
    /// Gap the mover keeps between the capsule and surfaces it stops against, so the next move does
    /// not start in contact. Default 0.01 (1 cm).
    public var contactOffset: Float
    /// Sweeps per move: each hit spends one. Default 4.
    public var maximumSlideIterations: Int
    /// Overlap resolutions per move before giving up and reporting
    /// ``CharacterMoveResult/isPenetrating``. Default 4.
    public var maximumDepenetrationIterations: Int

    /// Creates a mover. Values are sanitized when used: negative or non-finite sizes count as zero
    /// (a radius below 1 mm as 1 mm), the slope limit is clamped to `0...π/2`, the contact offset to
    /// `0.1 mm...radius / 2`, and iteration counts to `1...16`.
    public init(
        radius: Float = 0.3,
        height: Float = 1.8,
        stepHeight: Float = 0.3,
        maximumSlopeAngle: Float = .pi / 4,
        contactOffset: Float = 0.01,
        maximumSlideIterations: Int = 4,
        maximumDepenetrationIterations: Int = 4
    ) {
        self.radius = radius
        self.height = height
        self.stepHeight = stepHeight
        self.maximumSlopeAngle = maximumSlopeAngle
        self.contactOffset = contactOffset
        self.maximumSlideIterations = maximumSlideIterations
        self.maximumDepenetrationIterations = maximumDepenetrationIterations
    }

    /// Height of the capsule's center above its bottom: half the effective height.
    public var centerHeight: Float { resolved.centerHeight }

    /// The world-space query capsule standing at `feet`.
    public func capsule(atFeet feet: Vector3) -> PhysicsQueryCapsule {
        let parameters = resolved
        let center = feet.simdVector + SIMD3(0, parameters.centerHeight, 0)
        let axis = SIMD3<Float>(0, parameters.centerHeight - parameters.radius, 0)
        return PhysicsQueryCapsule(
            pointA: (center - axis).vector3,
            pointB: (center + axis).vector3,
            radius: parameters.radius
        )
    }

    /// Whether a surface with unit normal `normal` is walkable: it faces up and is no steeper than
    /// ``maximumSlopeAngle``.
    public func isWalkable(_ normal: Vector3) -> Bool {
        resolved.isWalkable(normal.simdVector)
    }

    /// Moves the capsule standing at `position` by `displacement` through `query`.
    ///
    /// - Parameters:
    ///   - position: World-space position of the capsule's bottom.
    ///   - displacement: Requested world-space motion for this step.
    ///   - ground: The surface the character stood on before this move — the previous move's
    ///     ``CharacterMoveResult/ground`` — or `nil` while falling or on the step it jumps. Walkable
    ///     ground selects walking: motion along the ground, step climbing, and snapping down.
    ///   - query: The collider snapshot to move through.
    ///   - filter: Which colliders block the capsule; exclude the character's own.
    /// - Returns: The final position, contacts, and the ground under the capsule. A non-finite
    ///   position or displacement returns the position unchanged with no contacts.
    public func move(
        from position: Vector3,
        by displacement: Vector3,
        ground: CharacterGround?,
        in query: PhysicsQuery,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> CharacterMoveResult {
        let start = position.simdVector
        let motion = displacement.simdVector
        guard start.isFinite, motion.isFinite else {
            return CharacterMoveResult(
                position: position, ground: nil, contacts: [], depenetration: .zero,
                didStepUp: false, isPenetrating: false
            )
        }
        var pass = MovePass(parameters: resolved, query: query, filter: filter)

        let separated = pass.depenetrate(start)
        var feet = separated.position

        let walkingGround = ground.flatMap { $0.isWalkable ? $0.normal.simdVector : nil }
        let heading = Self.horizontalDirection(motion)
        var requested = motion
        if let normal = walkingGround {
            requested = MovePass.alongGround(motion, normal: normal)
        }
        feet = pass.slide(from: feet, motion: requested, groundNormal: walkingGround)

        var finalGround: CharacterGround?
        let probeDistance: Float? = walkingGround != nil
            ? pass.parameters.stepHeight + 2 * pass.parameters.contactOffset
            : (motion.y <= 0 ? 2 * pass.parameters.contactOffset : nil)
        if let probeDistance, let probe = pass.probeGround(at: feet, distance: probeDistance, heading: heading) {
            finalGround = probe.ground
            if probe.ground.isWalkable {
                feet.y -= pass.allowedSnap(probe.snap, from: feet)
            }
        }

        return CharacterMoveResult(
            position: feet.vector3,
            ground: finalGround,
            contacts: pass.contacts,
            depenetration: (separated.position - start).vector3,
            didStepUp: pass.didStepUp,
            isPenetrating: !separated.isResolved
        )
    }

    /// Probes for ground under the capsule standing at `position`, at most `distance` below it.
    ///
    /// - Parameters:
    ///   - heading: Horizontal walking direction, used to look past an edge the capsule rests on
    ///     (see ``CharacterGround/normal``); zero when standing still.
    /// - Returns: The first surface under the capsule, walkable or not, or `nil` when there is none
    ///   within `distance` or `distance` is not positive.
    public func probeGround(
        at position: Vector3,
        distance: Float,
        heading: Vector3 = .zero,
        in query: PhysicsQuery,
        filter: PhysicsQueryFilter = PhysicsQueryFilter()
    ) -> CharacterGround? {
        let feet = position.simdVector
        guard feet.isFinite, distance.isFinite, distance > 0 else { return nil }
        let pass = MovePass(parameters: resolved, query: query, filter: filter)
        return pass.probeGround(at: feet, distance: distance, heading: Self.horizontalDirection(heading.simdVector))?.ground
    }

    // MARK: - Parameters

    /// Sanitized parameters, derived once per call.
    struct Parameters {
        var radius: Float
        var centerHeight: Float
        var stepHeight: Float
        var walkableCosine: Float
        var contactOffset: Float
        var slideIterations: Int
        var depenetrationIterations: Int

        /// How far past an edge, and how far above and below its height, the mover looks for the
        /// face a walking character steps onto.
        var edgeProbeDistance: Float { max(2 * contactOffset, 0.1 * radius) }

        func isWalkable(_ normal: SIMD3<Float>) -> Bool {
            normal.y > 1e-3 && normal.y >= walkableCosine
        }
    }

    var resolved: Parameters {
        let safeRadius = radius.isFinite ? max(radius, 0.001) : 0.3
        let safeHeight = height.isFinite ? max(height, 2 * safeRadius) : 2 * safeRadius
        let slope = maximumSlopeAngle.isFinite ? min(max(maximumSlopeAngle, 0), .pi / 2) : .pi / 4
        let offset = contactOffset.isFinite ? min(max(contactOffset, 1e-4), safeRadius * 0.5) : 0.01
        return Parameters(
            radius: safeRadius,
            centerHeight: safeHeight * 0.5,
            stepHeight: stepHeight.isFinite ? max(stepHeight, 0) : 0,
            walkableCosine: cos(slope),
            contactOffset: offset,
            slideIterations: min(max(maximumSlideIterations, 1), 16),
            depenetrationIterations: min(max(maximumDepenetrationIterations, 1), 16)
        )
    }

    static func horizontalDirection(_ vector: SIMD3<Float>) -> SIMD3<Float> {
        let planar = SIMD3<Float>(vector.x, 0, vector.z)
        let length = simd_length(planar)
        return length > 1e-6 && length.isFinite ? planar / length : .zero
    }
}

// MARK: - One move

/// The mutable state of one move: the query context plus the contacts and step flag it gathers.
private struct MovePass {
    let parameters: CharacterMover.Parameters
    let query: PhysicsQuery
    let filter: PhysicsQueryFilter
    var contacts: [CharacterContact] = []
    var didStepUp = false

    private static let up = SIMD3<Float>(0, 1, 0)
    /// Motion shorter than this is not swept (0.01 mm).
    private static let minimumMove: Float = 1e-5
    /// A step must carry the capsule at least this far forward to count (0.1 mm).
    private static let minimumStepProgress: Float = 1e-4

    init(parameters: CharacterMover.Parameters, query: PhysicsQuery, filter: PhysicsQueryFilter) {
        self.parameters = parameters
        self.query = query
        self.filter = filter
    }

    // MARK: Queries

    func capsule(_ feet: SIMD3<Float>) -> PhysicsQueryCapsule {
        let center = feet + SIMD3(0, parameters.centerHeight, 0)
        let axis = SIMD3<Float>(0, parameters.centerHeight - parameters.radius, 0)
        return PhysicsQueryCapsule(pointA: (center - axis).vector3, pointB: (center + axis).vector3, radius: parameters.radius)
    }

    func cast(_ feet: SIMD3<Float>, _ translation: SIMD3<Float>) -> PhysicsQueryHit? {
        query.capsuleCast(capsule(feet), translation: translation.vector3, filter: filter)
    }

    /// How far to travel toward a hit `distance` away along unit `direction` so the capsule stops
    /// ``CharacterMover/contactOffset`` from the surface along its normal. Backing off along the
    /// swept path stays in space the sweep already proved free.
    func travel(toward distance: Float, direction: SIMD3<Float>, normal: SIMD3<Float>) -> Float {
        let cosine = max(-simd_dot(direction, normal), 0.05)
        return max(0, distance - min(distance, parameters.contactOffset / cosine))
    }

    // MARK: Depenetration

    /// Pushes the capsule out of the deepest overlap, one collider at a time.
    func depenetrate(_ start: SIMD3<Float>) -> (position: SIMD3<Float>, isResolved: Bool) {
        var feet = start
        for _ in 0..<parameters.depenetrationIterations {
            var deepest: PhysicsQueryOverlap?
            for overlap in query.overlaps(capsule(feet), filter: filter)
            where overlap.penetrationDepth > (deepest?.penetrationDepth ?? 0) {
                deepest = overlap
            }
            guard let deepest else { return (feet, true) }
            feet += deepest.normal.simdVector * (deepest.penetrationDepth + parameters.contactOffset)
        }
        return (feet, query.overlaps(capsule(feet), filter: filter).isEmpty)
    }

    // MARK: Collide and slide

    /// The horizontal part of `motion` redirected along a walkable plane with unchanged horizontal
    /// length, plus `motion`'s own vertical part.
    static func alongGround(_ motion: SIMD3<Float>, normal: SIMD3<Float>) -> SIMD3<Float> {
        guard normal.y > 1e-3 else { return motion }
        let rise = -(normal.x * motion.x + normal.z * motion.z) / normal.y
        return SIMD3(motion.x, motion.y + rise, motion.z)
    }

    /// Sweeps `motion` from `start`, sliding along what it hits. `groundNormal` is the walkable
    /// ground of a walking character, `nil` while airborne.
    mutating func slide(from start: SIMD3<Float>, motion: SIMD3<Float>, groundNormal: SIMD3<Float>?) -> SIMD3<Float> {
        let isWalking = groundNormal != nil
        var walkingPlane = groundNormal ?? Self.up
        var feet = start
        var remaining = motion
        // Planes slid along so far: every plane while airborne, only the walls while walking
        // (walking motion is horizontal motion re-laid along the current ground plane).
        var planes: [SIMD3<Float>] = []
        for _ in 0..<parameters.slideIterations {
            let length = simd_length(remaining)
            guard length > Self.minimumMove else { break }
            guard let hit = cast(feet, remaining) else {
                feet += remaining
                break
            }
            let direction = remaining / length
            let surfaceNormal = hit.normal.simdVector
            if hit.isStartPenetrating {
                feet += surfaceNormal * (hit.penetrationDepth + parameters.contactOffset)
            } else {
                let advance = travel(toward: hit.distance, direction: direction, normal: surfaceNormal)
                feet += direction * advance
                remaining -= direction * advance
            }

            let isWalkable = parameters.isWalkable(surfaceNormal)
            if isWalking, !isWalkable, !hit.isStartPenetrating, !didStepUp,
               let step = stepUp(from: feet, remaining: remaining) {
                feet = step.position
                remaining = step.remaining
                didStepUp = true
                continue
            }

            var normal = surfaceNormal
            var isWall = false
            if isWalking, !isWalkable {
                // A steep surface met while walking acts as a vertical wall: sliding along its
                // real plane would lift the character up a slope it cannot walk.
                let flat = SIMD3<Float>(surfaceNormal.x, 0, surfaceNormal.z)
                let flatLength = simd_length(flat)
                if flatLength > 1e-4 {
                    normal = flat / flatLength
                    isWall = true
                }
            }
            contacts.append(CharacterContact(
                node: hit.node,
                bodyType: hit.bodyType,
                point: hit.point,
                surfaceNormal: hit.normal,
                normal: normal.vector3,
                isWalkable: isWalkable
            ))

            let horizontal = SIMD3<Float>(remaining.x, 0, remaining.z)
            if !isWalking {
                remaining = Self.clip(remaining, against: normal, previous: planes)
                planes.append(normal)
            } else if isWalkable {
                walkingPlane = surfaceNormal
                remaining = Self.alongGround(horizontal, normal: walkingPlane)
            } else if isWall {
                remaining = Self.alongGround(Self.clip(horizontal, against: normal, previous: planes), normal: walkingPlane)
                planes.append(normal)
            } else {
                // A ceiling straight above a walking character: nowhere left to go this step.
                remaining = .zero
            }
        }
        return feet
    }

    /// Removes the part of `motion` that pushes into `normal`'s plane; along the crease when the
    /// result would push back into an earlier plane; nothing when it meets a third.
    static func clip(_ motion: SIMD3<Float>, against normal: SIMD3<Float>, previous: [SIMD3<Float>]) -> SIMD3<Float> {
        let into = simd_dot(motion, normal)
        var clipped = into < 0 ? motion - normal * into : motion
        for (index, plane) in previous.enumerated() where simd_dot(clipped, plane) < -1e-6 {
            let crease = simd_cross(plane, normal)
            let creaseLength = simd_length(crease)
            guard creaseLength > 1e-4 else { return .zero }
            let line = crease / creaseLength
            clipped = line * simd_dot(motion, line)
            for (other, third) in previous.enumerated() where other != index && simd_dot(clipped, third) < -1e-6 {
                return .zero
            }
            break
        }
        return clipped
    }

    // MARK: Steps

    /// Tries to climb onto a ledge: up by the step height, forward by the horizontal remainder,
    /// then down onto walkable ground at most a step height above `start`.
    func stepUp(from start: SIMD3<Float>, remaining: SIMD3<Float>) -> (position: SIMD3<Float>, remaining: SIMD3<Float>)? {
        let stepHeight = parameters.stepHeight
        let forward = SIMD3<Float>(remaining.x, 0, remaining.z)
        let forwardLength = simd_length(forward)
        guard stepHeight > 0, forwardLength > Self.minimumMove else { return nil }

        var raised = start + Self.up * stepHeight
        if let ceiling = cast(start, Self.up * stepHeight) {
            guard !ceiling.isStartPenetrating else { return nil }
            raised = start + Self.up * travel(toward: ceiling.distance, direction: Self.up, normal: ceiling.normal.simdVector)
        }
        let lift = raised.y - start.y
        guard lift > Self.minimumMove else { return nil }

        let heading = forward / forwardLength
        var advanced = raised + forward
        var leftover = SIMD3<Float>.zero
        if let block = cast(raised, forward) {
            guard !block.isStartPenetrating else { return nil }
            let advance = travel(toward: block.distance, direction: heading, normal: block.normal.simdVector)
            advanced = raised + heading * advance
            leftover = forward - heading * advance
        }
        let progress = simd_length(SIMD2(advanced.x - start.x, advanced.z - start.z))
        guard progress > Self.minimumStepProgress else { return nil }

        let drop = lift + 2 * parameters.contactOffset
        guard let landing = cast(advanced, -Self.up * drop), !landing.isStartPenetrating,
              walkableNormal(of: landing, heading: heading) != nil else { return nil }
        // Judge the step by the support point, not the feet: a rounded bottom resting on a ledge's
        // edge sits lower than the edge itself. The ground is `contactOffset` below the feet.
        let groundHeight = start.y - parameters.contactOffset
        guard landing.point.y - groundHeight <= stepHeight + 0.5 * parameters.contactOffset else { return nil }
        var landed = advanced
        landed.y -= travel(toward: landing.distance, direction: -Self.up, normal: landing.normal.simdVector)
        return (landed, leftover)
    }

    // MARK: Ground

    /// Casts down from `feet` and classifies the first surface. `snap` is how far to move down to
    /// rest ``CharacterMover/contactOffset`` above it along its contact normal; negative when the
    /// capsule is closer than that and should rise.
    func probeGround(at feet: SIMD3<Float>, distance: Float, heading: SIMD3<Float>) -> (ground: CharacterGround, snap: Float)? {
        guard let hit = cast(feet, -Self.up * distance) else { return nil }
        let contactNormal = hit.normal.simdVector
        let walkable = walkableNormal(of: hit, heading: heading)
        let ground = CharacterGround(
            node: hit.node,
            bodyType: hit.bodyType,
            point: hit.point,
            normal: (walkable ?? contactNormal).vector3,
            isWalkable: walkable != nil,
            distance: hit.distance
        )
        let rest = parameters.contactOffset / max(contactNormal.y, 0.05)
        let snap = (hit.isStartPenetrating ? 0 : hit.distance) - rest
        return (ground, snap)
    }

    /// The downward move for a probe's `snap`: all of a downward snap (the probe swept that space),
    /// or as much of an upward one as the space above allows. Gaps within 0.1 mm of the contact
    /// offset are left alone, so a resting character never creeps.
    func allowedSnap(_ snap: Float, from feet: SIMD3<Float>) -> Float {
        if snap >= 0 { return snap }
        let lift = -snap
        guard lift > 1e-4 else { return 0 }
        guard let ceiling = cast(feet, Self.up * lift) else { return snap }
        return ceiling.isStartPenetrating ? 0 : -ceiling.distance
    }

    /// The walkable normal under a downward hit: its own normal when walkable; otherwise, for a hit
    /// on an edge, the normal of the face just past it in the walking direction if that face is
    /// walkable and at the edge's height; otherwise `nil`.
    func walkableNormal(of hit: PhysicsQueryHit, heading: SIMD3<Float>) -> SIMD3<Float>? {
        let normal = hit.normal.simdVector
        if parameters.isWalkable(normal) { return normal }
        guard heading != .zero else { return nil }
        let reach = parameters.edgeProbeDistance
        let origin = hit.point.simdVector + heading * reach + Self.up * reach
        guard let face = query.rayCast(
            from: origin.vector3, direction: Vector3(0, -1, 0), maximumDistance: 2 * reach, filter: filter
        ), !face.isStartPenetrating else { return nil }
        let faceNormal = face.normal.simdVector
        return parameters.isWalkable(faceNormal) ? faceNormal : nil
    }
}
