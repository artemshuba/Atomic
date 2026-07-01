import Foundation
import simd
import AtomicBase

/// Tuning values for the reference physics world.
public struct PhysicsWorldSettings: Sendable, Equatable {
    /// Contact normal speed below which a resting contact is clamped instead of bouncing forever.
    public var restingVelocityThreshold: Float
    /// Number of accumulated-impulse velocity passes (and positional-correction passes) per step.
    /// Impulses persist across these passes, so more passes converge coupled stacks better — which is
    /// what removes the slow resting creep — at higher cost.
    public var solverIterations: Int
    /// Allowed overlap before positional correction starts.
    public var penetrationSlop: Float
    /// Maximum positional correction applied by one contact in one solver pass.
    public var maximumPositionCorrection: Float
    /// Maximum linear speed used as a guardrail for the experimental solver.
    public var maximumLinearSpeed: Float
    /// Maximum angular speed used as a guardrail for the experimental solver.
    public var maximumAngularSpeed: Float
    /// Linear speed below which a contacted dynamic body can become sleeping.
    public var sleepLinearVelocityThreshold: Float
    /// Angular speed below which a contacted dynamic body can become sleeping.
    public var sleepAngularVelocityThreshold: Float
    /// Number of contacted solver frames a slow body must spend before sleeping.
    public var sleepDelayFrames: Int
    /// Contact normal speed required to wake a sleeping dynamic body through another body.
    public var sleepWakeVelocityThreshold: Float
    /// Minimum box-axis alignment with a support normal before a contact can be parked as a stable
    /// rest. This effectively bounds how tilted a body may be when it sleeps: `0.99999 ≈ 0.26°`.
    public var stableRestingAxisAlignment: Float
    /// Plane-contact tolerance used only after a box is close enough to a stable face rest.
    public var stableRestingContactTolerance: Float
    /// Plane-contact tolerance used while a box is still tipping or settling.
    public var activeContactTolerance: Float

    public init(
        restingVelocityThreshold: Float = 0.5,
        solverIterations: Int = 8,
        penetrationSlop: Float = 0,
        maximumPositionCorrection: Float = 0.25,
        maximumLinearSpeed: Float = 80,
        maximumAngularSpeed: Float = 8,
        sleepLinearVelocityThreshold: Float = 0.08,
        sleepAngularVelocityThreshold: Float = 0.25,
        sleepDelayFrames: Int = 12,
        sleepWakeVelocityThreshold: Float = 0.25,
        stableRestingAxisAlignment: Float = 0.99999,
        stableRestingContactTolerance: Float = 0.04,
        activeContactTolerance: Float = 0.001
    ) {
        self.restingVelocityThreshold = max(0, restingVelocityThreshold)
        self.solverIterations = max(1, solverIterations)
        self.penetrationSlop = max(0, penetrationSlop)
        self.maximumPositionCorrection = max(0, maximumPositionCorrection)
        self.maximumLinearSpeed = max(0, maximumLinearSpeed)
        self.maximumAngularSpeed = max(0, maximumAngularSpeed)
        self.sleepLinearVelocityThreshold = max(0, sleepLinearVelocityThreshold)
        self.sleepAngularVelocityThreshold = max(0, sleepAngularVelocityThreshold)
        self.sleepDelayFrames = max(1, sleepDelayFrames)
        self.sleepWakeVelocityThreshold = max(0, sleepWakeVelocityThreshold)
        self.stableRestingAxisAlignment = clamp(stableRestingAxisAlignment, 0, 1)
        self.stableRestingContactTolerance = max(0, stableRestingContactTolerance)
        self.activeContactTolerance = max(0, activeContactTolerance)
    }
}

/// A contact emitted by ``PhysicsWorld`` after a fixed simulation step.
public struct PhysicsContactEvent: Equatable {
    /// Identity of the primary body node involved in the contact.
    public let bodyNodeID: ObjectIdentifier
    /// Identity of the other collider node, when available.
    public let otherNodeID: ObjectIdentifier?
    /// Approximate world-space contact point.
    public let point: Vector3
    /// Contact normal pointing toward the primary body.
    public let normal: Vector3
    /// Depth corrected by the solver.
    public let penetrationDepth: Float

    public init(
        bodyNodeID: ObjectIdentifier,
        otherNodeID: ObjectIdentifier?,
        point: Vector3,
        normal: Vector3,
        penetrationDepth: Float
    ) {
        self.bodyNodeID = bodyNodeID
        self.otherNodeID = otherNodeID
        self.point = point
        self.normal = normal
        self.penetrationDepth = penetrationDepth
    }
}

/// A small reference rigid-body world used by the experimental ``AtomicGravity`` module.
///
/// This is intentionally not a production solver. It establishes the public world/system/component
/// shape and supports enough primitive rigid-body response for editor sandboxing.
@MainActor
public final class PhysicsWorld {
    /// Gravity acceleration applied to dynamic bodies.
    public var gravity: Vector3
    /// Solver tuning values.
    public var settings: PhysicsWorldSettings
    /// Contacts produced by the most recent step.
    public private(set) var contactEvents: [PhysicsContactEvent] = []

    /// Accumulated contact impulses from the previous step, keyed by contact pair. Re-applied as the
    /// initial guess each step (warm-starting) so resting contacts converge almost immediately.
    private var warmStartCache: [ContactKey: [StoredImpulse]] = [:]

    /// Per-step memo of each node's world rotation basis. Rotation only changes in `integrate` (before
    /// detection and positional correction), so this is valid for the whole step.
    private var axesCache: [ObjectIdentifier: (x: Vector3, y: Vector3, z: Vector3)] = [:]
    /// Per-step memo of convex/box SAT frames, valid only while positions are stable (during
    /// `buildConstraints`); cleared before positional correction moves bodies.
    private var polyhedronFrameCache: [ObjectIdentifier: PolyhedronFrame] = [:]

    public init(
        gravity: Vector3 = Vector3(0, -9.81, 0),
        settings: PhysicsWorldSettings = PhysicsWorldSettings()
    ) {
        self.gravity = gravity
        self.settings = settings
    }

    /// Advances all supported rigid bodies in `scene` by one fixed step.
    public func step(scene: Scene, context: SceneUpdateContext) {
        contactEvents.removeAll(keepingCapacity: true)
        axesCache.removeAll(keepingCapacity: true)
        polyhedronFrameCache.removeAll(keepingCapacity: true)

        var dynamicBodies: [DynamicBodyEntry] = []
        var staticColliders: [StaticColliderEntry] = []
        var contactedBodies = Set<ObjectIdentifier>()
        var stableRestingBodies = Set<ObjectIdentifier>()
        collect(from: scene.root, dynamicBodies: &dynamicBodies, staticColliders: &staticColliders)

        for entry in dynamicBodies {
            integrate(entry, deltaTime: context.deltaTime)
        }

        // Detect every contact once, then drive an accumulated-impulse velocity solve. Carrying the
        // impulses across iterations (warm-starting within the step) is what lets a coupled stack
        // converge each frame, which removes the residual velocity that otherwise leaks out as creep.
        var constraints = buildConstraints(
            dynamicBodies: dynamicBodies,
            staticColliders: staticColliders,
            contactedBodies: &contactedBodies,
            stableRestingBodies: &stableRestingBodies
        )

        // Seed each contact with last step's accumulated impulse and apply it up front, so a resting
        // contact starts already supporting the load and the iterations only refine it.
        for index in constraints.indices {
            seedWarmStart(&constraints[index])
            warmStart(constraints[index])
        }

        for _ in 0..<settings.solverIterations {
            for index in constraints.indices {
                solveVelocityConstraint(&constraints[index])
            }
            clampVelocities(dynamicBodies)
        }

        storeWarmStart(constraints)

        // Positional correction reuses the contacts found above (pairing + normal fixed for the step)
        // and only recomputes the current penetration from the corrected transforms — no re-detection
        // — so deep overlaps still resolve over several capped passes, cheaply.
        for _ in 0..<settings.solverIterations {
            for constraint in constraints {
                correctPosition(constraint)
            }
        }

        updateSleepState(
            dynamicBodies,
            contactedBodies: contactedBodies,
            stableRestingBodies: stableRestingBodies
        )

        for constraint in constraints {
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(constraint.a.node),
                otherNodeID: constraint.eventOtherNode.map(ObjectIdentifier.init),
                point: constraint.eventPoint,
                normal: constraint.normal,
                penetrationDepth: constraint.eventPenetration
            ))

            // Publish to the scene's contact channel so decoupled consumers (e.g. destructibility)
            // can react without depending on the physics module.
            let impulse = constraint.points.reduce(Float(0)) { $0 + $1.normalImpulse }
            scene.publishContact(ContactEvent(
                nodeA: constraint.a.node,
                nodeB: constraint.b?.node ?? constraint.eventOtherNode,
                point: constraint.eventPoint,
                normal: constraint.normal,
                penetration: constraint.eventPenetration,
                impulse: impulse
            ))
        }
    }

    private func integrate(_ entry: DynamicBodyEntry, deltaTime: Float) {
        guard entry.body.isSimulationEnabled, entry.body.bodyType == .dynamic else { return }
        guard !entry.body.isManualTransformActive else {
            entry.body.updateManualTransform()
            return
        }
        guard !entry.body.isSleeping else { return }

        entry.body.integrateVelocity(
            gravity: gravity,
            inverseInertia: inverseInertia(for: entry.body, collider: entry.collider),
            deltaTime: deltaTime
        )
        let dampingFactor = max(0, 1 - entry.body.linearDamping * deltaTime)
        let angularDampingFactor = max(0, 1 - entry.body.angularDamping * deltaTime)
        entry.body.linearVelocity = entry.body.linearVelocity * dampingFactor
        entry.body.angularVelocity = entry.body.angularVelocity * angularDampingFactor
        clampVelocities(entry.body)
        entry.node.position = entry.node.position + entry.body.linearVelocity * deltaTime
        entry.node.rotation = integrateOrientation(
            euler: entry.node.rotation,
            angularVelocity: entry.body.angularVelocity,
            deltaTime: deltaTime
        )
    }

    private var zeroInertia: simd_float3x3 { simd_float3x3(diagonal: simd_float3(0, 0, 0)) }

    private func isSolvable(_ entry: DynamicBodyEntry) -> Bool {
        entry.body.isSimulationEnabled
            && entry.body.bodyType == .dynamic
            && !entry.body.isManualTransformActive
            && !entry.body.isSleeping
    }

    private func buildConstraints(
        dynamicBodies: [DynamicBodyEntry],
        staticColliders: [StaticColliderEntry],
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) -> [ContactConstraint] {
        var constraints: [ContactConstraint] = []

        for entry in dynamicBodies where isSolvable(entry) {
            for staticCollider in staticColliders where !staticCollider.collider.isTrigger {
                switch staticCollider.collider.shape {
                case let .plane(normal, offset):
                    if let constraint = makePlaneConstraint(
                        entry, normal: normal.normalized(), offset: offset, staticCollider: staticCollider,
                        contactedBodies: &contactedBodies, stableRestingBodies: &stableRestingBodies
                    ) {
                        constraints.append(constraint)
                    }
                case .box:
                    if let constraint = makeStaticBoxConstraint(
                        entry, staticCollider,
                        contactedBodies: &contactedBodies, stableRestingBodies: &stableRestingBodies
                    ) {
                        constraints.append(constraint)
                    }
                case .sphere, .convexHull:
                    break
                }
            }
        }

        guard dynamicBodies.count > 1 else { return constraints }
        // Broadphase: world AABBs computed once per body, so only overlapping pairs reach narrowphase.
        let bounds = dynamicBodies.map { worldBounds($0) }
        for firstIndex in 0..<dynamicBodies.count {
            for secondIndex in (firstIndex + 1)..<dynamicBodies.count {
                guard boundsOverlap(bounds[firstIndex], bounds[secondIndex]) else { continue }
                if let constraint = makeDynamicConstraint(
                    dynamicBodies[firstIndex], dynamicBodies[secondIndex],
                    contactedBodies: &contactedBodies, stableRestingBodies: &stableRestingBodies
                ) {
                    constraints.append(constraint)
                }
            }
        }

        return constraints
    }

    /// World-space axis-aligned bounds of a collider, for broadphase culling.
    private func worldBounds(_ entry: DynamicBodyEntry) -> (min: Vector3, max: Vector3) {
        let center = colliderWorldCenter(entry)
        switch entry.collider.shape {
        case let .sphere(radius):
            let r = max(0, radius)
            return (center - Vector3(r, r, r), center + Vector3(r, r, r))
        case .box, .convexHull:
            var minimum = center
            var maximum = center
            var seeded = false
            for vertex in worldVertices(entry) {
                if !seeded { minimum = vertex; maximum = vertex; seeded = true; continue }
                minimum = Vector3(min(minimum.x, vertex.x), min(minimum.y, vertex.y), min(minimum.z, vertex.z))
                maximum = Vector3(max(maximum.x, vertex.x), max(maximum.y, vertex.y), max(maximum.z, vertex.z))
            }
            return (minimum, maximum)
        case .plane:
            return (center, center)
        }
    }

    private func boundsOverlap(_ a: (min: Vector3, max: Vector3), _ b: (min: Vector3, max: Vector3)) -> Bool {
        a.min.x <= b.max.x && a.max.x >= b.min.x
            && a.min.y <= b.max.y && a.max.y >= b.min.y
            && a.min.z <= b.max.z && a.max.z >= b.min.z
    }

    private func makePlaneConstraint(
        _ entry: DynamicBodyEntry,
        normal: Vector3,
        offset: Float,
        staticCollider: StaticColliderEntry,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) -> ContactConstraint? {
        guard normal.length() > 0,
              let contact = planeContact(for: entry, normal: normal, offset: offset) else { return nil }

        let staticNode = staticCollider.node
        markContacted(entry.body, contactedBodies: &contactedBodies)
        if contact.isStableRestingContact {
            markStableResting(entry.body, stableRestingBodies: &stableRestingBodies)
        }

        let inverseMassA = inverseMass(for: entry.body)
        let inverseInertiaA = worldInverseInertia(entry)
        let material = combinedMaterial(entry.collider, staticCollider.collider)
        let points = makePointStates(
            a: entry, b: nil, normal: normal, points: contact.points,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            restitution: material.restitution
        )
        return ContactConstraint(
            a: entry, b: nil,
            key: ContactKey(a: ObjectIdentifier(entry.body), b: ObjectIdentifier(staticNode)),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            points: points, separation: .plane(offset: offset), eventOtherNode: staticNode,
            eventPoint: contact.point, eventPenetration: contact.penetration
        )
    }

    /// Precomputes the per-point solver data (radii, effective masses, friction tangent, restitution
    /// bias) for a manifold. `normal` points toward body A (the push-A-out direction); for static
    /// contacts `b` is nil and the second body is treated as immovable.
    private func makePointStates(
        a: DynamicBodyEntry,
        b: DynamicBodyEntry?,
        normal: Vector3,
        points: [Vector3],
        aInverseMass: Float,
        bInverseMass: Float,
        aInverseInertia: simd_float3x3,
        bInverseInertia: simd_float3x3,
        restitution: Float
    ) -> [ContactPointState] {
        let centerA = colliderWorldCenter(a)
        let centerB = b.map { colliderWorldCenter($0) }
        var states: [ContactPointState] = []
        states.reserveCapacity(points.count)

        for point in points {
            let radiusA = point - centerA
            let radiusB = centerB.map { point - $0 } ?? .zero
            let normalMass = aInverseMass + bInverseMass
                + angularContactMass(aInverseInertia, radius: radiusA, direction: normal)
                + angularContactMass(bInverseInertia, radius: radiusB, direction: normal)

            let velocityA = contactVelocity(a.body, radius: radiusA)
            let velocityB = b.map { contactVelocity($0.body, radius: radiusB) } ?? .zero
            let relative = velocityA - velocityB
            let approachSpeed = Vector3.dot(relative, normal)
            let effectiveRestitution = -approachSpeed > settings.restingVelocityThreshold ? restitution : 0

            let tangentVelocity = relative - normal * approachSpeed
            let tangentSpeed = tangentVelocity.length()
            let tangent = tangentSpeed > 1e-6 ? tangentVelocity / tangentSpeed : .zero
            let tangentMass = tangent == .zero ? 0 : aInverseMass + bInverseMass
                + angularContactMass(aInverseInertia, radius: radiusA, direction: tangent)
                + angularContactMass(bInverseInertia, radius: radiusB, direction: tangent)

            states.append(ContactPointState(
                point: point, radiusA: radiusA, radiusB: radiusB,
                normalMass: normalMass, tangent: tangent, tangentMass: tangentMass,
                restitutionBias: effectiveRestitution * approachSpeed
            ))
        }

        return states
    }

    private func makeStaticBoxConstraint(
        _ entry: DynamicBodyEntry,
        _ staticCollider: StaticColliderEntry,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) -> ContactConstraint? {
        guard let contact = staticBoxContact(entry, staticCollider) else { return nil }

        markContacted(entry.body, contactedBodies: &contactedBodies)
        markStableResting(entry.body, stableRestingBodies: &stableRestingBodies)

        let inverseMassA = inverseMass(for: entry.body)
        let inverseInertiaA = worldInverseInertia(entry)
        let normal = Vector3(0, 1, 0)
        let material = combinedMaterial(entry.collider, staticCollider.collider)
        let points = makePointStates(
            a: entry, b: nil, normal: normal, points: [contact.point],
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            restitution: material.restitution
        )
        return ContactConstraint(
            a: entry, b: nil,
            key: ContactKey(a: ObjectIdentifier(entry.body), b: ObjectIdentifier(staticCollider.node)),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: 0,
            aInverseInertia: inverseInertiaA, bInverseInertia: zeroInertia,
            points: points, separation: .staticBoxTop(top: contact.point.y), eventOtherNode: staticCollider.node,
            eventPoint: contact.point, eventPenetration: contact.penetration
        )
    }

    /// Single top-face contact of an axis-aligned dynamic box resting on a static box platform.
    private func staticBoxContact(
        _ entry: DynamicBodyEntry,
        _ staticCollider: StaticColliderEntry
    ) -> (point: Vector3, penetration: Float)? {
        guard case let .box(staticSize) = staticCollider.collider.shape else { return nil }

        let dynamicCenter = colliderWorldCenter(entry)
        let dynamicHalf = halfExtents(for: entry.collider.shape)
        let staticCenter = colliderWorldCenter(node: staticCollider.node, collider: staticCollider.collider)
        let staticHalf = absVector(staticSize) * 0.5

        guard abs(dynamicCenter.x - staticCenter.x) <= dynamicHalf.x + staticHalf.x,
              abs(dynamicCenter.z - staticCenter.z) <= dynamicHalf.z + staticHalf.z else { return nil }

        let staticTop = staticCenter.y + staticHalf.y
        let dynamicBottom = dynamicCenter.y - dynamicHalf.y
        guard dynamicBottom < staticTop, dynamicCenter.y >= staticCenter.y else { return nil }

        let point = Vector3(
            clamp(dynamicCenter.x, staticCenter.x - staticHalf.x, staticCenter.x + staticHalf.x),
            staticTop,
            clamp(dynamicCenter.z, staticCenter.z - staticHalf.z, staticCenter.z + staticHalf.z)
        )
        return (point, staticTop - dynamicBottom)
    }

    private func makeDynamicConstraint(
        _ a: DynamicBodyEntry,
        _ b: DynamicBodyEntry,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) -> ContactConstraint? {
        guard !a.collider.isTrigger, !b.collider.isTrigger else { return nil }
        // Cheap pre-cull before the expensive narrowphase: two resting (sleeping/immovable) bodies can
        // neither move nor wake each other, so skip them entirely. A moving body vs a sleeper still
        // runs, so impacts continue to wake sleepers. This keeps a settled debris pile near-free.
        guard isSolvable(a) || isSolvable(b) else { return nil }
        guard let contact = dynamicPairContact(a, b) else { return nil }

        let wakeContact = BoxBoxContact(normal: contact.normal, penetration: contact.penetration, points: contact.points)
        wakeSleepingBodiesForContact(a, b, contact: wakeContact)

        let inverseMassA = inverseMass(for: a.body)
        let inverseMassB = inverseMass(for: b.body)
        guard inverseMassA + inverseMassB > 0 else { return nil }

        markContacted(a.body, contactedBodies: &contactedBodies)
        markContacted(b.body, contactedBodies: &contactedBodies)
        markStableDynamicRestingContacts(a, b, contact: wakeContact, stableRestingBodies: &stableRestingBodies)

        // `contact.normal` points first(A)→second(B); the constraint normal pushes A out, away from B.
        let normal = -contact.normal
        let material = combinedMaterial(a.collider, b.collider)
        let inverseInertiaA = worldInverseInertia(a)
        let inverseInertiaB = worldInverseInertia(b)
        let points = makePointStates(
            a: a, b: b, normal: normal, points: contact.points,
            aInverseMass: inverseMassA, bInverseMass: inverseMassB,
            aInverseInertia: inverseInertiaA, bInverseInertia: inverseInertiaB,
            restitution: material.restitution
        )
        return ContactConstraint(
            a: a, b: b,
            key: ContactKey(a: ObjectIdentifier(a.body), b: ObjectIdentifier(b.body)),
            normal: normal, friction: material.friction,
            aInverseMass: inverseMassA, bInverseMass: inverseMassB,
            aInverseInertia: inverseInertiaA, bInverseInertia: inverseInertiaB,
            points: points, separation: .dynamicPair, eventOtherNode: b.node,
            eventPoint: average(contact.points), eventPenetration: contact.penetration
        )
    }

    /// Narrow-phase for a dynamic pair: oriented SAT for box/box, AABB fallback otherwise. The
    /// returned normal points first(A)→second(B).
    private func dynamicPairContact(
        _ a: DynamicBodyEntry,
        _ b: DynamicBodyEntry
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        if isBox(a.collider.shape), isBox(b.collider.shape) {
            guard let contact = boxBoxContact(
                first: a.node, firstCollider: a.collider,
                second: b.node, secondCollider: b.collider
            ) else { return nil }
            return (contact.normal, contact.penetration, contact.points)
        }

        // Any other polyhedron pair (convex-vs-convex, convex-vs-box) uses general SAT.
        if isPolyhedron(a.collider.shape), isPolyhedron(b.collider.shape),
           let frameA = polyhedronFrame(node: a.node, collider: a.collider),
           let frameB = polyhedronFrame(node: b.node, collider: b.collider) {
            return convexConvexContact(frameA, frameB)
        }

        let halfA = halfExtents(for: a.collider.shape)
        let halfB = halfExtents(for: b.collider.shape)
        guard hasVolume(halfA), hasVolume(halfB) else { return nil }

        let centerA = colliderWorldCenter(a)
        let centerB = colliderWorldCenter(b)
        let delta = centerB - centerA
        let overlap = Vector3(
            halfA.x + halfB.x - abs(delta.x),
            halfA.y + halfB.y - abs(delta.y),
            halfA.z + halfB.z - abs(delta.z)
        )
        guard overlap.x > 0, overlap.y > 0, overlap.z > 0 else { return nil }

        let contact = minimumPenetrationContact(delta: delta, overlap: overlap)
        let point = contactPointBetweenAABBs(
            firstCenter: centerA, firstHalf: halfA,
            secondCenter: centerB, secondHalf: halfB, normal: contact.normal
        )
        return (contact.normal, contact.penetration, [point])
    }

    private func colliderWorldCenter(_ entry: DynamicBodyEntry) -> Vector3 {
        colliderWorldCenter(node: entry.node, collider: entry.collider)
    }

    /// One accumulated sequential-impulse pass over a manifold: clamp the per-point normal impulse to
    /// stay non-negative, then bound friction by the Coulomb cone of the accumulated normal impulse.
    private func solveVelocityConstraint(_ constraint: inout ContactConstraint) {
        for index in constraint.points.indices where constraint.points[index].normalMass > 1e-9 {
            let point = constraint.points[index]
            let normalSpeed = Vector3.dot(relativeVelocity(constraint, point), constraint.normal)
            var delta = -(normalSpeed + point.restitutionBias) / point.normalMass
            let updated = max(0, point.normalImpulse + delta)
            delta = updated - point.normalImpulse
            constraint.points[index].normalImpulse = updated
            applyConstraintImpulse(constraint, point, constraint.normal * delta)
        }

        guard constraint.friction > 0 else { return }

        for index in constraint.points.indices where constraint.points[index].tangentMass > 1e-9 {
            let point = constraint.points[index]
            let tangentSpeed = Vector3.dot(relativeVelocity(constraint, point), point.tangent)
            var delta = -tangentSpeed / point.tangentMass
            let limit = constraint.friction * constraint.points[index].normalImpulse
            let updated = clamp(point.tangentImpulse + delta, -limit, limit)
            delta = updated - point.tangentImpulse
            constraint.points[index].tangentImpulse = updated
            applyConstraintImpulse(constraint, point, point.tangent * delta)
        }
    }

    /// Contact-point velocity of A relative to B (B is at rest for static contacts).
    private func relativeVelocity(_ constraint: ContactConstraint, _ point: ContactPointState) -> Vector3 {
        let velocityA = contactVelocity(constraint.a.body, radius: point.radiusA)
        guard let b = constraint.b else { return velocityA }
        return velocityA - contactVelocity(b.body, radius: point.radiusB)
    }

    /// Applies `+impulse` to A and `-impulse` to B (when present), with their angular responses.
    private func applyConstraintImpulse(_ constraint: ContactConstraint, _ point: ContactPointState, _ impulse: Vector3) {
        if constraint.aInverseMass > 0 {
            constraint.a.body.linearVelocity = constraint.a.body.linearVelocity + impulse * constraint.aInverseMass
        }
        constraint.a.body.angularVelocity = constraint.a.body.angularVelocity
            + vector3(constraint.aInverseInertia * simd3(Vector3.cross(point.radiusA, impulse)))

        guard let b = constraint.b else { return }
        if constraint.bInverseMass > 0 {
            b.body.linearVelocity = b.body.linearVelocity - impulse * constraint.bInverseMass
        }
        b.body.angularVelocity = b.body.angularVelocity
            - vector3(constraint.bInverseInertia * simd3(Vector3.cross(point.radiusB, impulse)))
    }

    /// Seeds each contact point's accumulated normal impulse from the nearest point cached last step
    /// (matched by proximity). Only the normal impulse is warm-started: the friction tangent here is
    /// derived from the contact's instantaneous velocity, so it has no stable cross-frame direction to
    /// carry an impulse along. Unmatched points start cold at zero.
    private func seedWarmStart(_ constraint: inout ContactConstraint) {
        guard let stored = warmStartCache[constraint.key], !stored.isEmpty else { return }
        let matchDistanceSquared: Float = 0.0025 // (0.05 m)^2
        for index in constraint.points.indices {
            let point = constraint.points[index].point
            var bestDistance = matchDistanceSquared
            var match: StoredImpulse?
            for candidate in stored {
                let offset = candidate.point - point
                let distance = Vector3.dot(offset, offset)
                if distance < bestDistance {
                    bestDistance = distance
                    match = candidate
                }
            }
            if let match {
                constraint.points[index].normalImpulse = match.normalImpulse
            }
        }
    }

    /// Applies a constraint's seeded normal impulses to the bodies before the iteration loop.
    private func warmStart(_ constraint: ContactConstraint) {
        for point in constraint.points where point.normalImpulse != 0 {
            applyConstraintImpulse(constraint, point, constraint.normal * point.normalImpulse)
        }
    }

    /// Caches this step's solved normal impulses for next step's warm start, dropping contacts that ended.
    private func storeWarmStart(_ constraints: [ContactConstraint]) {
        var cache: [ContactKey: [StoredImpulse]] = [:]
        cache.reserveCapacity(constraints.count)
        for constraint in constraints {
            cache[constraint.key] = constraint.points.map {
                StoredImpulse(point: $0.point, normalImpulse: $0.normalImpulse, tangentImpulse: 0)
            }
        }
        warmStartCache = cache
    }

    /// One positional-correction pass for a single contact: recompute the current penetration along
    /// the fixed normal and push the bodies apart, capped, weighted by inverse mass.
    private func correctPosition(_ constraint: ContactConstraint) {
        let inverseMassSum = constraint.aInverseMass + constraint.bInverseMass
        guard inverseMassSum > 0 else { return }

        let depth = positionalCorrectionDepth(for: currentPenetration(constraint))
        guard depth > 0 else { return }

        // `normal` points toward A (push-A-out): move A along it, B against it.
        let correction = constraint.normal * (depth / inverseMassSum)
        if constraint.aInverseMass > 0 {
            constraint.a.node.position = constraint.a.node.position + correction * constraint.aInverseMass
        }
        if let b = constraint.b, constraint.bInverseMass > 0 {
            b.node.position = b.node.position - correction * constraint.bInverseMass
        }
    }

    /// Current penetration of a contact from the live transforms, without re-running detection.
    private func currentPenetration(_ constraint: ContactConstraint) -> Float {
        switch constraint.separation {
        case let .plane(offset):
            // Deepest vertex below the plane: penetration = offset − min(dot(vertex, normal)).
            return offset - projectionInterval(constraint.a, along: constraint.normal).min
        case let .staticBoxTop(top):
            let bottom = colliderWorldCenter(constraint.a).y - halfExtents(for: constraint.a.collider.shape).y
            return top - bottom
        case .dynamicPair:
            guard let b = constraint.b else { return 0 }
            let firstToSecond = -constraint.normal
            let aMax = projectionInterval(constraint.a, along: firstToSecond).max
            let bMin = projectionInterval(b, along: firstToSecond).min
            return aMax - bMin
        }
    }

    /// Projection interval `[min, max]` of a collider onto `axis` from its live transform.
    private func projectionInterval(_ entry: DynamicBodyEntry, along axis: Vector3) -> (min: Float, max: Float) {
        let center = colliderWorldCenter(entry)
        switch entry.collider.shape {
        case let .sphere(radius):
            let centerDistance = Vector3.dot(center, axis)
            let safeRadius = max(0, radius)
            return (centerDistance - safeRadius, centerDistance + safeRadius)
        case .plane:
            let centerDistance = Vector3.dot(center, axis)
            return (centerDistance, centerDistance)
        case .box, .convexHull:
            var minimum = Float.greatestFiniteMagnitude
            var maximum = -Float.greatestFiniteMagnitude
            for vertex in worldVertices(entry) {
                let distance = Vector3.dot(vertex, axis)
                minimum = min(minimum, distance)
                maximum = max(maximum, distance)
            }
            return minimum <= maximum ? (minimum, maximum) : (Vector3.dot(center, axis), Vector3.dot(center, axis))
        }
    }

    /// World-space vertices of a box or convex-hull collider (empty for other shapes).
    private func worldVertices(_ entry: DynamicBodyEntry) -> [Vector3] {
        switch entry.collider.shape {
        case .box:
            return boxFrame(node: entry.node, collider: entry.collider)?.vertices ?? []
        case let .convexHull(hull):
            return convexFrame(node: entry.node, collider: entry.collider, hull: hull).vertices
        case .sphere, .plane:
            return []
        }
    }

    private func contactVelocity(_ body: RigidBodyComponent, radius: Vector3) -> Vector3 {
        body.linearVelocity + Vector3.cross(body.angularVelocity, radius)
    }

    /// World-space inverse inertia tensor `R · I⁻¹_local · Rᵀ`. For the isotropic shapes used today
    /// (cubes, spheres) this equals the local diagonal, but it is required for any non-cubic box once
    /// the body is rotated.
    private func worldInverseInertia(_ entry: DynamicBodyEntry) -> simd_float3x3 {
        let diagonal = inverseInertia(for: entry.body, collider: entry.collider)
        guard diagonal != .zero else { return simd_float3x3(diagonal: simd_float3(0, 0, 0)) }
        let rotation = simd_float3x3(quaternionFromEulerZYX(entry.node.rotation))
        let inverseLocal = simd_float3x3(diagonal: simd_float3(diagonal.x, diagonal.y, diagonal.z))
        return rotation * inverseLocal * rotation.transpose
    }

    /// The contact constraint's angular contribution to the effective mass along `direction`:
    /// `direction · ((I⁻¹ (r × direction)) × r)`.
    private func angularContactMass(_ inverseInertia: simd_float3x3, radius: Vector3, direction: Vector3) -> Float {
        let angularAxis = simd3(Vector3.cross(radius, direction))
        let response = inverseInertia * angularAxis
        let back = simd_cross(response, simd3(radius))
        return simd_dot(back, simd3(direction))
    }

    /// Contact material of a collider pair: averaged friction, bounciest restitution. Density is not a
    /// contact property (it only feeds mass-from-shape helpers), so it is passed through untouched.
    private func combinedMaterial(_ first: ColliderComponent, _ second: ColliderComponent) -> PhysicsMaterial {
        PhysicsMaterial(
            friction: (first.material.friction + second.material.friction) * 0.5,
            restitution: max(first.material.restitution, second.material.restitution),
            density: first.material.density
        )
    }

    private func planeContact(
        for entry: DynamicBodyEntry,
        normal: Vector3,
        offset: Float
    ) -> PlaneContact? {
        switch entry.collider.shape {
        case .box:
            guard let frame = boxFrame(node: entry.node, collider: entry.collider) else { return nil }
            let vertexDistances = frame.vertices.map { vertex in
                (vertex: vertex, distance: Vector3.dot(normal, vertex) - offset)
            }
            guard let minimumDistance = vertexDistances.map(\.distance).min(),
                  minimumDistance < 0 else {
                return nil
            }

            let isAlignedWithSupport = isBoxAlignedWithSupport(frame: frame, normal: normal)
            let contactTolerance = isAlignedWithSupport
                ? settings.stableRestingContactTolerance
                : settings.activeContactTolerance
            let contactPoints = uniqueContactPoints(vertexDistances
                .filter { $0.distance <= minimumDistance + contactTolerance }
                .map { project($0.vertex, ontoPlaneNormal: normal, planeOffset: offset) })
            let points = contactPoints.isEmpty
                ? [project(supportPoint(for: entry, against: -normal), ontoPlaneNormal: normal, planeOffset: offset)]
                : reduceContactPoints(contactPoints, maximumCount: 4)

            return PlaneContact(
                penetration: -minimumDistance,
                points: points,
                isStableRestingContact: isStableBoxPlaneRest(
                    normal: normal,
                    isAlignedWithSupport: isAlignedWithSupport,
                    contactPointCount: points.count
                )
            )

        case .sphere:
            let supportPoint = supportPoint(for: entry, against: -normal)
            let signedDistance = Vector3.dot(normal, supportPoint) - offset
            guard signedDistance < 0 else { return nil }
            return PlaneContact(
                penetration: -signedDistance,
                points: [supportPoint - normal * signedDistance],
                isStableRestingContact: normal.y > 0.5
            )

        case let .convexHull(hull):
            let frame = convexFrame(node: entry.node, collider: entry.collider, hull: hull)
            let vertexDistances = frame.vertices.map { vertex in
                (vertex: vertex, distance: Vector3.dot(normal, vertex) - offset)
            }
            guard let minimumDistance = vertexDistances.map(\.distance).min(),
                  minimumDistance < 0 else {
                return nil
            }

            let isAlignedWithSupport = frame.faceNormals.contains { faceNormal in
                abs(Vector3.dot(faceNormal, normal)) >= settings.stableRestingAxisAlignment
            }
            let contactTolerance = isAlignedWithSupport
                ? settings.stableRestingContactTolerance
                : settings.activeContactTolerance
            let contactPoints = uniqueContactPoints(vertexDistances
                .filter { $0.distance <= minimumDistance + contactTolerance }
                .map { project($0.vertex, ontoPlaneNormal: normal, planeOffset: offset) })
            let points = contactPoints.isEmpty
                ? [project(frame.supportPoint(along: -normal), ontoPlaneNormal: normal, planeOffset: offset)]
                : reduceContactPoints(contactPoints, maximumCount: 4)

            return PlaneContact(
                penetration: -minimumDistance,
                points: points,
                isStableRestingContact: isStableBoxPlaneRest(
                    normal: normal,
                    isAlignedWithSupport: isAlignedWithSupport,
                    contactPointCount: points.count
                )
            )

        case .plane:
            return nil
        }
    }

    private func supportPoint(for entry: DynamicBodyEntry, against direction: Vector3) -> Vector3 {
        let center = colliderWorldCenter(node: entry.node, collider: entry.collider)
        guard direction.length() > 0 else { return center }

        switch entry.collider.shape {
        case let .sphere(radius):
            return center + direction.normalized() * max(0, radius)
        case .box:
            guard let frame = boxFrame(node: entry.node, collider: entry.collider) else {
                return center
            }
            return frame.supportPoint(along: direction)
        case let .convexHull(hull):
            return convexFrame(node: entry.node, collider: entry.collider, hull: hull).supportPoint(along: direction)
        case .plane:
            return center
        }
    }

    private func isStableBoxPlaneRest(
        normal: Vector3,
        isAlignedWithSupport: Bool,
        contactPointCount: Int
    ) -> Bool {
        normal.y > 0.5 && isAlignedWithSupport && contactPointCount >= 3
    }

    private func isBoxAlignedWithSupport(frame: BoxFrame, normal: Vector3) -> Bool {
        return frame.axes.contains { axis in
            abs(Vector3.dot(axis, normal)) >= settings.stableRestingAxisAlignment
        }
    }

    private func halfExtents(for shape: CollisionShape) -> Vector3 {
        switch shape {
        case let .sphere(radius):
            let safeRadius = max(0, radius)
            return Vector3(safeRadius, safeRadius, safeRadius)
        case let .box(size):
            return absVector(size) * 0.5
        case let .convexHull(hull):
            return convexLocalHalfExtents(hull)
        case .plane:
            return .zero
        }
    }

    /// World-space hull frame (rotated vertices and face normals) for the node's current transform.
    private func convexFrame(node: Node, collider: ColliderComponent, hull: ConvexHull) -> ConvexFrame {
        let center = colliderWorldCenter(node: node, collider: collider)
        let axes = boxAxes(for: node)
        let vertices = hull.vertices.map { vertex in
            center + axes.x * vertex.x + axes.y * vertex.y + axes.z * vertex.z
        }
        let faceNormals = hull.faces.map { face in
            nonZeroDirection(
                axes.x * face.normal.x + axes.y * face.normal.y + axes.z * face.normal.z,
                fallback: Vector3(0, 1, 0)
            )
        }
        return ConvexFrame(vertices: vertices, faceNormals: faceNormals)
    }

    /// Local-space AABB half-extents of a convex hull.
    private func convexLocalHalfExtents(_ hull: ConvexHull) -> Vector3 {
        guard var lo = hull.vertices.first else { return .zero }
        var hi = lo
        for vertex in hull.vertices {
            lo = Vector3(min(lo.x, vertex.x), min(lo.y, vertex.y), min(lo.z, vertex.z))
            hi = Vector3(max(hi.x, vertex.x), max(hi.y, vertex.y), max(hi.z, vertex.z))
        }
        return (hi - lo) * 0.5
    }

    private func colliderWorldCenter(node: Node, collider: ColliderComponent) -> Vector3 {
        node.position + rotatedLocalOffset(collider.center, node: node)
    }

    private func rotatedLocalOffset(_ offset: Vector3, node: Node) -> Vector3 {
        guard offset != .zero else { return .zero }
        let axes = boxAxes(for: node)
        return axes.x * offset.x + axes.y * offset.y + axes.z * offset.z
    }

    private func boxFrame(node: Node, collider: ColliderComponent) -> BoxFrame? {
        guard case let .box(size) = collider.shape else { return nil }

        let axes = boxAxes(for: node)
        return BoxFrame(
            center: colliderWorldCenter(node: node, collider: collider),
            halfExtents: absVector(size) * 0.5,
            xAxis: axes.x,
            yAxis: axes.y,
            zAxis: axes.z
        )
    }

    private func boxBoxContact(
        first: Node,
        firstCollider: ColliderComponent,
        second: Node,
        secondCollider: ColliderComponent
    ) -> BoxBoxContact? {
        guard let firstFrame = boxFrame(node: first, collider: firstCollider),
              let secondFrame = boxFrame(node: second, collider: secondCollider) else {
            return nil
        }

        var bestNormal = Vector3.zero
        var bestPenetration = Float.greatestFiniteMagnitude
        let axes = boxBoxAxes(first: firstFrame, second: secondFrame)

        for axis in axes {
            guard let overlap = boxOverlap(first: firstFrame, second: secondFrame, rawAxis: axis) else {
                return nil
            }

            if overlap.penetration < bestPenetration {
                bestNormal = overlap.normal
                bestPenetration = overlap.penetration
            }
        }

        guard bestPenetration.isFinite, bestNormal.length() > 0 else { return nil }

        return BoxBoxContact(
            normal: bestNormal,
            penetration: bestPenetration,
            points: boxBoxContactPoints(first: firstFrame, second: secondFrame, normal: bestNormal)
        )
    }

    private func boxBoxContactPoints(first: BoxFrame, second: BoxFrame, normal: Vector3) -> [Vector3] {
        let fallback = (first.supportPoint(along: normal) + second.supportPoint(along: -normal)) * 0.5
        guard normal.length() > 0 else { return [fallback] }

        let firstSupport = Vector3.dot(first.supportPoint(along: normal), normal)
        let secondSupport = Vector3.dot(second.supportPoint(along: -normal), normal)
        let contactPlane = midpoint(firstSupport, secondSupport)
        var points: [Vector3] = []

        // Adaptive tolerance mirrors the box-plane path: a tight tolerance while the faces are not yet
        // flush keeps the manifold to the deepest edge (so the body keeps settling rather than being
        // parked tilted), and a wider tolerance once both faces are aligned gives a stable full-face
        // manifold that does not flicker frame to frame (which would otherwise jitter a resting stack).
        let aligned = isBoxAlignedWithSupport(frame: first, normal: normal)
            && isBoxAlignedWithSupport(frame: second, normal: normal)
        let tolerance = aligned ? settings.stableRestingContactTolerance : settings.activeContactTolerance

        for vertex in first.vertices where second.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }

        for vertex in second.vertices where first.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }

        let uniquePoints = uniqueContactPoints(points)
        guard !uniquePoints.isEmpty else { return [fallback] }
        return reduceContactPoints(uniquePoints, maximumCount: 4)
    }

    private func boxBoxAxes(first: BoxFrame, second: BoxFrame) -> [Vector3] {
        var axes = first.axes + second.axes

        for firstAxis in first.axes {
            for secondAxis in second.axes {
                let crossAxis = Vector3.cross(firstAxis, secondAxis)
                if crossAxis.length() > 0.0001 {
                    axes.append(crossAxis)
                }
            }
        }

        return axes
    }

    private func boxOverlap(
        first: BoxFrame,
        second: BoxFrame,
        rawAxis: Vector3
    ) -> (normal: Vector3, penetration: Float)? {
        let axisLength = rawAxis.length()
        guard axisLength > 0.0001 else {
            return (Vector3.zero, Float.greatestFiniteMagnitude)
        }

        let axis = rawAxis / axisLength
        let centerDistance = Vector3.dot(second.center - first.center, axis)
        let penetration = first.projectedRadius(along: axis) + second.projectedRadius(along: axis) - abs(centerDistance)
        guard penetration > 0 else { return nil }

        return (centerDistance >= 0 ? axis : -axis, penetration)
    }

    private func boxAxes(for node: Node) -> (x: Vector3, y: Vector3, z: Vector3) {
        let id = ObjectIdentifier(node)
        if let cached = axesCache[id] { return cached }
        let axes = (
            x: nonZeroDirection(node.worldDirection(local: Vector3(1, 0, 0)), fallback: Vector3(1, 0, 0)),
            y: nonZeroDirection(node.worldDirection(local: Vector3(0, 1, 0)), fallback: Vector3(0, 1, 0)),
            z: nonZeroDirection(node.worldDirection(local: Vector3(0, 0, 1)), fallback: Vector3(0, 0, 1))
        )
        axesCache[id] = axes
        return axes
    }

    private func isBox(_ shape: CollisionShape) -> Bool {
        if case .box = shape {
            return true
        }
        return false
    }

    private func isPolyhedron(_ shape: CollisionShape) -> Bool {
        switch shape {
        case .box, .convexHull: return true
        case .sphere, .plane: return false
        }
    }

    /// World-space polyhedron frame (vertices, face planes, edge directions) for a box or convex-hull
    /// collider, for general convex-vs-convex SAT. Memoized per node for the detection pass.
    private func polyhedronFrame(node: Node, collider: ColliderComponent) -> PolyhedronFrame? {
        let id = ObjectIdentifier(node)
        if let cached = polyhedronFrameCache[id] { return cached }
        guard let frame = buildPolyhedronFrame(node: node, collider: collider) else { return nil }
        polyhedronFrameCache[id] = frame
        return frame
    }

    private func buildPolyhedronFrame(node: Node, collider: ColliderComponent) -> PolyhedronFrame? {
        let center = colliderWorldCenter(node: node, collider: collider)
        let axes = boxAxes(for: node)
        switch collider.shape {
        case let .box(size):
            let half = absVector(size) * 0.5
            let frame = BoxFrame(center: center, halfExtents: half, xAxis: axes.x, yAxis: axes.y, zAxis: axes.z)
            return PolyhedronFrame(
                center: center,
                vertices: frame.vertices,
                faceNormals: [axes.x, -axes.x, axes.y, -axes.y, axes.z, -axes.z],
                facePoints: [
                    center + axes.x * half.x, center - axes.x * half.x,
                    center + axes.y * half.y, center - axes.y * half.y,
                    center + axes.z * half.z, center - axes.z * half.z
                ],
                edges: [axes.x, axes.y, axes.z]
            )
        case let .convexHull(hull):
            let vertices = hull.vertices.map { center + axes.x * $0.x + axes.y * $0.y + axes.z * $0.z }
            var faceNormals: [Vector3] = []
            var facePoints: [Vector3] = []
            var edges: [Vector3] = []
            for face in hull.faces {
                faceNormals.append(nonZeroDirection(
                    axes.x * face.normal.x + axes.y * face.normal.y + axes.z * face.normal.z,
                    fallback: Vector3(0, 1, 0)
                ))
                if let first = face.indices.first, first < vertices.count { facePoints.append(vertices[first]) }
                for index in face.indices.indices {
                    let start = face.indices[index]
                    let end = face.indices[(index + 1) % face.indices.count]
                    if start < vertices.count, end < vertices.count {
                        let edge = vertices[end] - vertices[start]
                        if edge.length() > 1e-5 { edges.append(edge) }
                    }
                }
            }
            guard faceNormals.count == facePoints.count, !vertices.isEmpty else { return nil }
            return PolyhedronFrame(
                center: center, vertices: vertices, faceNormals: faceNormals,
                facePoints: facePoints, edges: dedupedDirections(edges)
            )
        case .sphere, .plane:
            return nil
        }
    }

    /// Separating-axis test between two convex polyhedra. The returned normal points from `a` to `b`
    /// (matching the first→second convention), with the manifold built by clipping each hull's
    /// vertices that lie inside the other onto the contact plane.
    private func convexConvexContact(
        _ a: PolyhedronFrame,
        _ b: PolyhedronFrame
    ) -> (normal: Vector3, penetration: Float, points: [Vector3])? {
        var bestNormal = Vector3.zero
        var bestOverlap = Float.greatestFiniteMagnitude
        let centerDelta = b.center - a.center

        func separates(_ rawAxis: Vector3) -> Bool {
            let length = rawAxis.length()
            guard length > 1e-6 else { return false }
            let axis = rawAxis / length
            let supportA = a.support(along: axis)
            let supportB = b.support(along: axis)
            if supportA.max < supportB.min || supportB.max < supportA.min { return true }
            let overlap = min(supportA.max, supportB.max) - max(supportA.min, supportB.min)
            if overlap < bestOverlap {
                bestOverlap = overlap
                bestNormal = Vector3.dot(centerDelta, axis) >= 0 ? axis : -axis
            }
            return false
        }

        for normal in a.faceNormals where separates(normal) { return nil }
        for normal in b.faceNormals where separates(normal) { return nil }
        for edgeA in a.edges {
            for edgeB in b.edges where separates(Vector3.cross(edgeA, edgeB)) { return nil }
        }

        guard bestNormal.length() > 0, bestOverlap.isFinite else { return nil }
        return (bestNormal, bestOverlap, convexManifold(a, b, normal: bestNormal))
    }

    private func convexManifold(_ a: PolyhedronFrame, _ b: PolyhedronFrame, normal: Vector3) -> [Vector3] {
        let contactPlane = midpoint(a.support(along: normal).max, b.support(along: -normal).max * -1)
        let tolerance: Float = 0.01
        var points: [Vector3] = []
        for vertex in a.vertices where b.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }
        for vertex in b.vertices where a.contains(vertex, tolerance: tolerance) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }
        let unique = uniqueContactPoints(points)
        guard !unique.isEmpty else {
            return [(a.support(along: normal).point + b.support(along: -normal).point) * 0.5]
        }
        return reduceContactPoints(unique, maximumCount: 4)
    }

    /// Collapses near-parallel direction vectors so SAT does not test redundant edge axes.
    private func dedupedDirections(_ directions: [Vector3]) -> [Vector3] {
        var result: [Vector3] = []
        for direction in directions {
            let normalized = direction.normalized()
            let isDuplicate = result.contains { Vector3.cross($0, normalized).length() < 1e-4 }
            if !isDuplicate { result.append(normalized) }
        }
        return result
    }

    private func positionalCorrectionDepth(for penetration: Float) -> Float {
        let correctedDepth = max(0, penetration - settings.penetrationSlop)
        guard settings.maximumPositionCorrection > 0 else { return correctedDepth }
        return min(correctedDepth, settings.maximumPositionCorrection)
    }

    private func clampVelocities(_ entries: [DynamicBodyEntry]) {
        for entry in entries {
            clampVelocities(entry.body)
        }
    }

    private func clampVelocities(_ body: RigidBodyComponent) {
        body.linearVelocity = clamped(body.linearVelocity, maximumLength: settings.maximumLinearSpeed)
        body.angularVelocity = clamped(body.angularVelocity, maximumLength: settings.maximumAngularSpeed)
    }

    private func updateSleepState(
        _ entries: [DynamicBodyEntry],
        contactedBodies: Set<ObjectIdentifier>,
        stableRestingBodies: Set<ObjectIdentifier>
    ) {
        for entry in entries {
            entry.body.updateSleepState(
                wasContacted: contactedBodies.contains(ObjectIdentifier(entry.body)),
                hadStableRestingContact: stableRestingBodies.contains(ObjectIdentifier(entry.body)),
                linearVelocityThreshold: settings.sleepLinearVelocityThreshold,
                angularVelocityThreshold: settings.sleepAngularVelocityThreshold,
                delayFrames: settings.sleepDelayFrames
            )
        }
    }

    private func markContacted(
        _ body: RigidBodyComponent,
        contactedBodies: inout Set<ObjectIdentifier>
    ) {
        contactedBodies.insert(ObjectIdentifier(body))
    }

    private func markStableResting(
        _ body: RigidBodyComponent,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        stableRestingBodies.insert(ObjectIdentifier(body))
    }

    private func markStableDynamicRestingContacts(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        contact: BoxBoxContact,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        guard contact.points.count >= 3 else { return }

        if contact.normal.y > 0.5 {
            markStableResting(second.body, stableRestingBodies: &stableRestingBodies)
        } else if contact.normal.y < -0.5 {
            markStableResting(first.body, stableRestingBodies: &stableRestingBodies)
        }
    }

    private func wakeSleepingBodiesForContact(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        contact: BoxBoxContact
    ) {
        guard first.body.isSleeping || second.body.isSleeping else { return }

        let relativeVelocity = second.body.linearVelocity - first.body.linearVelocity
        let normalSpeed = abs(Vector3.dot(relativeVelocity, contact.normal))
        guard normalSpeed >= settings.sleepWakeVelocityThreshold else { return }

        if first.body.isSleeping {
            first.body.wakeUp()
        }
        if second.body.isSleeping {
            second.body.wakeUp()
        }
    }

    private func inverseMass(for body: RigidBodyComponent) -> Float {
        guard body.bodyType == .dynamic,
              body.isSimulationEnabled,
              !body.isManualTransformActive,
              !body.isSleeping else {
            return 0
        }

        return 1 / max(body.mass, 0.0001)
    }

    private func inverseInertia(for body: RigidBodyComponent, collider: ColliderComponent) -> Vector3 {
        guard body.bodyType == .dynamic,
              body.isSimulationEnabled,
              !body.isManualTransformActive,
              !body.isSleeping else {
            return .zero
        }

        let mass = max(body.mass, 0.0001)
        switch collider.shape {
        case let .box(size):
            let safeSize = absVector(size)
            let xSquared = safeSize.x * safeSize.x
            let ySquared = safeSize.y * safeSize.y
            let zSquared = safeSize.z * safeSize.z
            return Vector3(
                safeInverse(mass * (ySquared + zSquared) / 12),
                safeInverse(mass * (xSquared + zSquared) / 12),
                safeInverse(mass * (xSquared + ySquared) / 12)
            )
        case let .sphere(radius):
            let safeRadius = max(0, radius)
            let moment = 0.4 * mass * safeRadius * safeRadius
            let inverseMoment = safeInverse(moment)
            return Vector3(inverseMoment, inverseMoment, inverseMoment)
        case let .convexHull(hull):
            // v0: approximate the chunk's inertia with its local AABB box. The collision is the real
            // convex hull; only the rotational mass is approximated. TODO: full polyhedron tensor.
            let safeSize = convexLocalHalfExtents(hull) * 2
            let xSquared = safeSize.x * safeSize.x
            let ySquared = safeSize.y * safeSize.y
            let zSquared = safeSize.z * safeSize.z
            return Vector3(
                safeInverse(mass * (ySquared + zSquared) / 12),
                safeInverse(mass * (xSquared + zSquared) / 12),
                safeInverse(mass * (xSquared + ySquared) / 12)
            )
        case .plane:
            return .zero
        }
    }

    private func hasVolume(_ halfExtents: Vector3) -> Bool {
        halfExtents.x > 0 && halfExtents.y > 0 && halfExtents.z > 0
    }

    private func contactPointBetweenAABBs(
        firstCenter: Vector3,
        firstHalf: Vector3,
        secondCenter: Vector3,
        secondHalf: Vector3,
        normal: Vector3
    ) -> Vector3 {
        let firstMin = firstCenter - firstHalf
        let firstMax = firstCenter + firstHalf
        let secondMin = secondCenter - secondHalf
        let secondMax = secondCenter + secondHalf

        var point = Vector3(
            midpoint(max(firstMin.x, secondMin.x), min(firstMax.x, secondMax.x)),
            midpoint(max(firstMin.y, secondMin.y), min(firstMax.y, secondMax.y)),
            midpoint(max(firstMin.z, secondMin.z), min(firstMax.z, secondMax.z))
        )

        if abs(normal.x) > 0 {
            point.x = firstCenter.x + normal.x * firstHalf.x
        } else if abs(normal.y) > 0 {
            point.y = firstCenter.y + normal.y * firstHalf.y
        } else if abs(normal.z) > 0 {
            point.z = firstCenter.z + normal.z * firstHalf.z
        }

        return point
    }

    private func minimumPenetrationContact(delta: Vector3, overlap: Vector3) -> (normal: Vector3, penetration: Float) {
        var normal = Vector3(delta.x >= 0 ? 1 : -1, 0, 0)
        var penetration = overlap.x

        if overlap.y < penetration {
            normal = Vector3(0, delta.y >= 0 ? 1 : -1, 0)
            penetration = overlap.y
        }

        if overlap.z < penetration {
            normal = Vector3(0, 0, delta.z >= 0 ? 1 : -1)
            penetration = overlap.z
        }

        return (normal, penetration)
    }

    private func collect(
        from node: Node,
        dynamicBodies: inout [DynamicBodyEntry],
        staticColliders: inout [StaticColliderEntry]
    ) {
        let body = node.getComponent(RigidBodyComponent.self)
        let collider = node.getComponent(ColliderComponent.self)

        if let body, let collider, body.bodyType == .dynamic {
            dynamicBodies.append(DynamicBodyEntry(node: node, body: body, collider: collider))
        } else if let collider {
            staticColliders.append(StaticColliderEntry(node: node, collider: collider))
        } else if let body, body.bodyType == .static {
            // A static body without a collider is intentionally inert.
        }

        for child in node.children {
            collect(from: child, dynamicBodies: &dynamicBodies, staticColliders: &staticColliders)
        }
    }
}

@MainActor
private struct DynamicBodyEntry {
    let node: Node
    let body: RigidBodyComponent
    let collider: ColliderComponent
}

@MainActor
private struct StaticColliderEntry {
    let node: Node
    let collider: ColliderComponent
}

/// A persistent (within a step) contact between dynamic body `a` and either a static support
/// (`b == nil`) or another dynamic body `b`. `normal` points toward `a` — the direction a positive
/// impulse pushes `a` out of the contact.
@MainActor
private struct ContactConstraint {
    /// How to recompute the current penetration during positional correction, without re-running
    /// collision detection — the contact pairing and normal are fixed for the step.
    enum Separation {
        case plane(offset: Float)
        case staticBoxTop(top: Float)
        case dynamicPair
    }

    let a: DynamicBodyEntry
    let b: DynamicBodyEntry?
    let key: ContactKey
    let normal: Vector3
    let friction: Float
    let aInverseMass: Float
    let bInverseMass: Float
    let aInverseInertia: simd_float3x3
    let bInverseInertia: simd_float3x3
    var points: [ContactPointState]
    let separation: Separation
    let eventOtherNode: Node?
    let eventPoint: Vector3
    let eventPenetration: Float
}

/// Identifies a contact pair across frames for warm-starting: the dynamic body and either a static
/// collider node or the other dynamic body.
private struct ContactKey: Hashable {
    let a: ObjectIdentifier
    let b: ObjectIdentifier
}

/// A contact point's accumulated impulses carried to the next frame, matched by proximity.
private struct StoredImpulse {
    let point: Vector3
    let normalImpulse: Float
    let tangentImpulse: Float
}

/// Per-contact-point solver state: cached radii/effective masses plus the accumulated impulses that
/// carry across solver iterations.
private struct ContactPointState {
    let point: Vector3
    let radiusA: Vector3
    let radiusB: Vector3
    let normalMass: Float
    let tangent: Vector3
    let tangentMass: Float
    let restitutionBias: Float
    var normalImpulse: Float = 0
    var tangentImpulse: Float = 0
}

private struct BoxFrame {
    let center: Vector3
    let halfExtents: Vector3
    let xAxis: Vector3
    let yAxis: Vector3
    let zAxis: Vector3

    var axes: [Vector3] {
        [xAxis, yAxis, zAxis]
    }

    var vertices: [Vector3] {
        var result: [Vector3] = []
        result.reserveCapacity(8)

        for xSign in [-1.0 as Float, 1.0 as Float] {
            for ySign in [-1.0 as Float, 1.0 as Float] {
                for zSign in [-1.0 as Float, 1.0 as Float] {
                    result.append(
                        center
                            + xAxis * (halfExtents.x * xSign)
                            + yAxis * (halfExtents.y * ySign)
                            + zAxis * (halfExtents.z * zSign)
                    )
                }
            }
        }

        return result
    }

    func supportPoint(along direction: Vector3) -> Vector3 {
        center
            + supportOffset(axis: xAxis, halfExtent: halfExtents.x, direction: direction)
            + supportOffset(axis: yAxis, halfExtent: halfExtents.y, direction: direction)
            + supportOffset(axis: zAxis, halfExtent: halfExtents.z, direction: direction)
    }

    func projectedRadius(along axis: Vector3) -> Float {
        abs(Vector3.dot(axis, xAxis)) * halfExtents.x
            + abs(Vector3.dot(axis, yAxis)) * halfExtents.y
            + abs(Vector3.dot(axis, zAxis)) * halfExtents.z
    }

    func contains(_ point: Vector3, tolerance: Float) -> Bool {
        let local = point - center
        return abs(Vector3.dot(local, xAxis)) <= halfExtents.x + tolerance
            && abs(Vector3.dot(local, yAxis)) <= halfExtents.y + tolerance
            && abs(Vector3.dot(local, zAxis)) <= halfExtents.z + tolerance
    }

    private func supportOffset(axis: Vector3, halfExtent: Float, direction: Vector3) -> Vector3 {
        let projection = Vector3.dot(axis, direction)
        guard abs(projection) > 0.000001 else { return .zero }
        return axis * (projection > 0 ? halfExtent : -halfExtent)
    }
}

private struct ConvexFrame {
    let vertices: [Vector3]
    let faceNormals: [Vector3]

    func supportPoint(along direction: Vector3) -> Vector3 {
        guard var best = vertices.first else { return .zero }
        var bestDot = Vector3.dot(best, direction)
        for vertex in vertices.dropFirst() {
            let dot = Vector3.dot(vertex, direction)
            if dot > bestDot {
                bestDot = dot
                best = vertex
            }
        }
        return best
    }
}

/// World-space convex polyhedron used for general SAT collision.
private struct PolyhedronFrame {
    let center: Vector3
    let vertices: [Vector3]
    let faceNormals: [Vector3]
    let facePoints: [Vector3]
    let edges: [Vector3]

    /// Projection interval onto `axis`, plus the supporting vertex in the `+axis` direction.
    func support(along axis: Vector3) -> (min: Float, max: Float, point: Vector3) {
        var minimum = Float.greatestFiniteMagnitude
        var maximum = -Float.greatestFiniteMagnitude
        var maximumPoint = vertices.first ?? center
        for vertex in vertices {
            let distance = Vector3.dot(vertex, axis)
            if distance < minimum { minimum = distance }
            if distance > maximum { maximum = distance; maximumPoint = vertex }
        }
        return (minimum, maximum, maximumPoint)
    }

    /// Whether `point` is inside (or within `tolerance` of) every face half-space.
    func contains(_ point: Vector3, tolerance: Float) -> Bool {
        for index in faceNormals.indices {
            if Vector3.dot(point - facePoints[index], faceNormals[index]) > tolerance { return false }
        }
        return true
    }
}

private struct BoxBoxContact {
    let normal: Vector3
    let penetration: Float
    let points: [Vector3]

    var point: Vector3 {
        average(points)
    }
}

private struct PlaneContact {
    let penetration: Float
    let points: [Vector3]
    let isStableRestingContact: Bool

    var point: Vector3 {
        average(points)
    }
}

private func absVector(_ value: Vector3) -> Vector3 {
    Vector3(abs(value.x), abs(value.y), abs(value.z))
}

private func simd3(_ value: Vector3) -> simd_float3 {
    simd_float3(value.x, value.y, value.z)
}

private func vector3(_ value: simd_float3) -> Vector3 {
    Vector3(value.x, value.y, value.z)
}

private func average(_ points: [Vector3]) -> Vector3 {
    guard !points.isEmpty else { return .zero }
    let sum = points.reduce(Vector3.zero) { partial, point in
        partial + point
    }
    return sum / Float(points.count)
}

private func clamp(_ value: Float, _ lowerBound: Float, _ upperBound: Float) -> Float {
    min(max(value, lowerBound), upperBound)
}

private func clamped(_ value: Vector3, maximumLength: Float) -> Vector3 {
    guard maximumLength.isFinite, maximumLength > 0 else { return value }
    let length = value.length()
    guard length > maximumLength, length > 0 else { return value }
    return value * (maximumLength / length)
}

private func midpoint(_ first: Float, _ second: Float) -> Float {
    (first + second) * 0.5
}

private func nonZeroDirection(_ direction: Vector3, fallback: Vector3) -> Vector3 {
    direction.length() > 0 ? direction.normalized() : fallback
}

// MARK: - Orientation integration

/// Integrates an Euler (Z·Y·X) orientation by a world-frame angular velocity over `deltaTime`.
///
/// The rotation is composed as a quaternion so the body actually rotates about the world axis its
/// angular-velocity vector names, instead of the rate being added straight into Euler components
/// (which couples the axes and is only ~valid for infinitesimal rotations).
private func integrateOrientation(euler: Vector3, angularVelocity: Vector3, deltaTime: Float) -> Vector3 {
    let speed = angularVelocity.length()
    let angle = speed * deltaTime
    guard angle > 1e-7 else { return euler }

    let axis = simd_float3(angularVelocity.x, angularVelocity.y, angularVelocity.z) / speed
    let delta = simd_quatf(angle: angle, axis: axis)
    let updated = simd_normalize(delta * quaternionFromEulerZYX(euler)) // world-frame rotation on the left
    return eulerZYXFromQuaternion(updated)
}

/// Builds the orientation quaternion for an Euler (Z·Y·X) rotation, matching `Node.modelMatrix`'s
/// `Rz · Ry · Rx` composition.
private func quaternionFromEulerZYX(_ euler: Vector3) -> simd_quatf {
    let qx = simd_quatf(angle: euler.x, axis: simd_float3(1, 0, 0))
    let qy = simd_quatf(angle: euler.y, axis: simd_float3(0, 1, 0))
    let qz = simd_quatf(angle: euler.z, axis: simd_float3(0, 0, 1))
    return qz * qy * qx
}

/// Extracts Euler (Z·Y·X) angles from a quaternion so the result round-trips through
/// `Node.modelMatrix`'s `Rz · Ry · Rx` composition.
private func eulerZYXFromQuaternion(_ quaternion: simd_quatf) -> Vector3 {
    let m = simd_float3x3(quaternion)
    // simd matrices are column-major, so the math-row/col element R[row][col] is m[col][row].
    let r00 = m[0][0]
    let r10 = m[0][1]
    let r20 = m[0][2]
    let r21 = m[1][2]
    let r22 = m[2][2]

    let sinBeta = clamp(-r20, -1, 1)
    let beta = asin(sinBeta)
    let cosBeta = sqrt(max(0, 1 - sinBeta * sinBeta))
    if cosBeta > 1e-5 {
        return Vector3(atan2(r21, r22), beta, atan2(r10, r00))
    }

    // Gimbal lock (|pitch| ≈ 90°): X and Z rotate about the same world axis, so fold them onto X.
    let r01 = m[1][0]
    let r02 = m[2][0]
    return Vector3(atan2(sinBeta * r01, sinBeta * r02), beta, 0)
}

private func project(_ point: Vector3, ontoPlaneNormal normal: Vector3, planeOffset: Float) -> Vector3 {
    point + normal * (planeOffset - Vector3.dot(point, normal))
}

private func reduceContactPoints(_ points: [Vector3], maximumCount: Int) -> [Vector3] {
    guard points.count > maximumCount else { return points }

    let centroid = average(points)
    return Array(points
        .sorted { first, second in
            (first - centroid).length() > (second - centroid).length()
        }
        .prefix(maximumCount))
}

private func safeInverse(_ value: Float) -> Float {
    guard value.isFinite, abs(value) > 0.000001 else { return 0 }
    return 1 / value
}

private func uniqueContactPoints(_ points: [Vector3]) -> [Vector3] {
    var result: [Vector3] = []

    for point in points {
        let isDuplicate = result.contains { existing in
            (existing - point).length() < 0.001
        }
        if !isDuplicate {
            result.append(point)
        }
    }

    return result
}
