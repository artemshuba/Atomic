import Foundation
import simd
import AtomicBase

/// Tuning values for the reference physics world.
public struct PhysicsWorldSettings: Sendable, Equatable {
    /// Contact normal speed below which a resting contact is clamped instead of bouncing forever.
    public var restingVelocityThreshold: Float
    /// Number of constraint solver passes after velocity integration.
    public var solverIterations: Int
    /// Relaxation passes used inside a single contact manifold solve. This runs *per*
    /// ``solverIterations`` pass, so the total manifold passes per contact per step is
    /// `solverIterations * contactManifoldIterations` — keep that product in mind for editor preview
    /// cost. A clamped multi-point normal solve needs several passes to spread the impulse across the
    /// face before friction is applied.
    public var contactManifoldIterations: Int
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
        solverIterations: Int = 4,
        contactManifoldIterations: Int = 8,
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
        self.contactManifoldIterations = max(1, contactManifoldIterations)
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

/// A small reference rigid-body world used by the experimental ``AtomicPhysics`` module.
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

        var dynamicBodies: [DynamicBodyEntry] = []
        var staticColliders: [StaticColliderEntry] = []
        var contactedBodies = Set<ObjectIdentifier>()
        var stableRestingBodies = Set<ObjectIdentifier>()
        collect(from: scene.root, dynamicBodies: &dynamicBodies, staticColliders: &staticColliders)

        for entry in dynamicBodies {
            integrate(entry, deltaTime: context.deltaTime)
        }

        for iteration in 0..<settings.solverIterations {
            let recordsContacts = iteration == 0

            for entry in dynamicBodies {
                resolve(
                    entry,
                    against: staticColliders,
                    recordsContacts: recordsContacts,
                    contactedBodies: &contactedBodies,
                    stableRestingBodies: &stableRestingBodies
                )
            }

            resolveDynamicPairs(
                dynamicBodies,
                recordsContacts: recordsContacts,
                contactedBodies: &contactedBodies,
                stableRestingBodies: &stableRestingBodies
            )
            clampVelocities(dynamicBodies)
        }

        updateSleepState(
            dynamicBodies,
            contactedBodies: contactedBodies,
            stableRestingBodies: stableRestingBodies
        )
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

    private func resolve(
        _ entry: DynamicBodyEntry,
        against staticColliders: [StaticColliderEntry],
        recordsContacts: Bool,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        guard entry.body.isSimulationEnabled, entry.body.bodyType == .dynamic else { return }
        guard !entry.body.isManualTransformActive else { return }

        for staticCollider in staticColliders where !staticCollider.collider.isTrigger {
            switch staticCollider.collider.shape {
            case let .plane(normal, offset):
                resolve(
                    entry,
                    againstPlaneNormal: normal.normalized(),
                    offset: offset,
                    otherNode: staticCollider.node,
                    recordsContacts: recordsContacts,
                    contactedBodies: &contactedBodies,
                    stableRestingBodies: &stableRestingBodies
                )
            case .box:
                resolve(
                    entry,
                    againstStaticBox: staticCollider,
                    recordsContacts: recordsContacts,
                    contactedBodies: &contactedBodies,
                    stableRestingBodies: &stableRestingBodies
                )
            case .sphere:
                break
            }
        }
    }

    private func resolve(
        _ entry: DynamicBodyEntry,
        againstPlaneNormal normal: Vector3,
        offset: Float,
        otherNode: Node,
        recordsContacts: Bool,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        guard normal.length() > 0 else { return }

        guard let contact = planeContact(for: entry, normal: normal, offset: offset) else { return }

        markContacted(entry.body, contactedBodies: &contactedBodies)
        if contact.isStableRestingContact {
            markStableResting(entry.body, stableRestingBodies: &stableRestingBodies)
        }

        entry.node.position = entry.node.position + normal * positionalCorrectionDepth(for: contact.penetration)

        solveStaticManifold(
            entry,
            normal: normal,
            points: contact.points,
            material: entry.collider.material
        )

        if recordsContacts {
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(entry.node),
                otherNodeID: ObjectIdentifier(otherNode),
                point: contact.point,
                normal: normal,
                penetrationDepth: contact.penetration
            ))
        }
    }

    private func resolve(
        _ entry: DynamicBodyEntry,
        againstStaticBox staticCollider: StaticColliderEntry,
        recordsContacts: Bool,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        guard case let .box(staticSize) = staticCollider.collider.shape else { return }

        let dynamicCenter = colliderWorldCenter(node: entry.node, collider: entry.collider)
        let dynamicHalf = halfExtents(for: entry.collider.shape)
        let staticCenter = colliderWorldCenter(node: staticCollider.node, collider: staticCollider.collider)
        let staticHalf = absVector(staticSize) * 0.5

        let overlapsX = abs(dynamicCenter.x - staticCenter.x) <= dynamicHalf.x + staticHalf.x
        let overlapsZ = abs(dynamicCenter.z - staticCenter.z) <= dynamicHalf.z + staticHalf.z
        guard overlapsX, overlapsZ else { return }

        let staticTop = staticCenter.y + staticHalf.y
        let dynamicBottom = dynamicCenter.y - dynamicHalf.y
        guard dynamicBottom < staticTop, dynamicCenter.y >= staticCenter.y else { return }

        markContacted(entry.body, contactedBodies: &contactedBodies)
        markStableResting(entry.body, stableRestingBodies: &stableRestingBodies)
        let penetration = staticTop - dynamicBottom
        entry.node.position.y += positionalCorrectionDepth(for: penetration)
        let normal = Vector3(0, 1, 0)
        let contactPoint = Vector3(
            clamp(dynamicCenter.x, staticCenter.x - staticHalf.x, staticCenter.x + staticHalf.x),
            staticTop,
            clamp(dynamicCenter.z, staticCenter.z - staticHalf.z, staticCenter.z + staticHalf.z)
        )
        applyStaticImpulse(
            to: entry,
            normal: normal,
            contactPoint: contactPoint,
            material: combinedMaterial(entry.collider, staticCollider.collider)
        )

        if recordsContacts {
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(entry.node),
                otherNodeID: ObjectIdentifier(staticCollider.node),
                point: contactPoint,
                normal: normal,
                penetrationDepth: penetration
            ))
        }
    }

    private func resolveDynamicPairs(
        _ entries: [DynamicBodyEntry],
        recordsContacts: Bool,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        guard entries.count > 1 else { return }

        for firstIndex in 0..<entries.count {
            for secondIndex in (firstIndex + 1)..<entries.count {
                resolve(
                    entries[firstIndex],
                    againstDynamic: entries[secondIndex],
                    recordsContacts: recordsContacts,
                    contactedBodies: &contactedBodies,
                    stableRestingBodies: &stableRestingBodies
                )
            }
        }
    }

    private func resolve(
        _ first: DynamicBodyEntry,
        againstDynamic second: DynamicBodyEntry,
        recordsContacts: Bool,
        contactedBodies: inout Set<ObjectIdentifier>,
        stableRestingBodies: inout Set<ObjectIdentifier>
    ) {
        guard !first.collider.isTrigger, !second.collider.isTrigger else { return }

        if isBox(first.collider.shape), isBox(second.collider.shape) {
            guard let contact = boxBoxContact(
                first: first.node,
                firstCollider: first.collider,
                second: second.node,
                secondCollider: second.collider
            ) else { return }

            markContacted(first.body, contactedBodies: &contactedBodies)
            markContacted(second.body, contactedBodies: &contactedBodies)
            markStableDynamicRestingContacts(
                first,
                second,
                contact: contact,
                stableRestingBodies: &stableRestingBodies
            )
            resolveDynamicContact(
                first,
                second,
                contact: contact,
                recordsContacts: recordsContacts
            )
            return
        }

        let firstHalf = halfExtents(for: first.collider.shape)
        let secondHalf = halfExtents(for: second.collider.shape)
        guard hasVolume(firstHalf), hasVolume(secondHalf) else { return }

        let firstCenter = colliderWorldCenter(node: first.node, collider: first.collider)
        let secondCenter = colliderWorldCenter(node: second.node, collider: second.collider)
        let delta = secondCenter - firstCenter
        let overlap = Vector3(
            firstHalf.x + secondHalf.x - abs(delta.x),
            firstHalf.y + secondHalf.y - abs(delta.y),
            firstHalf.z + secondHalf.z - abs(delta.z)
        )
        guard overlap.x > 0, overlap.y > 0, overlap.z > 0 else { return }

        let contact = minimumPenetrationContact(delta: delta, overlap: overlap)
        let contactPoint = contactPointBetweenAABBs(
            firstCenter: firstCenter,
            firstHalf: firstHalf,
            secondCenter: secondCenter,
            secondHalf: secondHalf,
            normal: contact.normal
        )
        markContacted(first.body, contactedBodies: &contactedBodies)
        markContacted(second.body, contactedBodies: &contactedBodies)
        markStableDynamicRestingContacts(
            first,
            second,
            contact: BoxBoxContact(
                normal: contact.normal,
                penetration: contact.penetration,
                points: [contactPoint]
            ),
            stableRestingBodies: &stableRestingBodies
        )
        resolveDynamicContact(
            first,
            second,
            contact: BoxBoxContact(
                normal: contact.normal,
                penetration: contact.penetration,
                points: [contactPoint]
            ),
            recordsContacts: recordsContacts
        )
    }

    private func resolveDynamicContact(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        contact: BoxBoxContact,
        recordsContacts: Bool
    ) {
        wakeSleepingBodiesForContact(first, second, contact: contact)

        let firstInverseMass = inverseMass(for: first.body)
        let secondInverseMass = inverseMass(for: second.body)
        let inverseMassSum = firstInverseMass + secondInverseMass
        guard inverseMassSum > 0 else { return }

        let correctionDepth = positionalCorrectionDepth(for: contact.penetration)
        if correctionDepth > 0 {
            let correction = contact.normal * (correctionDepth / inverseMassSum)
            if firstInverseMass > 0 {
                first.node.position = first.node.position - correction * firstInverseMass
            }
            if secondInverseMass > 0 {
                second.node.position = second.node.position + correction * secondInverseMass
            }
        }

        let contactPoints = contact.points.isEmpty ? [contact.point] : contact.points
        let material = combinedMaterial(first.collider, second.collider)
        solveDynamicManifold(
            first,
            second,
            normal: contact.normal,
            points: contactPoints,
            material: material
        )

        if recordsContacts {
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(first.node),
                otherNodeID: ObjectIdentifier(second.node),
                point: contact.point,
                normal: -contact.normal,
                penetrationDepth: contact.penetration
            ))
        }
    }

    private func applyStaticImpulse(
        to entry: DynamicBodyEntry,
        normal: Vector3,
        contactPoint: Vector3,
        material: PhysicsMaterial
    ) {
        let inverseMass = inverseMass(for: entry.body)
        let inverseInertia = inverseInertia(for: entry.body, collider: entry.collider)
        let bodyCenter = colliderWorldCenter(node: entry.node, collider: entry.collider)
        let radius = contactPoint - bodyCenter
        let denominator = effectiveMassDenominator(
            inverseMass: inverseMass,
            inverseInertia: inverseInertia,
            radius: radius,
            normal: normal
        )
        guard denominator > 0.000001 else { return }

        let contactVelocity = entry.body.linearVelocity + Vector3.cross(entry.body.angularVelocity, radius)
        let normalSpeed = Vector3.dot(contactVelocity, normal)
        var normalImpulseMagnitude: Float = 0
        if normalSpeed < 0 {
            let restitution = abs(normalSpeed) <= settings.restingVelocityThreshold ? 0 : material.restitution
            normalImpulseMagnitude = -((1 + restitution) * normalSpeed) / denominator
            applyStaticImpulseVector(
                normal * normalImpulseMagnitude,
                to: entry,
                radius: radius,
                inverseMass: inverseMass,
                inverseInertia: inverseInertia
            )
        }

        applyStaticFrictionImpulse(
            to: entry,
            normal: normal,
            radius: radius,
            inverseMass: inverseMass,
            inverseInertia: inverseInertia,
            normalImpulseMagnitude: normalImpulseMagnitude,
            material: material
        )
    }

    private func applyStaticFrictionImpulse(
        to entry: DynamicBodyEntry,
        normal: Vector3,
        radius: Vector3,
        inverseMass: Float,
        inverseInertia: Vector3,
        normalImpulseMagnitude: Float,
        material: PhysicsMaterial
    ) {
        guard normalImpulseMagnitude > 0, material.friction > 0 else { return }

        let contactVelocity = entry.body.linearVelocity + Vector3.cross(entry.body.angularVelocity, radius)
        let tangentVelocity = contactVelocity - normal * Vector3.dot(contactVelocity, normal)
        let tangentSpeed = tangentVelocity.length()
        guard tangentSpeed > 0.0001 else { return }

        let tangent = tangentVelocity / tangentSpeed
        let denominator = effectiveMassDenominator(
            inverseMass: inverseMass,
            inverseInertia: inverseInertia,
            radius: radius,
            normal: tangent
        )
        guard denominator > 0.000001 else { return }

        let frictionMagnitude = clamp(
            -tangentSpeed / denominator,
            -normalImpulseMagnitude * material.friction,
            normalImpulseMagnitude * material.friction
        )
        applyStaticImpulseVector(
            tangent * frictionMagnitude,
            to: entry,
            radius: radius,
            inverseMass: inverseMass,
            inverseInertia: inverseInertia
        )
    }

    private func applyStaticImpulseVector(
        _ impulse: Vector3,
        to entry: DynamicBodyEntry,
        radius: Vector3,
        inverseMass: Float,
        inverseInertia: Vector3
    ) {
        if inverseMass > 0 {
            entry.body.linearVelocity = entry.body.linearVelocity + impulse * inverseMass
        }
        entry.body.angularVelocity = entry.body.angularVelocity
            + componentMultiply(Vector3.cross(radius, impulse), inverseInertia)
    }

    private var manifoldSolverIterations: Int { settings.contactManifoldIterations }

    /// Resolves a dynamic body against a static support with an accumulated-impulse manifold solve.
    ///
    /// Normal impulses are accumulated and clamped non-negative per contact point, and friction is
    /// bounded by the Coulomb cone of each point's accumulated normal impulse. Keeping every manifold
    /// point (instead of collapsing to the centroid) lets the normal impulses shift toward the leading
    /// edge as the body begins to tip — the counter-torque that stops a flat body from spinning up
    /// under a tangential load.
    private func solveStaticManifold(
        _ entry: DynamicBodyEntry,
        normal: Vector3,
        points: [Vector3],
        material: PhysicsMaterial
    ) {
        guard !points.isEmpty else { return }

        let inverseMass = inverseMass(for: entry.body)
        let inverseInertiaWorld = worldInverseInertia(entry)
        let center = colliderWorldCenter(node: entry.node, collider: entry.collider)

        var radii: [Vector3] = []
        var normalMass: [Float] = []
        var tangentMass: [Float] = []
        var tangents: [Vector3] = []
        var restitutionBias: [Float] = []
        radii.reserveCapacity(points.count)

        for point in points {
            let radius = point - center
            radii.append(radius)
            normalMass.append(inverseMass + angularContactMass(inverseInertiaWorld, radius: radius, direction: normal))

            let velocity = contactVelocity(entry.body, radius: radius)
            let approachSpeed = Vector3.dot(velocity, normal)
            let restitution = -approachSpeed > settings.restingVelocityThreshold ? material.restitution : 0
            restitutionBias.append(restitution * approachSpeed)

            let tangentVelocity = velocity - normal * approachSpeed
            let tangentSpeed = tangentVelocity.length()
            let tangent = tangentSpeed > 1e-6 ? tangentVelocity / tangentSpeed : .zero
            tangents.append(tangent)
            tangentMass.append(tangent == .zero ? 0 : inverseMass + angularContactMass(inverseInertiaWorld, radius: radius, direction: tangent))
        }

        var normalImpulse = [Float](repeating: 0, count: points.count)
        var tangentImpulse = [Float](repeating: 0, count: points.count)

        for _ in 0..<manifoldSolverIterations {
            for index in points.indices where normalMass[index] > 1e-9 {
                let radius = radii[index]
                let speed = Vector3.dot(contactVelocity(entry.body, radius: radius), normal)
                var delta = -(speed + restitutionBias[index]) / normalMass[index]
                let updated = max(0, normalImpulse[index] + delta)
                delta = updated - normalImpulse[index]
                normalImpulse[index] = updated
                applyContactImpulse(entry, impulse: normal * delta, radius: radius,
                                    inverseMass: inverseMass, inverseInertia: inverseInertiaWorld)
            }

            guard material.friction > 0 else { continue }

            for index in points.indices where tangentMass[index] > 1e-9 {
                let radius = radii[index]
                let tangent = tangents[index]
                let speed = Vector3.dot(contactVelocity(entry.body, radius: radius), tangent)
                var delta = -speed / tangentMass[index]
                let limit = material.friction * normalImpulse[index]
                let updated = clamp(tangentImpulse[index] + delta, -limit, limit)
                delta = updated - tangentImpulse[index]
                tangentImpulse[index] = updated
                applyContactImpulse(entry, impulse: tangent * delta, radius: radius,
                                    inverseMass: inverseMass, inverseInertia: inverseInertiaWorld)
            }
        }
    }

    /// Resolves a pair of dynamic bodies with the same accumulated-impulse manifold solve, where the
    /// `normal` points from `first` toward `second` (so a positive impulse separates them).
    private func solveDynamicManifold(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        normal: Vector3,
        points: [Vector3],
        material: PhysicsMaterial
    ) {
        guard !points.isEmpty else { return }

        let firstInverseMass = inverseMass(for: first.body)
        let secondInverseMass = inverseMass(for: second.body)
        guard firstInverseMass + secondInverseMass > 0 else { return }

        let firstInverseInertia = worldInverseInertia(first)
        let secondInverseInertia = worldInverseInertia(second)
        let firstCenter = colliderWorldCenter(node: first.node, collider: first.collider)
        let secondCenter = colliderWorldCenter(node: second.node, collider: second.collider)

        var firstRadii: [Vector3] = []
        var secondRadii: [Vector3] = []
        var normalMass: [Float] = []
        var tangentMass: [Float] = []
        var tangents: [Vector3] = []
        var restitutionBias: [Float] = []

        for point in points {
            let radiusFirst = point - firstCenter
            let radiusSecond = point - secondCenter
            firstRadii.append(radiusFirst)
            secondRadii.append(radiusSecond)

            normalMass.append(firstInverseMass + secondInverseMass
                + angularContactMass(firstInverseInertia, radius: radiusFirst, direction: normal)
                + angularContactMass(secondInverseInertia, radius: radiusSecond, direction: normal))

            let relative = relativeContactVelocity(first, second, firstRadius: radiusFirst, secondRadius: radiusSecond)
            let approachSpeed = Vector3.dot(relative, normal)
            let restitution = -approachSpeed > settings.restingVelocityThreshold ? material.restitution : 0
            restitutionBias.append(restitution * approachSpeed)

            let tangentVelocity = relative - normal * approachSpeed
            let tangentSpeed = tangentVelocity.length()
            let tangent = tangentSpeed > 1e-6 ? tangentVelocity / tangentSpeed : .zero
            tangents.append(tangent)
            tangentMass.append(tangent == .zero ? 0 : firstInverseMass + secondInverseMass
                + angularContactMass(firstInverseInertia, radius: radiusFirst, direction: tangent)
                + angularContactMass(secondInverseInertia, radius: radiusSecond, direction: tangent))
        }

        var normalImpulse = [Float](repeating: 0, count: points.count)
        var tangentImpulse = [Float](repeating: 0, count: points.count)

        for _ in 0..<manifoldSolverIterations {
            for index in points.indices where normalMass[index] > 1e-9 {
                let relative = relativeContactVelocity(first, second, firstRadius: firstRadii[index], secondRadius: secondRadii[index])
                let speed = Vector3.dot(relative, normal)
                var delta = -(speed + restitutionBias[index]) / normalMass[index]
                let updated = max(0, normalImpulse[index] + delta)
                delta = updated - normalImpulse[index]
                normalImpulse[index] = updated
                applyDynamicContactImpulse(first, second, impulse: normal * delta,
                                           firstRadius: firstRadii[index], secondRadius: secondRadii[index],
                                           firstInverseMass: firstInverseMass, secondInverseMass: secondInverseMass,
                                           firstInverseInertia: firstInverseInertia, secondInverseInertia: secondInverseInertia)
            }

            guard material.friction > 0 else { continue }

            for index in points.indices where tangentMass[index] > 1e-9 {
                let tangent = tangents[index]
                let relative = relativeContactVelocity(first, second, firstRadius: firstRadii[index], secondRadius: secondRadii[index])
                let speed = Vector3.dot(relative, tangent)
                var delta = -speed / tangentMass[index]
                let limit = material.friction * normalImpulse[index]
                let updated = clamp(tangentImpulse[index] + delta, -limit, limit)
                delta = updated - tangentImpulse[index]
                tangentImpulse[index] = updated
                applyDynamicContactImpulse(first, second, impulse: tangent * delta,
                                           firstRadius: firstRadii[index], secondRadius: secondRadii[index],
                                           firstInverseMass: firstInverseMass, secondInverseMass: secondInverseMass,
                                           firstInverseInertia: firstInverseInertia, secondInverseInertia: secondInverseInertia)
            }
        }
    }

    private func contactVelocity(_ body: RigidBodyComponent, radius: Vector3) -> Vector3 {
        body.linearVelocity + Vector3.cross(body.angularVelocity, radius)
    }

    private func relativeContactVelocity(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        firstRadius: Vector3,
        secondRadius: Vector3
    ) -> Vector3 {
        contactVelocity(second.body, radius: secondRadius) - contactVelocity(first.body, radius: firstRadius)
    }

    private func applyContactImpulse(
        _ entry: DynamicBodyEntry,
        impulse: Vector3,
        radius: Vector3,
        inverseMass: Float,
        inverseInertia: simd_float3x3
    ) {
        if inverseMass > 0 {
            entry.body.linearVelocity = entry.body.linearVelocity + impulse * inverseMass
        }
        let angular = inverseInertia * simd3(Vector3.cross(radius, impulse))
        entry.body.angularVelocity = entry.body.angularVelocity + vector3(angular)
    }

    private func applyDynamicContactImpulse(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        impulse: Vector3,
        firstRadius: Vector3,
        secondRadius: Vector3,
        firstInverseMass: Float,
        secondInverseMass: Float,
        firstInverseInertia: simd_float3x3,
        secondInverseInertia: simd_float3x3
    ) {
        if firstInverseMass > 0 {
            first.body.linearVelocity = first.body.linearVelocity - impulse * firstInverseMass
        }
        if secondInverseMass > 0 {
            second.body.linearVelocity = second.body.linearVelocity + impulse * secondInverseMass
        }
        first.body.angularVelocity = first.body.angularVelocity
            - vector3(firstInverseInertia * simd3(Vector3.cross(firstRadius, impulse)))
        second.body.angularVelocity = second.body.angularVelocity
            + vector3(secondInverseInertia * simd3(Vector3.cross(secondRadius, impulse)))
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
        case .plane:
            return .zero
        }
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

        for vertex in first.vertices where second.contains(vertex, tolerance: 0.001) {
            points.append(project(vertex, ontoPlaneNormal: normal, planeOffset: contactPlane))
        }

        for vertex in second.vertices where first.contains(vertex, tolerance: 0.001) {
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
        (
            x: nonZeroDirection(node.worldDirection(local: Vector3(1, 0, 0)), fallback: Vector3(1, 0, 0)),
            y: nonZeroDirection(node.worldDirection(local: Vector3(0, 1, 0)), fallback: Vector3(0, 1, 0)),
            z: nonZeroDirection(node.worldDirection(local: Vector3(0, 0, 1)), fallback: Vector3(0, 0, 1))
        )
    }

    private func isBox(_ shape: CollisionShape) -> Bool {
        if case .box = shape {
            return true
        }
        return false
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

    private func effectiveMassDenominator(
        inverseMass: Float,
        inverseInertia: Vector3,
        radius: Vector3,
        normal: Vector3
    ) -> Float {
        inverseMass + angularEffectiveMass(inverseInertia: inverseInertia, radius: radius, normal: normal)
    }

    private func angularEffectiveMass(inverseInertia: Vector3, radius: Vector3, normal: Vector3) -> Float {
        let angularAxis = Vector3.cross(radius, normal)
        let angularVelocityChange = componentMultiply(angularAxis, inverseInertia)
        return Vector3.dot(Vector3.cross(angularVelocityChange, radius), normal)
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

private func componentMultiply(_ lhs: Vector3, _ rhs: Vector3) -> Vector3 {
    Vector3(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z)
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
