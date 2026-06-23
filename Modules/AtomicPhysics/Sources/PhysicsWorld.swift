import Foundation
import AtomicBase

/// Tuning values for the reference physics world.
public struct PhysicsWorldSettings: Sendable, Equatable {
    /// Contact normal speed below which a resting contact is clamped instead of bouncing forever.
    public var restingVelocityThreshold: Float
    /// Number of constraint solver passes after velocity integration.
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
    /// Minimum box-axis alignment with a support normal before a contact can be considered stable.
    public var stableRestingAxisAlignment: Float
    /// Plane-contact tolerance used only after a box is close enough to a stable face rest.
    public var stableRestingContactTolerance: Float
    /// Plane-contact tolerance used while a box is still tipping or settling.
    public var activeContactTolerance: Float

    public init(
        restingVelocityThreshold: Float = 0.5,
        solverIterations: Int = 4,
        penetrationSlop: Float = 0,
        maximumPositionCorrection: Float = 0.25,
        maximumLinearSpeed: Float = 80,
        maximumAngularSpeed: Float = 8,
        sleepLinearVelocityThreshold: Float = 0.08,
        sleepAngularVelocityThreshold: Float = 0.25,
        sleepDelayFrames: Int = 12,
        sleepWakeVelocityThreshold: Float = 0.25,
        stableRestingAxisAlignment: Float = 0.9999,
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
        entry.node.rotation = entry.node.rotation + entry.body.angularVelocity * deltaTime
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

        let impulsePoints = contact.isStableRestingContact ? [contact.point] : contact.points
        for contactPoint in impulsePoints {
            applyStaticImpulse(
                to: entry,
                normal: normal,
                contactPoint: contactPoint,
                material: entry.collider.material
            )
        }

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
        // Until impulses are accumulated per contact point, solve the normal response at the
        // manifold centroid to avoid sequential corner impulses injecting artificial torque.
        let impulsePoints = contactPoints.count > 1 ? [contact.point] : contactPoints
        for contactPoint in impulsePoints {
            applyImpulse(
                first,
                second,
                normal: contact.normal,
                contactPoint: contactPoint,
                material: material,
                firstInverseMass: firstInverseMass,
                secondInverseMass: secondInverseMass
            )
        }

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

    private func applyImpulse(
        _ first: DynamicBodyEntry,
        _ second: DynamicBodyEntry,
        normal: Vector3,
        contactPoint: Vector3,
        material: PhysicsMaterial,
        firstInverseMass: Float,
        secondInverseMass: Float
    ) {
        let firstInverseInertia = inverseInertia(for: first.body, collider: first.collider)
        let secondInverseInertia = inverseInertia(for: second.body, collider: second.collider)
        let firstRadius = contactPoint - colliderWorldCenter(node: first.node, collider: first.collider)
        let secondRadius = contactPoint - colliderWorldCenter(node: second.node, collider: second.collider)
        let denominator = firstInverseMass
            + secondInverseMass
            + angularEffectiveMass(inverseInertia: firstInverseInertia, radius: firstRadius, normal: normal)
            + angularEffectiveMass(inverseInertia: secondInverseInertia, radius: secondRadius, normal: normal)
        guard denominator > 0.000001 else { return }

        let firstContactVelocity = first.body.linearVelocity + Vector3.cross(first.body.angularVelocity, firstRadius)
        let secondContactVelocity = second.body.linearVelocity + Vector3.cross(second.body.angularVelocity, secondRadius)
        let relativeVelocity = secondContactVelocity - firstContactVelocity
        let normalSpeed = Vector3.dot(relativeVelocity, normal)
        var normalImpulseMagnitude: Float = 0
        if normalSpeed < 0 {
            let restitution = abs(normalSpeed) <= settings.restingVelocityThreshold ? 0 : material.restitution
            normalImpulseMagnitude = -((1 + restitution) * normalSpeed) / denominator
            applyDynamicImpulseVector(
                normal * normalImpulseMagnitude,
                first: first,
                second: second,
                firstRadius: firstRadius,
                secondRadius: secondRadius,
                firstInverseMass: firstInverseMass,
                secondInverseMass: secondInverseMass,
                firstInverseInertia: firstInverseInertia,
                secondInverseInertia: secondInverseInertia
            )
        }

        applyDynamicFrictionImpulse(
            first: first,
            second: second,
            normal: normal,
            firstRadius: firstRadius,
            secondRadius: secondRadius,
            firstInverseMass: firstInverseMass,
            secondInverseMass: secondInverseMass,
            firstInverseInertia: firstInverseInertia,
            secondInverseInertia: secondInverseInertia,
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

    private func applyDynamicFrictionImpulse(
        first: DynamicBodyEntry,
        second: DynamicBodyEntry,
        normal: Vector3,
        firstRadius: Vector3,
        secondRadius: Vector3,
        firstInverseMass: Float,
        secondInverseMass: Float,
        firstInverseInertia: Vector3,
        secondInverseInertia: Vector3,
        normalImpulseMagnitude: Float,
        material: PhysicsMaterial
    ) {
        guard normalImpulseMagnitude > 0, material.friction > 0 else { return }

        let firstContactVelocity = first.body.linearVelocity + Vector3.cross(first.body.angularVelocity, firstRadius)
        let secondContactVelocity = second.body.linearVelocity + Vector3.cross(second.body.angularVelocity, secondRadius)
        let relativeVelocity = secondContactVelocity - firstContactVelocity
        let tangentVelocity = relativeVelocity - normal * Vector3.dot(relativeVelocity, normal)
        let tangentSpeed = tangentVelocity.length()
        guard tangentSpeed > 0.0001 else { return }

        let tangent = tangentVelocity / tangentSpeed
        let denominator = firstInverseMass
            + secondInverseMass
            + angularEffectiveMass(inverseInertia: firstInverseInertia, radius: firstRadius, normal: tangent)
            + angularEffectiveMass(inverseInertia: secondInverseInertia, radius: secondRadius, normal: tangent)
        guard denominator > 0.000001 else { return }

        let frictionMagnitude = clamp(
            -tangentSpeed / denominator,
            -normalImpulseMagnitude * material.friction,
            normalImpulseMagnitude * material.friction
        )
        applyDynamicImpulseVector(
            tangent * frictionMagnitude,
            first: first,
            second: second,
            firstRadius: firstRadius,
            secondRadius: secondRadius,
            firstInverseMass: firstInverseMass,
            secondInverseMass: secondInverseMass,
            firstInverseInertia: firstInverseInertia,
            secondInverseInertia: secondInverseInertia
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

    private func applyDynamicImpulseVector(
        _ impulse: Vector3,
        first: DynamicBodyEntry,
        second: DynamicBodyEntry,
        firstRadius: Vector3,
        secondRadius: Vector3,
        firstInverseMass: Float,
        secondInverseMass: Float,
        firstInverseInertia: Vector3,
        secondInverseInertia: Vector3
    ) {
        if firstInverseMass > 0 {
            first.body.linearVelocity = first.body.linearVelocity - impulse * firstInverseMass
        }
        if secondInverseMass > 0 {
            second.body.linearVelocity = second.body.linearVelocity + impulse * secondInverseMass
        }
        first.body.angularVelocity = first.body.angularVelocity
            - componentMultiply(Vector3.cross(firstRadius, impulse), firstInverseInertia)
        second.body.angularVelocity = second.body.angularVelocity
            + componentMultiply(Vector3.cross(secondRadius, impulse), secondInverseInertia)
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
