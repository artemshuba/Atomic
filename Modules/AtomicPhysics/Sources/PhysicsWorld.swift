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

    public init(
        restingVelocityThreshold: Float = 0.08,
        solverIterations: Int = 4,
        penetrationSlop: Float = 0,
        maximumPositionCorrection: Float = 0.25,
        maximumLinearSpeed: Float = 80,
        maximumAngularSpeed: Float = 8
    ) {
        self.restingVelocityThreshold = max(0, restingVelocityThreshold)
        self.solverIterations = max(1, solverIterations)
        self.penetrationSlop = max(0, penetrationSlop)
        self.maximumPositionCorrection = max(0, maximumPositionCorrection)
        self.maximumLinearSpeed = max(0, maximumLinearSpeed)
        self.maximumAngularSpeed = max(0, maximumAngularSpeed)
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
        collect(from: scene.root, dynamicBodies: &dynamicBodies, staticColliders: &staticColliders)

        for entry in dynamicBodies {
            integrate(entry, deltaTime: context.deltaTime)
        }

        for iteration in 0..<settings.solverIterations {
            let recordsContacts = iteration == 0

            for entry in dynamicBodies {
                resolve(entry, against: staticColliders, recordsContacts: recordsContacts)
            }

            resolveDynamicPairs(dynamicBodies, recordsContacts: recordsContacts)
            clampVelocities(dynamicBodies)
        }
    }

    private func integrate(_ entry: DynamicBodyEntry, deltaTime: Float) {
        guard entry.body.isSimulationEnabled, entry.body.bodyType == .dynamic else { return }
        guard !entry.body.isManualTransformActive else {
            entry.body.updateManualTransform()
            return
        }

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
        recordsContacts: Bool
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
                    recordsContacts: recordsContacts
                )
            case .box:
                resolve(entry, againstStaticBox: staticCollider, recordsContacts: recordsContacts)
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
        recordsContacts: Bool
    ) {
        guard normal.length() > 0 else { return }

        let bodyCenter = entry.node.position + entry.collider.center
        let supportRadius = supportRadiusAlongNormal(entry.collider.shape, normal: normal)
        let signedDistance = Vector3.dot(normal, bodyCenter) - offset - supportRadius
        guard signedDistance < 0 else { return }

        let penetration = -signedDistance
        let contactPoint = bodyCenter - normal * (supportRadius + signedDistance)
        entry.node.position = entry.node.position + normal * positionalCorrectionDepth(for: penetration)
        applyStaticImpulse(
            to: entry,
            normal: normal,
            contactPoint: contactPoint,
            material: entry.collider.material
        )

        if recordsContacts {
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(entry.node),
                otherNodeID: ObjectIdentifier(otherNode),
                point: contactPoint,
                normal: normal,
                penetrationDepth: penetration
            ))
        }
    }

    private func resolve(
        _ entry: DynamicBodyEntry,
        againstStaticBox staticCollider: StaticColliderEntry,
        recordsContacts: Bool
    ) {
        guard case let .box(staticSize) = staticCollider.collider.shape else { return }

        let dynamicCenter = entry.node.position + entry.collider.center
        let dynamicHalf = halfExtents(for: entry.collider.shape)
        let staticCenter = staticCollider.node.position + staticCollider.collider.center
        let staticHalf = absVector(staticSize) * 0.5

        let overlapsX = abs(dynamicCenter.x - staticCenter.x) <= dynamicHalf.x + staticHalf.x
        let overlapsZ = abs(dynamicCenter.z - staticCenter.z) <= dynamicHalf.z + staticHalf.z
        guard overlapsX, overlapsZ else { return }

        let staticTop = staticCenter.y + staticHalf.y
        let dynamicBottom = dynamicCenter.y - dynamicHalf.y
        guard dynamicBottom < staticTop, dynamicCenter.y >= staticCenter.y else { return }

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

    private func resolveDynamicPairs(_ entries: [DynamicBodyEntry], recordsContacts: Bool) {
        guard entries.count > 1 else { return }

        for firstIndex in 0..<entries.count {
            for secondIndex in (firstIndex + 1)..<entries.count {
                resolve(entries[firstIndex], againstDynamic: entries[secondIndex], recordsContacts: recordsContacts)
            }
        }
    }

    private func resolve(
        _ first: DynamicBodyEntry,
        againstDynamic second: DynamicBodyEntry,
        recordsContacts: Bool
    ) {
        guard !first.collider.isTrigger, !second.collider.isTrigger else { return }

        let firstInverseMass = inverseMass(for: first.body)
        let secondInverseMass = inverseMass(for: second.body)
        let inverseMassSum = firstInverseMass + secondInverseMass
        guard inverseMassSum > 0 else { return }

        let firstHalf = halfExtents(for: first.collider.shape)
        let secondHalf = halfExtents(for: second.collider.shape)
        guard hasVolume(firstHalf), hasVolume(secondHalf) else { return }

        let firstCenter = first.node.position + first.collider.center
        let secondCenter = second.node.position + second.collider.center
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

        applyImpulse(
            first,
            second,
            normal: contact.normal,
            contactPoint: contactPoint,
            material: combinedMaterial(first.collider, second.collider),
            firstInverseMass: firstInverseMass,
            secondInverseMass: secondInverseMass
        )

        if recordsContacts {
            contactEvents.append(PhysicsContactEvent(
                bodyNodeID: ObjectIdentifier(first.node),
                otherNodeID: ObjectIdentifier(second.node),
                point: contactPoint,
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
        let bodyCenter = entry.node.position + entry.collider.center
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
        let firstRadius = contactPoint - (first.node.position + first.collider.center)
        let secondRadius = contactPoint - (second.node.position + second.collider.center)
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

    private func supportRadiusAlongNormal(_ shape: CollisionShape, normal: Vector3) -> Float {
        switch shape {
        case let .sphere(radius):
            return max(0, radius)
        case let .box(size):
            let half = absVector(size) * 0.5
            return abs(normal.x) * half.x + abs(normal.y) * half.y + abs(normal.z) * half.z
        case .plane:
            return 0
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

    private func inverseMass(for body: RigidBodyComponent) -> Float {
        guard body.bodyType == .dynamic, body.isSimulationEnabled, !body.isManualTransformActive else {
            return 0
        }

        return 1 / max(body.mass, 0.0001)
    }

    private func inverseInertia(for body: RigidBodyComponent, collider: ColliderComponent) -> Vector3 {
        guard body.bodyType == .dynamic, body.isSimulationEnabled, !body.isManualTransformActive else {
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

private func absVector(_ value: Vector3) -> Vector3 {
    Vector3(abs(value.x), abs(value.y), abs(value.z))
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

private func safeInverse(_ value: Float) -> Float {
    guard value.isFinite, abs(value) > 0.000001 else { return 0 }
    return 1 / value
}
