import Foundation
import AtomicBase

/// Tuning values for the reference physics world.
public struct PhysicsWorldSettings: Sendable, Equatable {
    /// Vertical speed below which a resting contact is clamped to zero instead of bouncing forever.
    public var restingVelocityThreshold: Float

    public init(restingVelocityThreshold: Float = 0.08) {
        self.restingVelocityThreshold = max(0, restingVelocityThreshold)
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

        for entry in dynamicBodies {
            resolve(entry, against: staticColliders)
        }

        resolveDynamicPairs(dynamicBodies)
    }

    private func integrate(_ entry: DynamicBodyEntry, deltaTime: Float) {
        guard entry.body.isSimulationEnabled, entry.body.bodyType == .dynamic else { return }
        guard !entry.body.isManualTransformActive else {
            entry.body.updateManualTransform()
            return
        }

        entry.body.integrateVelocity(gravity: gravity, deltaTime: deltaTime)
        let dampingFactor = max(0, 1 - entry.body.linearDamping * deltaTime)
        entry.body.linearVelocity = entry.body.linearVelocity * dampingFactor
        entry.node.position = entry.node.position + entry.body.linearVelocity * deltaTime
    }

    private func resolve(_ entry: DynamicBodyEntry, against staticColliders: [StaticColliderEntry]) {
        guard entry.body.isSimulationEnabled, entry.body.bodyType == .dynamic else { return }
        guard !entry.body.isManualTransformActive else { return }

        for staticCollider in staticColliders where !staticCollider.collider.isTrigger {
            switch staticCollider.collider.shape {
            case let .plane(normal, offset):
                resolve(entry, againstPlaneNormal: normal.normalized(), offset: offset, otherNode: staticCollider.node)
            case .box:
                resolve(entry, againstStaticBox: staticCollider)
            case .sphere:
                break
            }
        }
    }

    private func resolve(
        _ entry: DynamicBodyEntry,
        againstPlaneNormal normal: Vector3,
        offset: Float,
        otherNode: Node
    ) {
        guard normal.length() > 0 else { return }

        let bodyCenter = entry.node.position + entry.collider.center
        let supportRadius = supportRadiusAlongNormal(entry.collider.shape, normal: normal)
        let signedDistance = Vector3.dot(normal, bodyCenter) - offset - supportRadius
        guard signedDistance < 0 else { return }

        let penetration = -signedDistance
        entry.node.position = entry.node.position + normal * penetration
        applyBounce(to: entry.body, normal: normal, material: entry.collider.material)

        contactEvents.append(PhysicsContactEvent(
            bodyNodeID: ObjectIdentifier(entry.node),
            otherNodeID: ObjectIdentifier(otherNode),
            point: bodyCenter - normal * supportRadius,
            normal: normal,
            penetrationDepth: penetration
        ))
    }

    private func resolve(_ entry: DynamicBodyEntry, againstStaticBox staticCollider: StaticColliderEntry) {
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
        entry.node.position.y += penetration
        let normal = Vector3(0, 1, 0)
        applyBounce(to: entry.body, normal: normal, material: combinedMaterial(entry.collider, staticCollider.collider))

        contactEvents.append(PhysicsContactEvent(
            bodyNodeID: ObjectIdentifier(entry.node),
            otherNodeID: ObjectIdentifier(staticCollider.node),
            point: Vector3(dynamicCenter.x, staticTop, dynamicCenter.z),
            normal: normal,
            penetrationDepth: penetration
        ))
    }

    private func resolveDynamicPairs(_ entries: [DynamicBodyEntry]) {
        guard entries.count > 1 else { return }

        for firstIndex in 0..<entries.count {
            for secondIndex in (firstIndex + 1)..<entries.count {
                resolve(entries[firstIndex], againstDynamic: entries[secondIndex])
            }
        }
    }

    private func resolve(_ first: DynamicBodyEntry, againstDynamic second: DynamicBodyEntry) {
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
        let correction = contact.normal * (contact.penetration / inverseMassSum)
        if firstInverseMass > 0 {
            first.node.position = first.node.position - correction * firstInverseMass
        }
        if secondInverseMass > 0 {
            second.node.position = second.node.position + correction * secondInverseMass
        }

        applyImpulse(
            first.body,
            second.body,
            normal: contact.normal,
            material: combinedMaterial(first.collider, second.collider),
            firstInverseMass: firstInverseMass,
            secondInverseMass: secondInverseMass
        )

        contactEvents.append(PhysicsContactEvent(
            bodyNodeID: ObjectIdentifier(first.node),
            otherNodeID: ObjectIdentifier(second.node),
            point: firstCenter + contact.normal * supportRadiusAlongNormal(first.collider.shape, normal: contact.normal),
            normal: -contact.normal,
            penetrationDepth: contact.penetration
        ))
    }

    private func applyBounce(to body: RigidBodyComponent, normal: Vector3, material: PhysicsMaterial) {
        let normalSpeed = Vector3.dot(body.linearVelocity, normal)
        guard normalSpeed < 0 else { return }

        if abs(normalSpeed) <= settings.restingVelocityThreshold {
            body.linearVelocity = body.linearVelocity - normal * normalSpeed
        } else {
            body.linearVelocity = body.linearVelocity - normal * ((1 + material.restitution) * normalSpeed)
        }
    }

    private func applyImpulse(
        _ first: RigidBodyComponent,
        _ second: RigidBodyComponent,
        normal: Vector3,
        material: PhysicsMaterial,
        firstInverseMass: Float,
        secondInverseMass: Float
    ) {
        let inverseMassSum = firstInverseMass + secondInverseMass
        guard inverseMassSum > 0 else { return }

        let relativeVelocity = second.linearVelocity - first.linearVelocity
        let normalSpeed = Vector3.dot(relativeVelocity, normal)
        guard normalSpeed < 0 else { return }

        let restitution = abs(normalSpeed) <= settings.restingVelocityThreshold ? 0 : material.restitution
        let impulseMagnitude = -((1 + restitution) * normalSpeed) / inverseMassSum
        let impulse = normal * impulseMagnitude

        if firstInverseMass > 0 {
            first.linearVelocity = first.linearVelocity - impulse * firstInverseMass
        }
        if secondInverseMass > 0 {
            second.linearVelocity = second.linearVelocity + impulse * secondInverseMass
        }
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

    private func inverseMass(for body: RigidBodyComponent) -> Float {
        guard body.bodyType == .dynamic, body.isSimulationEnabled, !body.isManualTransformActive else {
            return 0
        }

        return 1 / max(body.mass, 0.0001)
    }

    private func hasVolume(_ halfExtents: Vector3) -> Bool {
        halfExtents.x > 0 && halfExtents.y > 0 && halfExtents.z > 0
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
