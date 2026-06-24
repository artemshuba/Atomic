import AtomicBase
import AtomicGravity

/// Reacts to contacts and shatters fracturable bodies, fully decoupled from the physics solver.
///
/// It runs in ``SceneSystemPhase/postSimulation``, reads the scene's contact bus (which the
/// rigid-body system populated in ``SceneSystemPhase/simulation``), and when a node carrying a
/// ``FractureComponent`` is hit harder than its threshold it removes the intact body and spawns the
/// baked convex chunks as ordinary rigid bodies. Physics picks them up next step with no special
/// casing — neither module references the other.
@MainActor
public final class DestructionSystem: SceneSystem {
    public let phase: SceneSystemPhase = .postSimulation
    /// Lets a host pause destruction without removing the system.
    public var isEnabled: Bool

    public init(isEnabled: Bool = true) {
        self.isEnabled = isEnabled
    }

    public func update(scene: Scene, context: SceneUpdateContext) {
        guard isEnabled, !scene.contactEvents.isEmpty else { return }

        // Strongest impact this step per fracturable node.
        var strongest: [ObjectIdentifier: Impact] = [:]
        for event in scene.contactEvents {
            record(event.nodeA, impulse: event.impulse, point: event.point, into: &strongest)
            record(event.nodeB, impulse: event.impulse, point: event.point, into: &strongest)
        }

        for impact in strongest.values {
            guard let component = impact.node.getComponent(FractureComponent.self),
                  !component.hasFractured,
                  impact.impulse >= component.profile.impactThreshold else {
                continue
            }
            fracture(impact.node, component, at: impact.point, scene: scene)
        }
    }

    // MARK: - Private

    private struct Impact {
        let node: Node
        let impulse: Float
        let point: Vector3
    }

    private func record(
        _ node: Node?,
        impulse: Float,
        point: Vector3,
        into strongest: inout [ObjectIdentifier: Impact]
    ) {
        guard let node,
              let component = node.getComponent(FractureComponent.self),
              !component.hasFractured else {
            return
        }
        let id = ObjectIdentifier(node)
        if let existing = strongest[id], existing.impulse >= impulse { return }
        strongest[id] = Impact(node: node, impulse: impulse, point: point)
    }

    private func fracture(_ node: Node, _ component: FractureComponent, at impactPoint: Vector3, scene: Scene) {
        component.markFractured()

        let parent = node.parent ?? scene.root
        let basePosition = node.position
        let baseRotation = node.rotation
        let sourceBody = node.getComponent(RigidBodyComponent.self)
        let inheritedLinear = sourceBody?.linearVelocity ?? .zero
        let inheritedAngular = sourceBody?.angularVelocity ?? .zero

        let renderMaterial = BasicMaterial(color: component.profile.chunkColor, roughness: 0.3)
        let physicsMaterial = PhysicsMaterial(
            friction: component.profile.chunkFriction,
            restitution: component.profile.chunkRestitution
        )

        node.removeFromParent()

        for (index, chunk) in component.chunks.enumerated() {
            let worldCenter = basePosition + rotate(chunk.localCenter, euler: baseRotation)

            let shard = Node(name: "\(node.name) Shard \(index + 1)")
            shard.position = worldCenter
            shard.rotation = baseRotation
            shard.addComponent(MeshComponent(mesh: chunk.mesh, material: renderMaterial))

            let mass = max(0.02, chunk.volume * component.profile.chunkDensity)
            let body = RigidBodyComponent(
                mass: mass,
                linearVelocity: inheritedLinear,
                angularVelocity: inheritedAngular,
                linearDamping: 0.02,
                angularDamping: 0.05
            )
            let outward = worldCenter - impactPoint
            let direction = outward.length() > 1e-4 ? outward.normalized() : Vector3(0, 1, 0)
            body.applyImpulse(direction * (component.profile.explodeSpeed * mass))
            shard.addComponent(body)
            shard.addComponent(ColliderComponent(shape: .convexHull(chunk.hull), material: physicsMaterial))

            parent.addChild(shard)
        }
    }

    /// Rotates a vector by an Euler (Z·Y·X) orientation, matching `Node.modelMatrix`.
    private func rotate(_ vector: Vector3, euler: Vector3) -> Vector3 {
        let rotation = Matrix4x4.rotationZ(euler.z) * Matrix4x4.rotationY(euler.y) * Matrix4x4.rotationX(euler.x)
        let rotated = rotation * Vector4(vector.x, vector.y, vector.z, 0)
        return Vector3(rotated.x, rotated.y, rotated.z)
    }
}
