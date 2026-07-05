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
    /// Maximum live shards across the scene. Once exceeded, the oldest are despawned so a scene that
    /// keeps shattering can't accumulate unbounded bodies (and cost). Zero disables persistence.
    public var maxLiveShards: Int

    private final class WeakShard {
        weak var node: Node?
        init(_ node: Node) { self.node = node }
    }
    /// Spawned shards in creation order (oldest first), for budget recycling.
    private var liveShards: [WeakShard] = []

    public init(isEnabled: Bool = true, maxLiveShards: Int = 200) {
        self.isEnabled = isEnabled
        self.maxLiveShards = max(0, maxLiveShards)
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
        let baseOrientation = node.orientation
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
            let worldCenter = basePosition + rotate(chunk.localCenter, by: baseOrientation)

            let shard = Node(name: "\(node.name) Shard \(index + 1)")
            shard.position = worldCenter
            shard.orientation = baseOrientation
            shard.addComponent(MeshComponent(mesh: chunk.mesh, material: renderMaterial))

            let mass = max(0.02, chunk.volume * component.profile.chunkDensity)
            // A rigid body's points move at v + ω × r, so each shard starts with the tangential
            // velocity of its own center — a spinning body's shards fly off along their tangents.
            let tangential = Vector3.cross(inheritedAngular, worldCenter - basePosition)
            let body = RigidBodyComponent(
                mass: mass,
                linearVelocity: inheritedLinear + tangential,
                angularVelocity: inheritedAngular,
                linearDamping: 0.02,
                angularDamping: 0.05
            )
            let outward = worldCenter - impactPoint
            let direction = outward.length() > 1e-4 ? outward.normalized() : Vector3(0, 1, 0)
            body.applyImpulse(direction * (component.profile.explodeSpeed * mass))
            shard.addComponent(body)
            shard.addComponent(shardCollider(for: chunk, material: physicsMaterial, usesBox: component.profile.usesBoxColliders))

            parent.addChild(shard)
            liveShards.append(WeakShard(shard))
        }

        enforceShardBudget()
    }

    /// A shard's collider: its bounding box (cheap, stable for a debris pile) or, if requested, the
    /// exact convex hull. The render mesh is always the detailed convex sliver either way.
    private func shardCollider(for chunk: FractureChunk, material: PhysicsMaterial, usesBox: Bool) -> ColliderComponent {
        guard usesBox, let first = chunk.hull.vertices.first else {
            return ColliderComponent(shape: .convexHull(chunk.hull), material: material)
        }
        var low = first
        var high = first
        for vertex in chunk.hull.vertices {
            low = Vector3(min(low.x, vertex.x), min(low.y, vertex.y), min(low.z, vertex.z))
            high = Vector3(max(high.x, vertex.x), max(high.y, vertex.y), max(high.z, vertex.z))
        }
        return ColliderComponent(shape: .box(size: high - low), center: (high + low) * 0.5, material: material)
    }

    /// Drops dead references and despawns the oldest shards beyond ``maxLiveShards``.
    private func enforceShardBudget() {
        liveShards.removeAll { $0.node == nil }
        while liveShards.count > maxLiveShards {
            let oldest = liveShards.removeFirst()
            oldest.node?.removeFromParent()
        }
    }

    /// Rotates a vector by the source node's canonical orientation quaternion (destruction
    /// copies the intact node's pose to shards without an Euler round-trip).
    private func rotate(_ vector: Vector3, by orientation: Quaternion) -> Vector3 {
        let rotated = orientation.matrix * Vector4(vector.x, vector.y, vector.z, 0)
        return Vector3(rotated.x, rotated.y, rotated.z)
    }
}
