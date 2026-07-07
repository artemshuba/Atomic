import AtomicBase
import AtomicGravity

/// Drives progressive bond-graph destruction from the scene contact bus, fully decoupled from the
/// physics solver.
///
/// Runs in ``SceneSystemPhase/postSimulation``: for each node carrying a ``BondedStructureComponent``
/// hit harder than its threshold it locates the struck chunk, runs ``BondGraph/fracture(members:bonds:supported:hitChunk:impulse:toughness:falloff:maxRingDepth:)``,
/// and applies the result — either weakening the bond graph in place (no split) or re-partitioning the
/// structure into fewer, larger compound bodies. A supported component stays as an immovable body; an
/// unsupported one becomes a free dynamic compound inheriting the parent's velocity at its centroid
/// (`v + ω × r`). Chunk indices stay stable across splits, so a split child fractures further on later
/// hits. Neither module references the other.
@MainActor
public final class BondGraphSystem: SceneSystem {
    public let phase: SceneSystemPhase = .postSimulation
    /// Lets a host pause structural destruction without removing the system.
    public var isEnabled: Bool

    public init(isEnabled: Bool = true) {
        self.isEnabled = isEnabled
    }

    public func update(scene: Scene, context: SceneUpdateContext) {
        guard isEnabled, !scene.contactEvents.isEmpty else { return }

        // Strongest impact this step per bonded structure node.
        var strongest: [ObjectIdentifier: Impact] = [:]
        for event in scene.contactEvents {
            record(event.nodeA, impulse: event.impulse, point: event.point, into: &strongest)
            record(event.nodeB, impulse: event.impulse, point: event.point, into: &strongest)
        }

        for impact in strongest.values {
            guard let component = impact.node.getComponent(BondedStructureComponent.self),
                  impact.impulse >= component.profile.impactThreshold else {
                continue
            }
            apply(impact, component: component, scene: scene)
        }
    }

    // MARK: - Authoring

    /// Builds a ready-to-place structure node: a compound rigid body of the bake's chunk hulls plus one
    /// render child per chunk, and a ``BondedStructureComponent`` carrying the bond graph. The body is
    /// static when any chunk is `supported` (an anchored wall), otherwise dynamic. The caller sets the
    /// node's `position`/`orientation`.
    public static func makeStructureNode(
        name: String,
        bake: FractureBake,
        profile: StructureProfile,
        supported: Set<Int> = []
    ) -> Node {
        let component = BondedStructureComponent(bake: bake, profile: profile, supported: supported)
        let node = Node(name: name)
        let bodyType: RigidBodyType = component.isSupported ? .static : .dynamic
        let mass = max(0.02, component.totalVolume * profile.chunkDensity)
        install(component, on: node, bodyType: bodyType, mass: mass, linearVelocity: .zero, angularVelocity: .zero)
        return node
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
        guard let node, node.getComponent(BondedStructureComponent.self) != nil else { return }
        let id = ObjectIdentifier(node)
        if let existing = strongest[id], existing.impulse >= impulse { return }
        strongest[id] = Impact(node: node, impulse: impulse, point: point)
    }

    private func apply(_ impact: Impact, component: BondedStructureComponent, scene: Scene) {
        let node = impact.node
        let hitChunk = nearestChunk(to: impact.point, node: node, component: component)
        let result = BondGraph.fracture(
            members: component.members,
            bonds: component.bonds,
            supported: component.supported,
            hitChunk: hitChunk,
            impulse: impact.impulse,
            toughness: component.profile.toughness,
            falloff: component.profile.falloff,
            maxRingDepth: component.profile.maxRingDepth
        )

        // Nothing changed topologically and no bond broke: leave the structure intact.
        if result.components.count == 1 {
            if result.brokenBondCount > 0 {
                // Progressive weakening: same body/collider, fewer bonds — a later hit sees the damage.
                component.applyWeakenedBonds(result.survivingBonds)
            }
            return
        }

        rebuild(node: node, component: component, result: result, scene: scene)
    }

    /// The member chunk whose world-space centre is nearest `point`.
    private func nearestChunk(to point: Vector3, node: Node, component: BondedStructureComponent) -> Int {
        var best = component.members.first ?? 0
        var bestDistance = Float.greatestFiniteMagnitude
        for member in component.members {
            let world = node.position + rotate(component.childOffset[member] ?? .zero, by: node.orientation)
            let distance = (world - point).length()
            if distance < bestDistance {
                bestDistance = distance
                best = member
            }
        }
        return best
    }

    private func rebuild(
        node: Node,
        component: BondedStructureComponent,
        result: BondGraphFractureResult,
        scene: Scene
    ) {
        let parent = node.parent ?? scene.root
        let basePosition = node.position
        let baseOrientation = node.orientation
        let sourceBody = node.getComponent(RigidBodyComponent.self)
        let baseLinear = sourceBody?.linearVelocity ?? .zero
        let baseAngular = sourceBody?.angularVelocity ?? .zero
        let baseName = node.name

        node.removeFromParent()

        for (index, comp) in result.components.enumerated() {
            let memberSet = Set(comp.chunks)
            // Component centroid in the old node's local frame.
            var centroidLocal = Vector3.zero
            for chunk in comp.chunks { centroidLocal = centroidLocal + (component.childOffset[chunk] ?? .zero) }
            centroidLocal = comp.chunks.isEmpty ? .zero : centroidLocal / Float(comp.chunks.count)

            // Re-express child offsets relative to the new origin; positions are preserved because the
            // orientation is inherited (child world centre = base + Q·oldOffset = newOrigin + Q·newOffset).
            var newOffsets: [Int: Vector3] = [:]
            for chunk in comp.chunks { newOffsets[chunk] = (component.childOffset[chunk] ?? .zero) - centroidLocal }
            let inducedBonds = result.survivingBonds.filter { memberSet.contains($0.chunkA) && memberSet.contains($0.chunkB) }

            let newComponent = BondedStructureComponent(
                chunks: component.chunks,
                members: comp.chunks,
                bonds: inducedBonds,
                supported: component.supported.intersection(memberSet),
                childOffset: newOffsets,
                profile: component.profile
            )

            let worldOffset = rotate(centroidLocal, by: baseOrientation)
            let newNode = Node(name: "\(baseName) Piece \(index + 1)")
            // Fracture debris is internal, system-spawned machinery: keep it out of the editor outliner
            // (dozens of pieces would otherwise flood the hierarchy and tank its SwiftUI list). It still
            // renders and simulates.
            newNode.isEditorHidden = true
            newNode.position = basePosition + worldOffset
            newNode.orientation = baseOrientation

            let bodyType: RigidBodyType = comp.isSupported ? .static : .dynamic
            // A rigid body's points move at v + ω × r; the new origin sits at `worldOffset` from the
            // parent origin (rotation is about the node origin), so it inherits that point's velocity.
            let linear = comp.isSupported ? .zero : baseLinear + Vector3.cross(baseAngular, worldOffset)
            let angular = comp.isSupported ? .zero : baseAngular
            let mass = max(0.02, newComponent.totalVolume * component.profile.chunkDensity)
            Self.install(newComponent, on: newNode, bodyType: bodyType, mass: mass, linearVelocity: linear, angularVelocity: angular)

            parent.addChild(newNode)
        }
    }

    /// Attaches the component, a compound collider, a rigid body, and one render child per member chunk.
    private static func install(
        _ component: BondedStructureComponent,
        on node: Node,
        bodyType: RigidBodyType,
        mass: Float,
        linearVelocity: Vector3,
        angularVelocity: Vector3
    ) {
        node.addComponent(component)

        let physicsMaterial = PhysicsMaterial(
            friction: component.profile.chunkFriction,
            restitution: component.profile.chunkRestitution
        )
        node.addComponent(ColliderComponent(shape: component.makeCompoundShape(), material: physicsMaterial))
        node.addComponent(RigidBodyComponent(
            bodyType: bodyType,
            mass: mass,
            linearVelocity: linearVelocity,
            angularVelocity: angularVelocity,
            linearDamping: 0.02,
            angularDamping: 0.05
        ))

        // Render children: one visual node per chunk at its local offset (no body/collider, so physics
        // ignores them; the scene graph carries the structure's transform down to them).
        let renderMaterial = BasicMaterial(color: component.profile.chunkColor, roughness: 0.3)
        for member in component.members {
            let render = Node(name: "\(node.name) Chunk \(member)")
            render.position = component.childOffset[member] ?? .zero
            // Internal render machinery: keep the per-chunk visuals out of the editor outliner so the
            // structure is one hierarchy row, not N chunk rows.
            render.isEditorHidden = true
            render.addComponent(MeshComponent(mesh: component.chunks[member].mesh, material: renderMaterial))
            node.addChild(render)
        }
    }

    /// Rotates a vector by a node's canonical orientation quaternion (no Euler round-trip).
    private func rotate(_ vector: Vector3, by orientation: Quaternion) -> Vector3 {
        let rotated = orientation.matrix * Vector4(vector.x, vector.y, vector.z, 0)
        return Vector3(rotated.x, rotated.y, rotated.z)
    }

    private static func rotate(_ vector: Vector3, by orientation: Quaternion) -> Vector3 {
        let rotated = orientation.matrix * Vector4(vector.x, vector.y, vector.z, 0)
        return Vector3(rotated.x, rotated.y, rotated.z)
    }
}
