import AtomicBase

/// Steps every ``ClothComponent`` in the scene and writes the updated geometry into each node's
/// ``MeshComponent``. Isolated from the rigid-body and destruction systems — it only needs AtomicBase.
@MainActor
public final class ClothSystem: SceneSystem {
    public let phase: SceneSystemPhase = .simulation
    /// Lets a host pause cloth without removing the system.
    public var isEnabled: Bool

    public init(isEnabled: Bool = true) {
        self.isEnabled = isEnabled
    }

    public func update(scene: Scene, context: SceneUpdateContext) {
        guard isEnabled else { return }
        step(node: scene.root, deltaTime: context.deltaTime)
    }

    private func step(node: Node, deltaTime: Float) {
        if let cloth = node.getComponent(ClothComponent.self) {
            // Wake on a node move/rotate even while asleep, then skip the whole per-frame cost (no
            // solve, no mesh rebuild/upload) if the cloth is still at rest.
            cloth.syncToNode(node)
            if !cloth.state.isAtRest {
                ClothSolver.step(
                    &cloth.state,
                    settings: cloth.settings,
                    colliders: cloth.colliders,
                    deltaTime: deltaTime,
                    transform: node.worldMatrix
                )
                cloth.updateRenderMesh()
                node.getComponent(MeshComponent.self)?.mesh = cloth.mesh
            }
        }
        for child in node.children {
            step(node: child, deltaTime: deltaTime)
        }
    }
}
