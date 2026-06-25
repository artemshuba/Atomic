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
        // Skip a sleeping cloth entirely — no solve, no per-frame mesh rebuild/upload — until it is
        // woken (e.g. by interaction). This removes the cloth's whole per-frame cost while it rests.
        if let cloth = node.getComponent(ClothComponent.self), !cloth.state.isAtRest {
            ClothSolver.step(&cloth.state, settings: cloth.settings, colliders: cloth.colliders, deltaTime: deltaTime)
            cloth.updateRenderMesh()
            node.getComponent(MeshComponent.self)?.mesh = cloth.mesh
        }
        for child in node.children {
            step(node: child, deltaTime: deltaTime)
        }
    }
}
