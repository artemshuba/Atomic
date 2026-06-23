import Foundation
import AtomicBase

/// Scene system that advances an ``AtomicPhysics`` rigid-body world.
@MainActor
public final class PhysicsSystem: SceneSystem {
    /// Physics systems run in the solver phase.
    public let phase: SceneSystemPhase = .simulation
    /// The world owned by this system.
    public let world: PhysicsWorld
    /// Enables stepping the world. Hosts can pause without removing components from the scene.
    public var isEnabled: Bool

    public init(world: PhysicsWorld = PhysicsWorld(), isEnabled: Bool = true) {
        self.world = world
        self.isEnabled = isEnabled
    }

    public func update(scene: Scene, context: SceneUpdateContext) {
        guard isEnabled else { return }
        world.step(scene: scene, context: context)
    }
}
