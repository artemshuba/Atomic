//
//  Scene.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// A renderable scene: a transform hierarchy of ``Node``s rooted at ``root``, the camera to
/// render through, and the surrounding ``SceneEnvironment`` (background and lighting).
///
/// Build scenes imperatively with the `Scene+Building` helpers (`addMesh`, `addCamera`,
/// `addLight`) or load them from disk via `SceneRuntime.loadScene(at:)`.
@MainActor
public class Scene {
    /// The root of the node hierarchy. Everything rendered descends from here.
    public var root: Node
    /// The node whose ``CameraComponent`` the loop renders through when no override is set.
    public var activeCamera: Node?
    /// Background and image-based/ambient lighting configuration for the scene.
    public var environment: SceneEnvironment

    /// Creates a scene with an empty root and the given environment.
    public init(
        root: Node = Node(name: "Root"),
        environment: SceneEnvironment = SceneEnvironment()
    ) {
        self.root = root
        self.environment = environment
    }

    /// Advances every node's components by `deltaTime` (called by the ``RenderLoop``).
    func update(_ deltaTime: Float) {
        root.update(deltaTime: deltaTime)
    }
}
