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
    /// Scene-wide fixed-step systems, run by phase before node components update.
    public private(set) var systems: [any SceneSystem] = []
    /// Contacts published by simulation systems during the current fixed step.
    ///
    /// Cleared at the start of each ``update(_:)`` so a system in a later phase can consume what an
    /// earlier phase produced without the producer and consumer referencing each other.
    public private(set) var contactEvents: [ContactEvent] = []

    private var simulationTime: Float = 0
    private var simulationFrameIndex: UInt64 = 0

    /// Creates a scene with an empty root and the given environment.
    ///
    /// - Parameters:
    ///   - root: Root node for the scene graph.
    ///   - environment: Background and lighting environment used when rendering the scene.
    public init(
        root: Node = Node(name: "Root"),
        environment: SceneEnvironment = SceneEnvironment()
    ) {
        self.root = root
        self.environment = environment
    }

    /// Adds a scene-wide fixed-step system if it is not already registered.
    ///
    /// Systems are deduplicated by object identity, so adding the same instance twice has no effect.
    ///
    /// - Parameter system: System instance to run during subsequent ``update(_:)`` calls.
    public func addSystem(_ system: any SceneSystem) {
        guard !systems.contains(where: { $0 === system }) else { return }
        systems.append(system)
    }

    /// Removes a previously registered scene-wide fixed-step system.
    ///
    /// - Parameter system: System instance to detach from subsequent ``update(_:)`` calls.
    public func removeSystem(_ system: any SceneSystem) {
        systems.removeAll { $0 === system }
    }

    /// Publishes a contact to this step's ``contactEvents`` channel for later phases to consume.
    ///
    /// Contacts are cleared at the start of the next ``update(_:)`` call.
    ///
    /// - Parameter event: Contact to append to the current fixed-step contact list.
    public func publishContact(_ event: ContactEvent) {
        contactEvents.append(event)
    }

    /// Advances every node's components by `deltaTime` (called by the ``RenderLoop``).
    ///
    /// Scene systems run first in ``SceneSystemPhase`` order, then normal node/component traversal
    /// runs from ``root``. The contact channel is cleared before systems run.
    ///
    /// - Parameter deltaTime: Fixed simulation step in seconds.
    public func update(_ deltaTime: Float) {
        contactEvents.removeAll(keepingCapacity: true)
        let context = SceneUpdateContext(
            deltaTime: deltaTime,
            simulationTime: simulationTime,
            frameIndex: simulationFrameIndex
        )
        for phase in SceneSystemPhase.allCases {
            for system in systems where system.phase == phase {
                system.update(scene: self, context: context)
            }
        }
        simulationTime += deltaTime
        simulationFrameIndex &+= 1

        root.update(deltaTime: deltaTime)
    }
}
