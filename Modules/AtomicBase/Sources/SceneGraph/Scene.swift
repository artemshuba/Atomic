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
    /// Contacts published by simulation systems during the current fixed step. Cleared at the start of
    /// each ``update(_:)`` so a system in a later phase (e.g. destructibility in
    /// ``SceneSystemPhase/postSimulation``) can consume what an earlier phase produced, without the
    /// producer and consumer referencing each other.
    public private(set) var contactEvents: [ContactEvent] = []

    private var simulationTime: Float = 0
    private var simulationFrameIndex: UInt64 = 0

    /// Creates a scene with an empty root and the given environment.
    public init(
        root: Node = Node(name: "Root"),
        environment: SceneEnvironment = SceneEnvironment()
    ) {
        self.root = root
        self.environment = environment
    }

    /// Adds a scene-wide fixed-step system if it is not already registered.
    public func addSystem(_ system: any SceneSystem) {
        guard !systems.contains(where: { $0 === system }) else { return }
        systems.append(system)
    }

    /// Removes a previously registered scene-wide fixed-step system.
    public func removeSystem(_ system: any SceneSystem) {
        systems.removeAll { $0 === system }
    }

    /// Publishes a contact to this step's ``contactEvents`` channel for later phases to consume.
    public func publishContact(_ event: ContactEvent) {
        contactEvents.append(event)
    }

    /// Advances every node's components by `deltaTime` (called by the ``RenderLoop``). Public so hosts
    /// and tests can drive a single fixed step headlessly.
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
