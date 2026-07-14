// atomic-feature: renderer.scene_collection

//
//  Scene.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// Per-scene monotonic revision counters used by cached render structures (spatial index, Hi-Z
/// reset gates) to detect scene changes in O(1) — without coupling unrelated scenes the way the
/// legacy process-global `Node.contentRevision`/`Node.renderTransformRevision` statics do.
///
/// Nodes reach the clock through a weak back-pointer assigned when their subtree is attached
/// under the scene's ``Scene/root``.
@MainActor
public final class SceneRevisionClock {
    /// Bumped when scene *content* changes in a way a render index must react to — structure
    /// (add/remove/reparent), component attach/detach, component render policy, and visibility —
    /// but NOT node/camera transforms (those are tracked per node via `Node.worldTransformVersion`).
    public private(set) var contentRevision: UInt64 = 0

    /// Bumped when a mesh keeps its stable identity but its geometry content changes. This is
    /// separate from ``contentRevision`` because a streaming deformation does not change scene
    /// structure, visibility, materials, or the set of render-index entries.
    public private(set) var geometryRevision: UInt64 = 0

    /// Bumped when a *renderable* node (one carrying a mesh/light component) changes its world
    /// transform. Camera-only movement does not bump it, so a cached spatial index survives
    /// free-look navigation.
    public private(set) var renderTransformRevision: UInt64 = 0

    func bumpContentRevision() {
        contentRevision &+= 1
    }

    func bumpGeometryRevision() {
        geometryRevision &+= 1
    }

    func bumpRenderTransformRevision() {
        renderTransformRevision &+= 1
    }
}

/// A renderable scene: a transform hierarchy of ``Node``s rooted at ``root``, the camera to
/// render through, and the surrounding ``SceneEnvironment`` (background and lighting).
///
/// Build scenes imperatively with the `Scene+Building` helpers (`addMesh`, `addCamera`,
/// `addLight`) or load them from disk via `SceneRuntime.loadScene(at:)`.
@MainActor
public class Scene {
    /// Monotonic change counters for this scene only. Cached render structures key on these
    /// instead of the legacy process-global `Node` statics, so edits in one scene never
    /// invalidate another scene's caches (multi-document editor, inspector previews).
    public let revisions = SceneRevisionClock()

    /// The root of the node hierarchy. Everything rendered descends from here.
    public var root: Node {
        didSet {
            guard root !== oldValue else { return }
            root.propagateRevisionClock(revisions)
            revisions.bumpContentRevision()
        }
    }
    /// The node whose ``CameraComponent`` the loop renders through when no override is set.
    public var activeCamera: Node?
    /// Background and image-based/ambient lighting configuration for the scene.
    public var environment: SceneEnvironment
    /// Scene-authored exposure, tone mapping, and post-processing look controls.
    public var renderSettings: SceneRenderSettings {
        didSet {
            renderSettings = renderSettings.sanitized()
            revisions.bumpContentRevision()
        }
    }

    /// An optional world-space half-space that cuts scene geometry during raster rendering (a generic
    /// "section cut"). `nil` (default) renders the scene whole — byte-for-byte identical to having no
    /// clip. When set, geometry on the culled side of the plane is removed in the raster forward path,
    /// and closed meshes sliced by the plane are filled at the cut with ``clipCapMaterial`` (so a sliced
    /// solid reads as a filled face, not a hollow shell). Shadow casters respect the same cut.
    ///
    /// Meshes can opt out per node via ``MeshComponent/ignoresClipPlane`` (presentation ground/podium,
    /// helpers); the ``MeshRenderLayer/background`` layer is excluded from the cut by default.
    ///
    /// - Note: Editing the plane is live and needs no scene rebuild: assign a new value and repaint
    ///   (under `.onDemand`, request a render after the change). The engine attaches no domain meaning
    ///   to the plane — the host decides what the cut represents.
    public var clipPlane: ClipPlane?

    /// The flat fill drawn over the exposed cut face of closed meshes sliced by ``clipPlane``. A matte
    /// solid color is enough for v1; one scene-level cap covers every clipped mesh. Only consulted when
    /// ``clipPlane`` is non-`nil`.
    public var clipCapMaterial: ClipCapMaterial = .default
    /// Scene-wide fixed-step systems, run by phase before node components update.
    public private(set) var systems: [any SceneSystem] = []
    /// Contacts published by simulation systems during the current fixed step.
    ///
    /// Cleared at the start of each ``update(_:)`` so a system in a later phase can consume what an
    /// earlier phase produced without the producer and consumer referencing each other.
    public private(set) var contactEvents: [ContactEvent] = []

    // Accumulated in `Double`: `Float` accumulation visibly jitters after hours of fixed steps
    // and stops advancing entirely once the value's ULP exceeds the step. Converted to `Float`
    // only at the `SceneUpdateContext` boundary.
    private var simulationTime: Double = 0
    private var simulationFrameIndex: UInt64 = 0

    /// Creates a scene with an empty root and the given environment.
    ///
    /// - Parameters:
    ///   - root: Root node for the scene graph.
    ///   - environment: Background and lighting environment used when rendering the scene.
    public init(
        root: Node = Node(name: "Root"),
        environment: SceneEnvironment = SceneEnvironment(),
        renderSettings: SceneRenderSettings = SceneRenderSettings()
    ) {
        self.root = root
        self.environment = environment
        self.renderSettings = renderSettings.sanitized()
        root.propagateRevisionClock(revisions)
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
            simulationTime: Float(simulationTime),
            frameIndex: simulationFrameIndex
        )
        for phase in SceneSystemPhase.allCases {
            for system in systems where system.phase == phase {
                system.update(scene: self, context: context)
            }
        }
        simulationTime += Double(deltaTime)
        simulationFrameIndex &+= 1

        root.update(deltaTime: deltaTime)
    }
}
