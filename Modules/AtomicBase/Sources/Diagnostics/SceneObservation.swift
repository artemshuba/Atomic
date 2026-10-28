//
//  SceneObservation.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

// MARK: - Node lookup

public extension Node {
    /// The first descendant whose ``name`` equals `name`, searched pre-order (a child before its own
    /// subtree). `nil` if none. Names need not be unique — this returns the first match.
    func firstDescendant(named name: String) -> Node? {
        for child in children {
            if child.name == name {
                return child
            }
            if let found = child.firstDescendant(named: name) {
                return found
            }
        }
        return nil
    }

    /// Every descendant whose ``name`` equals `name`, in pre-order.
    func descendants(named name: String) -> [Node] {
        var result: [Node] = []
        for child in children {
            if child.name == name {
                result.append(child)
            }
            result.append(contentsOf: child.descendants(named: name))
        }
        return result
    }

    /// The node reached by following a `/`-separated path of child names from this node (e.g.
    /// `"Enemies/ogre_3"`), matching one named child at each level. `nil` if any component is missing.
    /// Unambiguous even when names repeat elsewhere in the graph.
    func descendant(atPath path: String) -> Node? {
        let components = path.split(separator: "/").map(String.init)
        guard !components.isEmpty else { return nil }
        var current: Node = self
        for name in components {
            guard let next = current.children.first(where: { $0.name == name }) else {
                return nil
            }
            current = next
        }
        return current
    }
}

public extension Scene {
    /// The first node named `name` under the root, pre-order. See ``Node/firstDescendant(named:)``.
    func firstNode(named name: String) -> Node? {
        root.firstDescendant(named: name)
    }

    /// Every node named `name` under the root.
    func nodes(named name: String) -> [Node] {
        root.descendants(named: name)
    }

    /// The node at a `/`-separated path of names from the root. See ``Node/descendant(atPath:)``.
    func node(atPath path: String) -> Node? {
        root.descendant(atPath: path)
    }
}

// MARK: - Scene-graph telemetry probes (host names the node; engine reads the transform)

public extension TelemetryProbes {
    /// A probe reporting the world position of the first node named `name`, resolved from `scene`
    /// each sample. Reports ``DiagnosticValue/unavailable`` while no such node exists, so a probe can
    /// target an object that spawns later or despawns. The scene is captured weakly.
    @MainActor
    static func nodeWorldPosition(_ id: String, in scene: Scene, named name: String) -> ClosureTelemetryProbe {
        ClosureTelemetryProbe(id: id) { [weak scene] _ in
            guard let node = scene?.firstNode(named: name) else { return nil }
            return .vector3(node.worldPosition)
        }
    }

    /// A probe reporting the world position of the node at `path` (see ``Scene/node(atPath:)``),
    /// resolved each sample. Unavailable while the path does not resolve.
    @MainActor
    static func nodeWorldPosition(_ id: String, in scene: Scene, path: String) -> ClosureTelemetryProbe {
        ClosureTelemetryProbe(id: id) { [weak scene] _ in
            guard let node = scene?.node(atPath: path) else { return nil }
            return .vector3(node.worldPosition)
        }
    }

    /// A probe reporting the world-space bounds center of the first node named `name` that has a
    /// ``MeshComponent`` with bounds, resolved each sample. Unavailable when the node or its mesh
    /// bounds are absent. The bounds center is the visual center, distinct from the pivot position.
    @MainActor
    static func nodeWorldBoundsCenter(_ id: String, in scene: Scene, named name: String) -> ClosureTelemetryProbe {
        ClosureTelemetryProbe(id: id) { [weak scene] _ in
            guard let node = scene?.firstNode(named: name),
                  let bounds = node.getComponent(MeshComponent.self)?.worldBounds else {
                return nil
            }
            return .vector3(bounds.center)
        }
    }
}
