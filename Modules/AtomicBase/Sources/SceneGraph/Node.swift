//
//  Node.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import simd

/// A transform node in the scene hierarchy. Holds a local transform (position/rotation/scale),
/// parent/child links, and attached ``Component``s. World transforms are computed lazily from the
/// parent chain and cached until the local transform or an ancestor changes.
///
/// Built-in graph lifecycle tests cover 256 descendant levels; deeper iterative transform/update
/// probes are stress evidence, not a guarantee for custom components, importers or Editor views.
/// Native file decoding has a separate bound in ``NativeSceneDecodingLimits``.
@MainActor
public final class Node {
    /// Human-readable name, used for lookup, serialization, and the editor hierarchy.
    /// A changed name invalidates this scene's content capture so cached raster and hybrid
    /// diagnostic snapshots refresh. Mesh generations stay unchanged; earlier captures remain values.
    public var name: String { didSet { if name != oldValue { Node.bumpContentRevision(for: self) } } }
    /// Whether this node and its descendants participate in rendering and picking.
    public var isVisible: Bool = true { didSet { if isVisible != oldValue { Node.bumpContentRevision(for: self) } } }
    /// Whether viewport picking and editor tools may select this node. Hierarchy selection can
    /// still inspect a non-selectable node so tools can re-enable it.
    public var isSelectable: Bool = true

    /// Whether this node is an internal, system-generated object hidden from the editor's scene
    /// hierarchy/navigator (it still renders and simulates). Runtime-only and **not serialized** — it
    /// marks transient machinery like destruction debris (a fractured structure spawns many island/chunk
    /// nodes that must not clutter the outliner or tank its SwiftUI list).
    public var isEditorHidden: Bool = false

    /// Local-space position relative to the parent.
    public var position: Vector3 = Vector3(0, 0, 0) { didSet { markLocalTransformDirty() } }

    /// Local-space orientation relative to the parent — the source of truth for this node's
    /// rotation. Prefer this over ``rotation`` for interpolation, `lookAt` with roll, and any code
    /// path that must avoid gimbal lock.
    public var orientation: Quaternion = .identity {
        didSet {
            // A direct orientation write invalidates the authored Euler cache: `rotation` reads
            // fall back to canonical extraction. (The `rotation` setter re-fills the cache after
            // routing through this property.)
            authoredEulerRotation = nil
            markLocalTransformDirty()
        }
    }

    /// The Euler angles most recently written through ``rotation``, returned verbatim by its
    /// getter so that set→get round-trips exactly (the editor inspector re-reads values it just
    /// wrote, and scene saves must not churn rotation floats across save/load cycles). Cleared by
    /// any direct write to ``orientation``.
    private var authoredEulerRotation: Vector3?

    /// Local-space Euler rotation in **radians** (applied Z·Y·X), as a compatibility view over
    /// ``orientation``.
    ///
    /// - Get: returns the exact value last written to this property — set→get round-trips
    ///   bit-exactly, so scene load/save cycles and inspector edits do not drift. If
    ///   ``orientation`` was written directly since, returns the canonical Z·Y·X extraction
    ///   instead (pitch in `[-π/2, π/2]`); at the gimbal poles the X/Z split is not unique — see
    ///   ``Quaternion/eulerZYX`` for the convention (roll folded into yaw, X set to 0). Extracted
    ///   angles reproduce the same rotation, but may differ from angles authored at a pole.
    /// - Set: converts to ``orientation`` via ``Quaternion/init(eulerZYX:)`` and caches the
    ///   written value for exact readback.
    ///
    /// Setting `rotation` and setting the equivalent ``orientation`` produce identical world
    /// matrices for all content the editor authors.
    public var rotation: Vector3 {
        get { authoredEulerRotation ?? orientation.eulerZYX }
        set {
            // Order matters: routing through `orientation` keeps dirty/version semantics identical
            // to a direct orientation write, but its didSet clears the cache — fill it after.
            orientation = Quaternion(eulerZYX: newValue)
            authoredEulerRotation = newValue
        }
    }

    /// Local-space scale relative to the parent.
    public var scale: Vector3 = Vector3(1, 1, 1) { didSet { markLocalTransformDirty() } }

    /// The parent node, or `nil` for a root. Weak to avoid retain cycles.
    public private(set) weak var parent: Node?
    /// Child nodes, in render/traversal order.
    public private(set) var children: [Node] = []
    /// Components attached to this node (mesh, camera, light, behaviors).
    public private(set) var components: [Component] = []
    /// Monotonic counter bumped whenever this node's world transform changes. Consumers cache
    /// derived data (e.g. world bounds) keyed on this to detect staleness cheaply; they must read
    /// ``worldMatrix`` (which cleans the node) before sampling the version, because a descendant
    /// of an already-dirty ancestor does not re-bump on repeated ancestor writes (see
    /// `markWorldTransformDirty()`).
    public private(set) var worldTransformVersion: UInt64 = 0

    /// Legacy process-global content revision. Prefer ``Scene/revisions`` — this static is shared
    /// by every scene in the process, so reading it couples unrelated scenes (multi-document
    /// editors, inspector previews) into one invalidation domain. It keeps bumping for backward
    /// compatibility, but engine-internal consumers key on the per-scene clock instead.
    public private(set) static var contentRevision: UInt64 = 0

    /// Bumps the legacy global content revision and, when `node` belongs to a scene, that scene's
    /// ``SceneRevisionClock/contentRevision``.
    static func bumpContentRevision(for node: Node?) {
        contentRevision &+= 1
        node?.revisionClock?.bumpContentRevision()
    }

    /// Legacy process-global geometry revision. Stable-ID mesh updates use the per-scene counterpart
    /// to refresh cached geometry and bounds without invalidating the render-index entry set.
    public private(set) static var geometryRevision: UInt64 = 0

    static func bumpGeometryRevision(for node: Node?) {
        geometryRevision &+= 1
        node?.revisionClock?.bumpGeometryRevision()
    }

    /// Legacy process-global render-transform revision. Prefer ``Scene/revisions`` (see
    /// ``contentRevision`` for why). Bumped when a *renderable* node (one carrying a mesh/light
    /// component) changes its world transform; camera-only movement does not bump it.
    public private(set) static var renderTransformRevision: UInt64 = 0

    /// Per-scene revision sink, assigned when this node's subtree is attached under a
    /// ``Scene``'s root (see ``Scene/revisions``). `nil` for detached graphs — their edits bump
    /// only the legacy globals until they join a scene (joining itself bumps the target scene).
    /// Intentionally not cleared on detach: a stale weak reference at worst over-invalidates the
    /// old scene, and clearing would cost an extra subtree walk on every removal.
    weak var revisionClock: SceneRevisionClock?

    /// Assigns `clock` to this node and every descendant. Called when a subtree is (re)attached
    /// under a scene root.
    func propagateRevisionClock(_ clock: SceneRevisionClock?) {
        revisionClock = clock
        guard !children.isEmpty else { return }
        var stack = Array(children.reversed())
        while let node = stack.popLast() {
            node.revisionClock = clock
            stack.append(contentsOf: node.children.reversed())
        }
    }

    /// Whether this node carries a component a render index tracks (mesh/light). Maintained on
    /// component add/remove so ``markWorldTransformDirty()`` can bump ``renderTransformRevision`` only
    /// for nodes that matter, in O(1).
    private var participatesInRenderIndex = false

    private var isLocalTransformDirty = true
    private var isWorldTransformDirty = true
    private var cachedModelMatrix: Matrix4x4 = .identity()
    private var cachedWorldMatrix: Matrix4x4 = .identity()
    private var cachedWorldNormalMatrix = matrix_identity_float3x3

    /// The local transform matrix (`T · Rz · Ry · Rx · S`), recomputed only when the local
    /// transform is dirty.
    public var modelMatrix: Matrix4x4 {
        if isLocalTransformDirty {
            let t = Matrix4x4.translation(position)
            let r = orientation.matrix
            let s = Matrix4x4.scale(scale)
            cachedModelMatrix = t * r * s
            isLocalTransformDirty = false
        }
        return cachedModelMatrix
    }

    /// The world (model-to-world) matrix, composed up the parent chain and cached until this node
    /// or an ancestor is marked dirty.
    /// - Performance: A dirty ancestor chain is resolved iteratively. Clean reads and a dirty node
    ///   with a clean parent use no traversal array; a cold deep chain uses O(depth) scratch space.
    public var worldMatrix: Matrix4x4 {
        if isWorldTransformDirty {
            if let parent, parent.isWorldTransformDirty {
                var chain: [Node] = [self]
                var ancestor: Node? = parent
                while let node = ancestor, node.isWorldTransformDirty {
                    chain.append(node)
                    ancestor = node.parent
                }
                for node in chain.reversed() { node.resolveWorldMatrixFromCleanParent() }
            } else {
                resolveWorldMatrixFromCleanParent()
            }
        }
        return cachedWorldMatrix
    }

    private func resolveWorldMatrixFromCleanParent() {
        cachedWorldMatrix = parent.map { $0.cachedWorldMatrix * modelMatrix } ?? modelMatrix
        cachedWorldNormalMatrix = cachedWorldMatrix.normalMatrix
        isWorldTransformDirty = false
    }

    /// The 3×3 matrix for transforming normals into world space (inverse-transpose of the upper
    /// 3×3 of ``worldMatrix``).
    public var worldNormalMatrix: simd_float3x3 {
        _ = worldMatrix
        return cachedWorldNormalMatrix
    }

    /// The node's position in world space (translation column of ``worldMatrix``).
    public var worldPosition: Vector3 {
        let matrix = worldMatrix
        return Vector3(matrix[3], matrix[7], matrix[11])
    }

    /// World-space forward direction (local `-Z`), normalized.
    public var forward: Vector3 {
        worldDirection(local: Vector3(0, 0, -1))
    }

    /// World-space right direction (local `+X`), normalized.
    public var right: Vector3 {
        worldDirection(local: Vector3(1, 0, 0))
    }

    /// World-space up direction (local `+Y`), normalized.
    public var up: Vector3 {
        worldDirection(local: Vector3(0, 1, 0))
    }

    /// Process-unique, never-reused identity for renderer visibility bookkeeping (Hi-Z occlusion
    /// classification carries results across frames keyed by this). A monotonic serial rather than
    /// the node's address: a deallocated node's address can be reused by a new node within a frame,
    /// which would hand the newcomer a stale visibility verdict.
    public let visibilityID: UInt64

    private static var nextVisibilityID: UInt64 = 1

    /// Creates an unparented node with no components.
    public init(name: String = "Node") {
        self.name = name
        self.visibilityID = Node.nextVisibilityID
        Node.nextVisibilityID &+= 1
    }

    // MARK: - Hierarchy

    /// Appends `node` as the last child, reparenting it from any previous parent.
    public func addChild(_ node: Node) {
        insertChild(node, at: children.count)
    }

    /// Inserts `node` at `index` (clamped), reparenting it if needed. Ignored if it would create a
    /// cycle (see ``canAddChild(_:)``).
    public func insertChild(_ node: Node, at index: Int) {
        guard canAddChild(node) else {
            return
        }

        var insertionIndex = max(0, min(index, children.count))
        if node.parent != nil {
            if node.parent === self,
               let existingIndex = children.firstIndex(where: { $0 === node }),
               existingIndex < insertionIndex {
                insertionIndex -= 1
            }
            node.removeFromParent()
        }
        children.insert(node, at: insertionIndex)
        node.parent = self
        node.propagateRevisionClock(revisionClock)
        node.markWorldTransformDirty()
        Node.bumpContentRevision(for: self)
    }

    /// Whether `node` can become a child without creating a cycle (not self, not an ancestor).
    public func canAddChild(_ node: Node) -> Bool {
        node !== self && !isDescendant(of: node)
    }

    /// Whether this node is anywhere below `possibleAncestor` in the hierarchy.
    public func isDescendant(of possibleAncestor: Node) -> Bool {
        var current = parent
        while let node = current {
            if node === possibleAncestor {
                return true
            }
            current = node.parent
        }
        return false
    }

    /// Removes `node` from this node's children if present.
    public func removeChild(_ node: Node) {
        if let index = children.firstIndex(where: { $0 === node }) {
            children.remove(at: index)
            node.parent = nil
            node.markWorldTransformDirty()
            Node.bumpContentRevision(for: self)
        }
    }

    /// Detaches this node from its parent, if any.
    public func removeFromParent() {
        parent?.removeChild(self)
    }

    // MARK: - Components

    /// Attaches `component`, moving it off any previous node and calling its
    /// ``ComponentAttachable/onAttach()`` if it conforms. No-op if already attached here.
    public func addComponent(_ component: Component) {
        if components.contains(where: { $0 === component }) {
            return
        }

        component.node?.removeComponent(component)
        component.node = self
        components.append(component)
        if component is MeshComponent || component is LightComponent || component is InstanceSetComponent {
            participatesInRenderIndex = true
        }
        Node.bumpContentRevision(for: self)

        if let attachable = component as? ComponentAttachable {
            attachable.onAttach()
        }
    }

    /// Returns the first attached component of type `T`, or `nil` if none is attached.
    public func getComponent<T: Component>(_ type: T.Type) -> T? {
        return components.first(where: { $0 is T }) as? T
    }

    /// Removes `component` if attached, calling its ``ComponentDetachable/onDetach()`` if it conforms.
    public func removeComponent(_ component: Component) {
        if let index = components.firstIndex(where: { $0 === component }) {
            components.remove(at: index)
            participatesInRenderIndex = components.contains {
                $0 is MeshComponent || $0 is LightComponent || $0 is InstanceSetComponent
            }
            if let detachable = component as? ComponentDetachable {
                detachable.onDetach()
            }
            component.node = nil
            Node.bumpContentRevision(for: self)
        }
    }

    // MARK: - Update

    /// Ticks this subtree's update-bearing components, for a node that is deliberately **outside**
    /// a ``Scene``.
    ///
    /// Nodes inside a scene are ticked from ``Scene/update(_:)``, which gathers the components
    /// answering ``Component/wantsFixedUpdate`` once per content revision and ticks that list — a
    /// scene of mostly-declarative content then costs update time proportional to what behaves, not
    /// to node count. This walk exists only for the host-owned nodes that never enter the graph, such
    /// as an editor viewport camera rig. Do not call it for a node in a scene: the scene already
    /// ticked it, and a second call double-steps it.
    func updateDetachedSubtree(deltaTime: Float) {
        for component in components where component.wantsFixedUpdate {
            component.update(deltaTime: deltaTime)
        }
        guard !children.isEmpty else { return }
        var stack = Array(children.reversed())
        while let node = stack.popLast() {
            for component in node.components where component.wantsFixedUpdate {
                component.update(deltaTime: deltaTime)
            }
            stack.append(contentsOf: node.children.reversed())
        }
    }

    // MARK: - Transform Helpers

    /// Transforms a local-space direction into world space and normalizes it.
    public func worldDirection(local direction: Vector3) -> Vector3 {
        let transformed = worldMatrix * Vector4(direction.x, direction.y, direction.z, 0)
        return Vector3(transformed.x, transformed.y, transformed.z).normalized()
    }

    /// Rotates this unparented node so its local `-Z` axis points at `target` with zero roll.
    ///
    /// Default behavior is byte-identical to the previous Euler implementation: the node keeps zero
    /// roll about the view direction. Pass `up` to control roll — see ``lookAt(target:up:)``.
    public func lookAt(target: Vector3) {
        let toTarget = target - position
        guard toTarget.length() > 0 else { return }

        // Preserve the historical zero-roll result exactly: the old path set the Z·Y·X Euler
        // rotation `(pitch, yaw, 0)`. Assigning through `rotation` routes the same angles through
        // the quaternion and keeps the exact Euler readback callers observed before.
        let forward = toTarget.normalized()
        let yaw = atan2(-forward.x, -forward.z)
        let pitch = asin(max(-1, min(1, forward.y)))
        self.rotation = Vector3(pitch, yaw, 0)
    }

    /// Rotates this unparented node so its local `-Z` axis points at `target`, using `up` as the
    /// reference to control roll about the view direction.
    ///
    /// Unlike ``lookAt(target:)`` (which forces zero roll), this preserves the roll implied by
    /// `up`: the node's local `+X` is placed perpendicular to both the view direction and `up`.
    /// No-op if `target` coincides with the node's position or `up` is parallel to the view
    /// direction.
    public func lookAt(target: Vector3, up: Vector3) {
        let toTarget = target - position
        guard toTarget.length() > 0 else { return }

        let forward = toTarget.normalized()
        // Local -Z looks along `forward`; build a right-handed basis (right, newUp, -forward).
        let right = Vector3.cross(forward, up)
        guard right.length() > 0 else { return }
        let r = right.normalized()
        let u = Vector3.cross(r, forward)

        // Rotation matrix whose columns are the world images of local +X/+Y/+Z.
        let rot = Matrix4x4([
            r.x, u.x, -forward.x, 0,
            r.y, u.y, -forward.y, 0,
            r.z, u.z, -forward.z, 0,
            0,   0,    0,         1
        ])
        self.orientation = Quaternion(rotationMatrix: rot)
    }

    private func markLocalTransformDirty() {
        isLocalTransformDirty = true
        markWorldTransformDirty()
    }

    private func markWorldTransformDirty() {
        guard invalidateWorldTransform(), !children.isEmpty else { return }
        var stack = Array(children.reversed())
        while let node = stack.popLast() {
            if node.invalidateWorldTransform() {
                stack.append(contentsOf: node.children.reversed())
            }
        }
    }

    /// Returns whether descendants need visiting. Already-dirty subtrees keep the same coalescing
    /// and version semantics as the recursive walk, without consuming one call frame per ancestor.
    private func invalidateWorldTransform() -> Bool {
        worldTransformVersion &+= 1
        if participatesInRenderIndex {
            Node.renderTransformRevision &+= 1
            revisionClock?.bumpRenderTransformRevision()
        }

        // Early-out on descendant traversal only: if this node is already world-dirty, its whole subtree
        // is too (dirtying always recurses, and a node only becomes clean via a `worldMatrix`
        // read, which cleans ancestors — never descendants). Skipping the walk keeps repeated
        // transform writes O(1) instead of O(subtree) per assignment.
        //
        // Version semantics stay sound for consumers: a descendant's version can only miss a bump
        // while that descendant is already dirty, and cached derivations (world bounds, render
        // index, Hi-Z signatures) read `worldMatrix` — which cleans the node — before sampling the
        // version, so no cache entry can be keyed to a version observed in a dirty state.
        if isWorldTransformDirty {
            return false
        }
        isWorldTransformDirty = true
        return true
    }
}
