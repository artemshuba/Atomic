import Foundation
import simd

/// A persistent, camera-independent snapshot of a scene's renderable meshes plus a BVH over their
/// world bounds. It is rebuilt only when the scene's *content* changes — ``Node/contentRevision``
/// (structure / visibility / components) or any indexed node's ``Node/worldTransformVersion`` (a mesh
/// moved). A static scene viewed by a moving camera therefore reuses it every frame: the collector
/// then only frustum-culls via the BVH instead of walking the graph and recomputing transforms and
/// bounds for every node.
///
/// Entries are snapshotted (matrices, bounds, material, flags). That is safe because every mutation
/// that would change them bumps one of the two validity signals above, forcing a rebuild.
@MainActor
final class SceneRenderIndex {
    struct Entry {
        let node: Node
        /// The live component, so the collector can drive the existing `collectMesh` from the index
        /// (reading current transforms/bounds) instead of re-finding it via `getComponent`.
        let meshComponent: MeshComponent
        let mesh: Mesh
        let material: (any Material)?
        let worldMatrix: Matrix4x4
        let normalMatrix: simd_float3x3
        let worldBounds: AxisAlignedBoundingBox?
        let castsShadows: Bool
        let contributesToPathTracing: Bool
        let renderLayer: MeshRenderLayer
        /// `node.worldTransformVersion` at build time; a mismatch means the mesh moved.
        let transformVersion: UInt64
    }

    private(set) var entries: [Entry] = []
    /// Visible light nodes, gathered alongside meshes so the per-frame collect never walks the graph.
    /// Kept as `(node, component)` pairs read live each frame (position/intensity), so light *movement*
    /// needs no index rebuild — only light add/remove/visibility (which bumps `contentRevision`) does.
    private(set) var lightComponents: [(node: Node, component: LightComponent)] = []
    /// Particle sources (billboards, emitters), gathered alongside meshes/lights so the per-frame
    /// collect never walks the graph. Captured as `(node, component)` and read live each frame, so a
    /// source's *movement* or simulation update needs no index rebuild — only add/remove/visibility
    /// (which bumps `contentRevision`) does.
    private(set) var particleSources: [(node: Node, component: ParticleSource)] = []
    private(set) var bvh = BoundingVolumeHierarchy(bounds: [])
    /// `bvh` payload → `entries` index (only entries that have world bounds are in the BVH).
    private(set) var boundedEntryIndices: [Int] = []
    /// Entries without world bounds: never frustum-culled (always considered visible).
    private(set) var unboundedEntryIndices: [Int] = []

    private var builtContentRevision: UInt64 = 0
    private var builtRenderTransformRevision: UInt64 = 0
    // Weak on purpose: an `ObjectIdentifier` is not enough — a deallocated scene's heap address
    // can be reused by the next scene, which (with per-scene revision clocks that restart per
    // scene) would validate this cache against a brand-new scene. A weak reference goes `nil`
    // when the built scene dies, so a same-address newcomer never matches.
    private weak var builtScene: Scene?
    private var hasBuilt = false

    /// Whether the cached snapshot still matches `scene`. The scene must be the *same live object*
    /// the cache was built from (per-scene revision clocks are only monotonic *within* one scene,
    /// so two identically-built scenes can share revision numbers), and two O(1) signals must both
    /// match:
    /// `contentRevision` (structure / visibility / components) and `renderTransformRevision` (a
    /// renderable node moved). The collector now builds render items from the cached per-entry
    /// matrices/bounds, so a moved occluder/occludee *does* require a rebuild — but camera movement
    /// (no mesh/light component) bumps neither signal, so a static scene viewed by a moving camera
    /// still reuses the snapshot every frame.
    func isValid(scene: Scene, contentRevision: UInt64, renderTransformRevision: UInt64) -> Bool {
        hasBuilt
            && builtScene === scene
            && builtContentRevision == contentRevision
            && builtRenderTransformRevision == renderTransformRevision
    }

    /// Rebuilds the snapshot + BVH only if the cache is stale.
    func rebuildIfNeeded(scene: Scene, contentRevision: UInt64, renderTransformRevision: UInt64) {
        guard !isValid(scene: scene, contentRevision: contentRevision, renderTransformRevision: renderTransformRevision) else { return }
        rebuild(scene: scene, contentRevision: contentRevision, renderTransformRevision: renderTransformRevision)
    }

    /// Rebuilds the snapshot + BVH by traversing `scene`, pruning invisible subtrees (matching the
    /// collector's traversal).
    func rebuild(scene: Scene, contentRevision: UInt64, renderTransformRevision: UInt64) {
        entries.removeAll(keepingCapacity: true)
        lightComponents.removeAll(keepingCapacity: true)
        particleSources.removeAll(keepingCapacity: true)
        boundedEntryIndices.removeAll(keepingCapacity: true)
        unboundedEntryIndices.removeAll(keepingCapacity: true)

        var stack: [Node] = [scene.root]
        while let node = stack.popLast() {
            guard node.isVisible else { continue }
            if let component = node.getComponent(MeshComponent.self) {
                let bounds = component.worldBounds
                let index = entries.count
                entries.append(Entry(
                    node: node,
                    meshComponent: component,
                    mesh: component.mesh,
                    material: component.material,
                    worldMatrix: node.worldMatrix,
                    normalMatrix: node.worldNormalMatrix,
                    worldBounds: bounds,
                    castsShadows: component.castsShadows,
                    contributesToPathTracing: component.contributesToPathTracing,
                    renderLayer: component.renderLayer,
                    transformVersion: node.worldTransformVersion
                ))
                if bounds != nil {
                    boundedEntryIndices.append(index)
                } else {
                    unboundedEntryIndices.append(index)
                }
            }
            if let light = node.getComponent(LightComponent.self) {
                lightComponents.append((node, light))
            }
            for component in node.components {
                if let source = component as? ParticleSource {
                    particleSources.append((node, source))
                }
            }
            stack.append(contentsOf: node.children)
        }

        let bounds = boundedEntryIndices.map { entries[$0].worldBounds! }
        bvh = BoundingVolumeHierarchy(bounds: bounds)
        builtContentRevision = contentRevision
        builtRenderTransformRevision = renderTransformRevision
        builtScene = scene
        hasBuilt = true
    }

    /// Calls `visit` for each entry index that survives the frustum broad phase: BVH-culled bounded
    /// entries plus all unbounded entries.
    func traverseVisible(frustum: Frustum, visit: (Int) -> Void) {
        bvh.traverse(accept: { frustum.intersects($0) }, visit: { payload in
            visit(boundedEntryIndices[payload])
        })
        for index in unboundedEntryIndices {
            visit(index)
        }
    }
}
