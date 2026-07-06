import Foundation
import simd

/// A persistent, camera-independent snapshot of a scene's renderable meshes plus a BVH over their
/// world bounds. It is rebuilt only when the scene's *content* changes — ``Node/contentRevision``
/// (structure / visibility / components). When only *transforms* changed (a renderable moved but the
/// content is otherwise unchanged) it is **incrementally updated** rather than rebuilt: only the
/// entries whose ``Node/worldTransformVersion`` advanced are re-snapshotted, and the BVH is refit
/// bottom-up from those entries' new bounds. A static scene viewed by a moving camera reuses it every
/// frame with no work at all (neither revision changes); a scene with N moving renderables in M total
/// costs per-frame index work proportional to N, not M.
///
/// Design (see host engine request `005-raster-dynamic-bvh-refit`): FR shape 3
/// (per-entry transform versioning) selects the moved entries, and FR shape 1 (BVH refit) updates the
/// broad-phase bounds while keeping the tree topology. The refitted tree stays *correct* (every node
/// still encloses its subtree) but its *quality* can drift as objects move far from their original
/// clusters; a surface-area degradation threshold (``refitAreaGrowthRebuildThreshold``) falls back to
/// a full rebuild so cull cost never silently regresses. Content changes (add/remove/visibility/
/// component) always full-rebuild.
///
/// Entries are snapshotted (matrices, bounds, material, flags). Transform-only mutations refresh the
/// snapshot in place via ``updateTransforms(scene:renderTransformRevision:)``; every other mutation
/// bumps ``SceneRevisionClock/contentRevision`` and forces a rebuild.
@MainActor
final class SceneRenderIndex {
    struct Entry {
        let node: Node
        /// The live component, so the collector can drive the existing `collectMesh` from the index
        /// (reading current transforms/bounds) instead of re-finding it via `getComponent`.
        let meshComponent: MeshComponent
        let mesh: Mesh
        let material: (any Material)?
        // Transform-derived fields: refreshed in place by an incremental transform update when only
        // this entry's owning node moved (content unchanged), so a moved renderable does not force a
        // full re-traversal + BVH rebuild.
        var worldMatrix: Matrix4x4
        var normalMatrix: simd_float3x3
        var worldBounds: AxisAlignedBoundingBox?
        let castsShadows: Bool
        let contributesToPathTracing: Bool
        let renderLayer: MeshRenderLayer
        /// `node.worldTransformVersion` at snapshot time; a mismatch means the mesh moved and the
        /// transform-derived fields above are stale.
        var transformVersion: UInt64
    }

    /// Per-update accounting so a test / stats overlay can prove the incremental path is doing work
    /// proportional to what moved (FR acceptance 1). Reset at the start of each collect via
    /// ``resetUpdateStats()``.
    struct UpdateStats: Equatable {
        /// Entries re-snapshotted because their node's transform version advanced this update.
        var entriesUpdated = 0
        /// Full `rebuild(scene:...)` calls this update (0 or 1).
        var rebuildCount = 0
        /// Incremental BVH refits this update (0 or 1). Mutually exclusive with a rebuild.
        var refitCount = 0
    }

    private(set) var updateStats = UpdateStats()

    /// When `false`, a transform-only delta takes the full-rebuild path instead of the incremental
    /// update+refit — i.e. the pre-optimization behavior. Kept as a switch so a same-session A/B
    /// can measure incremental vs. rebuild in one
    /// process, and as a safety valve if a refit correctness issue is ever suspected in the field.
    /// Default `true` (incremental).
    var incrementalUpdatesEnabled = true

    /// Resets the per-update counters. Call once per collect before `rebuildIfNeeded`.
    func resetUpdateStats() {
        updateStats = UpdateStats()
    }

    /// Refit-vs-rebuild threshold: if a bottom-up refit grows the BVH root's surface area past this
    /// multiple of its freshly-built area, the tree's leaf partition no longer fits the geometry well
    /// and a full rebuild restores cull quality. `4×` is deliberately loose — refit is correct at any
    /// growth, this only bounds *quality* loss on pathological drift (an object teleporting across the
    /// world), which is rare per frame.
    static let refitAreaGrowthRebuildThreshold: Float = 4.0
    /// Root-node surface area of the most recent full build, the denominator for the growth check.
    private var builtRootSurfaceArea: Float = 0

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
    /// `entries` index → its BVH payload (position in ``boundedEntryIndices``), or `-1` for unbounded
    /// entries. Lets a transform update map a moved entry straight to the payload the BVH refit keys
    /// on, without scanning ``boundedEntryIndices``. Whether an entry is bounded is a property of its
    /// mesh, not its transform, so this mapping stays valid across transform-only updates.
    private var boundedPayloadForEntry: [Int] = []
    /// Scratch reused across updates: the BVH payloads whose bounds changed this update. Kept as a
    /// member so the transform-update path allocates nothing per frame.
    private var changedPayloadsScratch: [Int] = []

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

    /// Whether the cached snapshot's *content* still matches `scene` (same live scene object, same
    /// ``SceneRevisionClock/contentRevision``) — regardless of transforms. When this holds but
    /// ``isValid(scene:contentRevision:renderTransformRevision:)`` does not, only transforms moved, so
    /// the cache can be updated incrementally instead of rebuilt.
    private func contentIsValid(scene: Scene, contentRevision: UInt64) -> Bool {
        hasBuilt && builtScene === scene && builtContentRevision == contentRevision
    }

    /// Brings the cache up to date for the current frame with the least work:
    ///   - fully valid (nothing changed, or only the camera moved) → no work;
    ///   - content unchanged but transforms moved → incremental transform update + BVH refit, cost
    ///     proportional to the number of moved renderables;
    ///   - content changed (add/remove/visibility/component) → full rebuild.
    func rebuildIfNeeded(scene: Scene, contentRevision: UInt64, renderTransformRevision: UInt64) {
        if isValid(scene: scene, contentRevision: contentRevision, renderTransformRevision: renderTransformRevision) {
            return
        }
        if incrementalUpdatesEnabled, contentIsValid(scene: scene, contentRevision: contentRevision) {
            updateTransforms(scene: scene, renderTransformRevision: renderTransformRevision)
            return
        }
        rebuild(scene: scene, contentRevision: contentRevision, renderTransformRevision: renderTransformRevision)
    }

    /// Rebuilds the snapshot + BVH by traversing `scene`, pruning invisible subtrees (matching the
    /// collector's traversal).
    func rebuild(scene: Scene, contentRevision: UInt64, renderTransformRevision: UInt64) {
        updateStats.rebuildCount += 1
        entries.removeAll(keepingCapacity: true)
        lightComponents.removeAll(keepingCapacity: true)
        particleSources.removeAll(keepingCapacity: true)
        boundedEntryIndices.removeAll(keepingCapacity: true)
        unboundedEntryIndices.removeAll(keepingCapacity: true)
        boundedPayloadForEntry.removeAll(keepingCapacity: true)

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
                    boundedPayloadForEntry.append(boundedEntryIndices.count)
                    boundedEntryIndices.append(index)
                } else {
                    boundedPayloadForEntry.append(-1)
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
        builtRootSurfaceArea = bvh.rootBounds?.surfaceArea ?? 0
        builtContentRevision = contentRevision
        builtRenderTransformRevision = renderTransformRevision
        builtScene = scene
        hasBuilt = true
    }

    /// Incrementally refreshes the transform-derived snapshot fields for the entries whose owning node
    /// moved since the last build/update, then refits the BVH from their new bounds. Assumes the scene
    /// *content* is unchanged (same entry set); the caller (`rebuildIfNeeded`) guarantees that.
    ///
    /// Cost is O(entries scanned) to detect movers plus O(moved entries + refit) to apply them. The
    /// scan is unavoidable without a per-scene moved-node list, but it is a single flat pass over value
    /// data (no graph walk, no per-node `getComponent`); the expensive part — re-snapshot + BVH work —
    /// is proportional to how many entries actually moved (FR acceptance 1).
    ///
    /// Falls back to a full rebuild if the refit degrades BVH quality past
    /// ``refitAreaGrowthRebuildThreshold`` (an object drifted far from its build-time cluster).
    private func updateTransforms(scene: Scene, renderTransformRevision: UInt64) {
        changedPayloadsScratch.removeAll(keepingCapacity: true)
        var movedCount = 0

        for entryIndex in entries.indices {
            let node = entries[entryIndex].node
            // Reading `worldMatrix` cleans the node so `worldTransformVersion` reflects the latest
            // write (a descendant of a dirty ancestor only re-bumps after its world matrix is read).
            let worldMatrix = node.worldMatrix
            let version = node.worldTransformVersion
            guard version != entries[entryIndex].transformVersion else { continue }

            movedCount += 1
            entries[entryIndex].worldMatrix = worldMatrix
            entries[entryIndex].normalMatrix = node.worldNormalMatrix
            entries[entryIndex].worldBounds = entries[entryIndex].meshComponent.worldBounds
            entries[entryIndex].transformVersion = version

            let payload = boundedPayloadForEntry[entryIndex]
            if payload >= 0 {
                changedPayloadsScratch.append(payload)
            }
        }

        updateStats.entriesUpdated += movedCount

        if !changedPayloadsScratch.isEmpty {
            bvh.refit(changedPayloads: changedPayloadsScratch) { payload in
                // `payload` indexes `boundedEntryIndices`; a bounded entry always has world bounds.
                entries[boundedEntryIndices[payload]].worldBounds ?? AxisAlignedBoundingBox(min: .zero, max: .zero)
            }
            updateStats.refitCount += 1

            // Quality guard: if the refit blew the root bounds up far beyond the built area, the
            // partition no longer fits — rebuild to restore cull tightness. Rare per frame.
            let refitArea = bvh.rootBounds?.surfaceArea ?? 0
            if builtRootSurfaceArea > 0,
               refitArea > builtRootSurfaceArea * Self.refitAreaGrowthRebuildThreshold {
                rebuild(scene: scene,
                        contentRevision: builtContentRevision,
                        renderTransformRevision: renderTransformRevision)
                return
            }
        }

        builtRenderTransformRevision = renderTransformRevision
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
