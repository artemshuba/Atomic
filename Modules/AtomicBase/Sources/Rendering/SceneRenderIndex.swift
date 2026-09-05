// atomic-feature: renderer.culling_visibility

import Foundation
import simd

/// A persistent, camera-independent snapshot of a scene's renderable meshes plus a BVH over their
/// world bounds. It is rebuilt only when the scene's *content* changes — ``Node/contentRevision``
/// (structure / visibility / components). When transforms, stable-ID mesh geometry or padding change,
/// it is **incrementally updated** rather than rebuilt: only the affected entries are re-snapshotted,
/// and the BVH is refit bottom-up from their new bounds. A static scene viewed by a moving camera
/// reuses it every frame with no work at all; a scene with N moving or deforming renderables in M
/// total refreshes N entries after scanning M transform/version records.
///
/// Design (host engine request `005-raster-dynamic-bvh-refit`): FR shape 3
/// (per-entry transform versioning) selects the moved entries, and FR shape 1 (BVH refit) updates the
/// broad-phase bounds while keeping the tree topology. The refitted tree stays *correct* (every node
/// still encloses its subtree) but its *quality* can drift as objects move far from their original
/// clusters; a surface-area degradation threshold (``refitAreaGrowthRebuildThreshold``) falls back to
/// a full rebuild so cull cost never silently regresses. Content changes (add/remove/visibility/
/// component) always full-rebuild.
///
/// Entries are snapshotted (mesh, matrices, bounds, material, flags). Transform and stable-ID geometry
/// and bounds-padding mutations refresh the snapshot in place; structural/policy mutations bump
/// ``SceneRevisionClock/contentRevision`` and force a rebuild.
@MainActor
final class SceneRenderIndex {
    struct Entry {
        let node: Node
        /// The live component, so the collector can drive the existing `collectMesh` from the index
        /// (reading current transforms/bounds) instead of re-finding it via `getComponent`.
        let meshComponent: MeshComponent
        var mesh: Mesh
        let material: (any Material)?
        // Transform-derived fields: refreshed in place by an incremental transform update when only
        // this entry's owning node moved (content unchanged), so a moved renderable does not force a
        // full re-traversal + BVH rebuild.
        var worldMatrix: Matrix4x4
        var normalMatrix: simd_float3x3
        var worldBounds: AxisAlignedBoundingBox?
        /// Object-space displacement reach captured independently of the mesh generation.
        var boundsPadding: Float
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
        /// Entries re-snapshotted because their transform, stable-ID mesh generation or padding changed.
        var entriesUpdated = 0
        /// Full `rebuild(scene:...)` calls this update (0 or 1).
        var rebuildCount = 0
        /// Incremental BVH refits this update (0 or 1). Mutually exclusive with a rebuild.
        var refitCount = 0
    }

    private(set) var updateStats = UpdateStats()

    /// Indices into ``entries`` whose transform, stable-ID geometry or padding changed during the most recent
    /// incremental update, in ascending order. Reset by ``resetUpdateStats()`` each collect.
    ///
    /// Lets a consumer that caches per-entry derived data (the collector's emission cache) refresh
    /// exactly what moved instead of re-deriving the whole scene. It stays valid across the refit-
    /// quality rebuild fallback: that rebuild re-snapshots the same unchanged content, so it produces
    /// the same entries in the same order and only the already-listed movers hold new transforms. A
    /// *content* change is a different entry set entirely — consumers must key their cache on the
    /// scene's content/geometry revisions and re-derive when those move, not on this list.
    private(set) var changedEntryIndices: [Int] = []

    /// When `false`, a transform/geometry-only delta takes the full-rebuild path instead of the
    /// incremental update+refit — i.e. the pre-optimization behavior. Kept as a switch so a same-session
    /// A/B can measure incremental vs. rebuild in one
    /// process, and as a safety valve if a refit correctness issue is ever suspected in the field.
    /// Default `true` (incremental).
    var incrementalUpdatesEnabled = true

    /// Resets the per-update counters and the changed-entry list. Call once per collect before
    /// `rebuildIfNeeded`.
    func resetUpdateStats() {
        updateStats = UpdateStats()
        changedEntryIndices.removeAll(keepingCapacity: true)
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
    /// mesh, not its transform, so this mapping stays valid across transform-only updates; a geometry
    /// update that crosses the bounded/unbounded boundary rebuilds just this flat partition.
    private var boundedPayloadForEntry: [Int] = []
    /// Scratch reused across updates: the BVH payloads whose bounds changed this update. Kept as a
    /// member so the transform-update path allocates nothing per frame.
    private var changedPayloadsScratch: [Int] = []

    private var builtContentRevision: UInt64 = 0
    private var builtGeometryRevision: UInt64 = 0
    private var builtRenderTransformRevision: UInt64 = 0
    // Weak on purpose: an `ObjectIdentifier` is not enough — a deallocated scene's heap address
    // can be reused by the next scene, which (with per-scene revision clocks that restart per
    // scene) would validate this cache against a brand-new scene. A weak reference goes `nil`
    // when the built scene dies, so a same-address newcomer never matches.
    private weak var builtScene: Scene?
    private var hasBuilt = false

    /// Whether the cached snapshot still matches `scene`. The scene must be the *same live object*
    /// the cache was built from (per-scene revision clocks are only monotonic *within* one scene,
    /// so two identically-built scenes can share revision numbers), and three O(1) signals must all
    /// match: `contentRevision` (structure / visibility / components), `geometryRevision` (stable-ID
    /// mesh updates), and `renderTransformRevision` (a renderable moved). Camera movement bumps none
    /// of these, so a static scene viewed by a moving camera still reuses the snapshot every frame.
    func isValid(
        scene: Scene,
        contentRevision: UInt64,
        geometryRevision: UInt64,
        renderTransformRevision: UInt64
    ) -> Bool {
        hasBuilt
            && builtScene === scene
            && builtContentRevision == contentRevision
            && builtGeometryRevision == geometryRevision
            && builtRenderTransformRevision == renderTransformRevision
    }

    /// Whether the cached snapshot's *content* still matches `scene` (same live scene object, same
    /// ``SceneRevisionClock/contentRevision``) — regardless of transforms. When this holds but
    /// full validity does not, only transform and/or stable-ID geometry changed, so the cache can be
    /// updated incrementally instead of rebuilt.
    private func contentIsValid(scene: Scene, contentRevision: UInt64) -> Bool {
        hasBuilt && builtScene === scene && builtContentRevision == contentRevision
    }

    /// Brings the cache up to date for the current frame with the least work:
    ///   - fully valid (nothing changed, or only the camera moved) → no work;
    ///   - content unchanged but transforms/geometry advanced → incremental update + BVH refit, cost
    ///     proportional to the number of affected renderables;
    ///   - content changed (add/remove/visibility/component) → full rebuild.
    func rebuildIfNeeded(
        scene: Scene,
        contentRevision: UInt64,
        geometryRevision: UInt64,
        renderTransformRevision: UInt64
    ) {
        if isValid(
            scene: scene,
            contentRevision: contentRevision,
            geometryRevision: geometryRevision,
            renderTransformRevision: renderTransformRevision
        ) {
            return
        }
        if incrementalUpdatesEnabled, contentIsValid(scene: scene, contentRevision: contentRevision) {
            updateDynamicEntries(
                scene: scene,
                geometryRevision: geometryRevision,
                renderTransformRevision: renderTransformRevision
            )
            return
        }
        rebuild(
            scene: scene,
            contentRevision: contentRevision,
            geometryRevision: geometryRevision,
            renderTransformRevision: renderTransformRevision
        )
    }

    /// Rebuilds the snapshot + BVH by traversing `scene`, pruning invisible subtrees (matching the
    /// collector's traversal).
    func rebuild(
        scene: Scene,
        contentRevision: UInt64,
        geometryRevision: UInt64,
        renderTransformRevision: UInt64
    ) {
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
                    boundsPadding: component.boundsPadding,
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
        builtGeometryRevision = geometryRevision
        builtRenderTransformRevision = renderTransformRevision
        builtScene = scene
        hasBuilt = true
    }

    /// Incrementally refreshes entries whose owning node moved or whose stable-ID mesh generation
    /// changed, then refits the BVH from their new bounds. Assumes the scene *content* is unchanged
    /// (same entry set); the caller (`rebuildIfNeeded`) guarantees that.
    ///
    /// Cost is O(entries scanned) to detect changes plus O(changed entries + refit) to apply them. The
    /// scan is a single flat pass over cached values and live components (no graph walk or
    /// `getComponent`); the expensive part is proportional to how many entries actually changed.
    ///
    /// Falls back to a full rebuild if the refit degrades BVH quality past
    /// ``refitAreaGrowthRebuildThreshold`` (an object drifted far from its build-time cluster).
    private func updateDynamicEntries(
        scene: Scene,
        geometryRevision: UInt64,
        renderTransformRevision: UInt64
    ) {
        changedPayloadsScratch.removeAll(keepingCapacity: true)
        var updatedCount = 0
        var boundednessChanged = false
        // Mesh generation and bounds-padding edits bump the scene's geometry revision. The
        // per-entry mesh generation and padding must both be compared below; a scene revision
        // is only permission to inspect, not proof that one entry's derived bounds are current.
        // A stable-ID mesh swap or an in-place geometry generation always bumps the scene's geometry
        // revision (`MeshComponent.mesh` didSet; a *different* mesh id bumps the content revision and
        // rebuilds instead). So when the geometry revision is unchanged, no entry's mesh can have
        // changed and the per-entry mesh read — a `Mesh` struct copy, and ARC traffic on its buffers,
        // for every entry in the scene — is pure cost on the overwhelmingly common transform-only frame.
        let mayHaveGeometryChange = geometryRevision != builtGeometryRevision

        for entryIndex in entries.indices {
            let node = entries[entryIndex].node
            // Reading `worldMatrix` cleans the node so `worldTransformVersion` reflects the latest
            // write (a descendant of a dirty ancestor only re-bumps after its world matrix is read).
            let worldMatrix = node.worldMatrix
            let version = node.worldTransformVersion
            let transformChanged = version != entries[entryIndex].transformVersion
            var geometryChanged = false
            let currentPadding = mayHaveGeometryChange
                ? entries[entryIndex].meshComponent.boundsPadding : entries[entryIndex].boundsPadding
            let paddingChanged = mayHaveGeometryChange && currentPadding != entries[entryIndex].boundsPadding
            var currentMesh: Mesh?
            if mayHaveGeometryChange {
                let mesh = entries[entryIndex].meshComponent.mesh
                geometryChanged = mesh.id != entries[entryIndex].mesh.id
                    || mesh.contentVersion != entries[entryIndex].mesh.contentVersion
                currentMesh = mesh
            }
            guard transformChanged || geometryChanged || paddingChanged else { continue }

            updatedCount += 1
            changedEntryIndices.append(entryIndex)
            let wasBounded = entries[entryIndex].worldBounds != nil
            if geometryChanged, let currentMesh {
                entries[entryIndex].mesh = currentMesh
            }
            if transformChanged {
                entries[entryIndex].worldMatrix = worldMatrix
                entries[entryIndex].normalMatrix = node.worldNormalMatrix
                entries[entryIndex].transformVersion = version
            }
            entries[entryIndex].worldBounds = entries[entryIndex].meshComponent.worldBounds
            entries[entryIndex].boundsPadding = currentPadding
            let isBounded = entries[entryIndex].worldBounds != nil

            if wasBounded != isBounded {
                boundednessChanged = true
            } else if isBounded {
                let payload = boundedPayloadForEntry[entryIndex]
                changedPayloadsScratch.append(payload)
            }
        }

        updateStats.entriesUpdated += updatedCount

        if boundednessChanged {
            rebuildBoundsIndex()
        } else if !changedPayloadsScratch.isEmpty {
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
                        geometryRevision: geometryRevision,
                        renderTransformRevision: renderTransformRevision)
                return
            }
        }

        builtGeometryRevision = geometryRevision
        builtRenderTransformRevision = renderTransformRevision
    }

    /// Rebuilds only the cached bounds partition and BVH topology. This handles a streaming mesh
    /// becoming empty/non-empty without traversing the scene or counting as a full index rebuild.
    private func rebuildBoundsIndex() {
        boundedEntryIndices.removeAll(keepingCapacity: true)
        unboundedEntryIndices.removeAll(keepingCapacity: true)
        boundedPayloadForEntry.removeAll(keepingCapacity: true)

        for entryIndex in entries.indices {
            if entries[entryIndex].worldBounds != nil {
                boundedPayloadForEntry.append(boundedEntryIndices.count)
                boundedEntryIndices.append(entryIndex)
            } else {
                boundedPayloadForEntry.append(-1)
                unboundedEntryIndices.append(entryIndex)
            }
        }

        bvh = BoundingVolumeHierarchy(bounds: boundedEntryIndices.map { entries[$0].worldBounds! })
        builtRootSurfaceArea = bvh.rootBounds?.surfaceArea ?? 0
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
