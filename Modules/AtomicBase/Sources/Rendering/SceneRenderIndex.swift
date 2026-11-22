// atomic-feature: renderer.culling_visibility

import Foundation
import simd

/// A persistent, camera-independent flat snapshot of renderable meshes, lights and particle sources.
/// Content changes (structure, visibility or components) rebuild it. Transform, stable-ID geometry
/// and padding changes scan M records and refresh only N affected entries; a static scene or camera
/// move reuses it without index work. The collector tests per-entry bounds in deterministic order.
///
/// No object BVH is maintained: neither collector path queried the former tree. Keeping complete
/// entries also preserves offscreen shadow casters and path-tracing pre-cull geometry.
@MainActor
final class SceneRenderIndex {
    struct Entry {
        let node: Node
        /// The live component, so the collector can drive the existing `collectMesh` from the index
        /// (reading current transforms/bounds) instead of re-finding it via `getComponent`. `nil` for
        /// an instance-set cluster.
        let meshComponent: MeshComponent?
        /// The live set for an instance-set cluster entry (one entry per cluster), else `nil`.
        let instanceSet: InstanceSetComponent?
        /// The cluster's index within ``instanceSet``.
        let instanceCluster: Int
        /// The set's world-space instances for the entry's current transform.
        var instances: RenderInstanceBlock?
        var mesh: Mesh
        let material: (any Material)?
        // Transform-derived fields: refreshed in place by an incremental transform update when only
        // this entry's owning node moved (content unchanged), so a moved renderable does not force a
        // full graph traversal.
        var worldMatrix: Matrix4x4
        var normalMatrix: simd_float3x3
        var worldBounds: AxisAlignedBoundingBox?
        /// Object-space displacement reach captured independently of the mesh generation.
        var boundsPadding: Float
        let castsShadows: Bool
        let contributesToPathTracing: Bool
        let renderLayer: MeshRenderLayer
        /// Whether the renderable only casts shadows (``MeshComponent/isShadowOnly``).
        let isShadowOnly: Bool
        /// `node.worldTransformVersion` at snapshot time; a mismatch means the mesh moved and the
        /// transform-derived fields above are stale.
        var transformVersion: UInt64

        /// Whether the live component resolves a level of detail per frame.
        @MainActor var hasLevelsOfDetail: Bool { !(meshComponent?.levelsOfDetail.isEmpty ?? true) }
        /// Whether this instance-set cluster chooses its mesh or visibility by camera distance
        /// (``InstanceSetComponent/levelsOfDetail``, `drawDistance`, `shadowDistance`). Unlike a mesh
        /// component's levels, the collector's emission cache handles these.
        @MainActor var usesInstanceDistance: Bool { instanceSet?.usesDistance ?? false }
        /// Read live (see the collector's index path).
        @MainActor var ignoresClipPlane: Bool { meshComponent?.ignoresClipPlane ?? instanceSet?.ignoresClipPlane ?? false }
        /// Read live, like ``ignoresClipPlane``.
        @MainActor var depthBias: MeshDepthBias { meshComponent?.depthBias ?? instanceSet?.depthBias ?? .none }
        /// Read live, like ``ignoresClipPlane``. Instance sets receive every channel.
        @MainActor var lightingChannels: LightingChannels { meshComponent?.lightingChannels ?? .all }
        /// The cluster's instance range in ``instances``.
        var instanceRange: Range<Int> { instances?.clusterRanges[instanceCluster] ?? 0..<1 }
    }

    /// Per-update accounting for refreshed snapshots, not total scan cost. Reset each collect via
    /// ``resetUpdateStats()``.
    struct UpdateStats: Equatable {
        /// Entries re-snapshotted because their transform, stable-ID mesh generation or padding changed.
        var entriesUpdated = 0
        /// Full `rebuild(scene:...)` calls this update (0 or 1).
        var rebuildCount = 0
        /// Compatibility accounting: the flat index performs no object-BVH refits.
        var refitCount: Int { 0 }
    }

    private(set) var updateStats = UpdateStats()

    /// Indices into ``entries`` whose transform, stable-ID geometry or padding changed during the most recent
    /// incremental update, in ascending order. Reset by ``resetUpdateStats()`` each collect.
    ///
    /// Lets a consumer that caches per-entry derived data (the collector's emission cache) refresh
    /// exactly what moved instead of re-deriving the whole scene. A content change defines a new
    /// entry set: consumers must key their cache on scene content/geometry revisions, not this list.
    private(set) var changedEntryIndices: [Int] = []

    /// When `false`, a transform/geometry-only delta takes the full-rebuild path instead of the
    /// incremental entry update — i.e. the pre-optimization behavior. Kept as a switch so a same-session
    /// A/B can measure incremental vs. rebuild in one
    /// process, and as a safety valve if an incremental-update correctness issue is ever suspected in the field.
    /// Default `true` (incremental).
    var incrementalUpdatesEnabled = true

    /// Resets the per-update counters and the changed-entry list. Call once per collect before
    /// `rebuildIfNeeded`.
    func resetUpdateStats() {
        updateStats = UpdateStats()
        changedEntryIndices.removeAll(keepingCapacity: true)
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
    ///   - content unchanged but transforms/geometry advanced → scan records and refresh changed entries;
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

    /// Rebuilds the flat snapshot by traversing `scene`, pruning invisible subtrees (matching the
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

        var stack: [Node] = [scene.root]
        while let node = stack.popLast() {
            guard node.isVisible else { continue }
            if let set = node.getComponent(InstanceSetComponent.self), !set.transforms.isEmpty {
                let block = set.block(worldMatrix: node.worldMatrix, transformVersion: node.worldTransformVersion)
                for cluster in block.clusterRanges.indices {
                    entries.append(Entry(
                        node: node,
                        meshComponent: nil,
                        instanceSet: set,
                        instanceCluster: cluster,
                        instances: block,
                        mesh: set.mesh,
                        material: set.material,
                        worldMatrix: node.worldMatrix,
                        normalMatrix: node.worldNormalMatrix,
                        worldBounds: block.clusterWorldBounds[cluster],
                        boundsPadding: 0,
                        castsShadows: set.castsShadows,
                        contributesToPathTracing: set.contributesToPathTracing,
                        renderLayer: set.renderLayer,
                        isShadowOnly: set.isShadowOnly,
                        transformVersion: node.worldTransformVersion
                    ))
                }
            }
            if let component = node.getComponent(MeshComponent.self) {
                let bounds = component.worldBounds
                entries.append(Entry(
                    node: node,
                    meshComponent: component,
                    instanceSet: nil,
                    instanceCluster: 0,
                    instances: nil,
                    mesh: component.mesh,
                    material: component.material,
                    worldMatrix: node.worldMatrix,
                    normalMatrix: node.worldNormalMatrix,
                    worldBounds: bounds,
                    boundsPadding: component.boundsPadding,
                    castsShadows: component.castsShadows,
                    contributesToPathTracing: component.contributesToPathTracing,
                    renderLayer: component.renderLayer,
                    isShadowOnly: component.isShadowOnly,
                    transformVersion: node.worldTransformVersion
                ))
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

        builtContentRevision = contentRevision
        builtGeometryRevision = geometryRevision
        builtRenderTransformRevision = renderTransformRevision
        builtScene = scene
        hasBuilt = true
    }

    /// Incrementally refreshes entries whose owning node moved or whose stable-ID mesh generation
    /// changed. Assumes the scene *content* is unchanged
    /// (same entry set); the caller (`rebuildIfNeeded`) guarantees that.
    ///
    /// Cost is O(entries scanned) to detect changes plus O(changed entries) to apply them. The
    /// scan is a single flat pass over cached values and live components (no graph walk or
    /// `getComponent`); the expensive part is proportional to how many entries actually changed.
    ///
    private func updateDynamicEntries(
        geometryRevision: UInt64,
        renderTransformRevision: UInt64
    ) {
        var updatedCount = 0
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
            // A set's mesh, transforms and padding change only by assignment, which is a content change
            // (full rebuild); here only its node can have moved.
            if let set = entries[entryIndex].instanceSet {
                guard transformChanged else { continue }
                updatedCount += 1
                changedEntryIndices.append(entryIndex)
                let block = set.block(worldMatrix: worldMatrix, transformVersion: version)
                entries[entryIndex].instances = block
                entries[entryIndex].worldMatrix = worldMatrix
                entries[entryIndex].normalMatrix = node.worldNormalMatrix
                entries[entryIndex].transformVersion = version
                entries[entryIndex].worldBounds = block.clusterWorldBounds[entries[entryIndex].instanceCluster]
                continue
            }
            guard let meshComponent = entries[entryIndex].meshComponent else { continue }
            var geometryChanged = false
            let currentPadding = mayHaveGeometryChange
                ? meshComponent.boundsPadding : entries[entryIndex].boundsPadding
            let paddingChanged = mayHaveGeometryChange && currentPadding != entries[entryIndex].boundsPadding
            var currentMesh: Mesh?
            if mayHaveGeometryChange {
                let mesh = meshComponent.mesh
                geometryChanged = mesh.id != entries[entryIndex].mesh.id
                    || mesh.contentVersion != entries[entryIndex].mesh.contentVersion
                currentMesh = mesh
            }
            guard transformChanged || geometryChanged || paddingChanged else { continue }

            updatedCount += 1
            changedEntryIndices.append(entryIndex)
            if geometryChanged, let currentMesh {
                entries[entryIndex].mesh = currentMesh
            }
            if transformChanged {
                entries[entryIndex].worldMatrix = worldMatrix
                entries[entryIndex].normalMatrix = node.worldNormalMatrix
                entries[entryIndex].transformVersion = version
            }
            entries[entryIndex].worldBounds = meshComponent.worldBounds
            entries[entryIndex].boundsPadding = currentPadding
        }

        updateStats.entriesUpdated += updatedCount

        builtGeometryRevision = geometryRevision
        builtRenderTransformRevision = renderTransformRevision
    }

}
