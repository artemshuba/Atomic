import Foundation

/// Main-actor resource request boundary for snapshot-driven Metal frame encoding.
///
/// The preparer may read live ``Mesh`` values, but it only builds value upload requests for cache
/// misses. The render worker performs the actual Metal buffer creation before pass encoding, so
/// passes that consume ``RenderFrameSnapshot`` can resolve GPU buffers by ``RenderMeshResourceKey``
/// without reading live scene objects on the worker queue.
@MainActor
final class MetalFrameResourcePreparer {
    private let resourceCache: MetalResourceCache
    private let selectionWirePass: MetalSelectionWirePass
    /// Per-walk memo of the resource-cache verdict for each distinct mesh, indexed by
    /// ``RasterRenderItemHot/meshSlot`` (`nil` = not looked up yet this walk). Storage is reused.
    private var meshSlotVerdicts: [Bool?] = []
    private var meshesBySlot: [Mesh?] = []
    /// The material of the item that claimed each mesh slot in ``indexMeshes(_:)``, so a deferred
    /// mesh can request that material's textures alongside it.
    private var materialsBySlot: [(any Material)?] = []

    init(resourceCache: MetalResourceCache, selectionWirePass: MetalSelectionWirePass) {
        self.resourceCache = resourceCache
        self.selectionWirePass = selectionWirePass
    }

    func prepareVisibleMeshes(
        submission: SceneRenderSubmission,
        snapshot: RenderFrameSnapshot,
        culledObjectIDs: Set<UInt64>?,
        targetIDs: Set<RendererObjectID>? = nil,
        requestedKeys: inout Set<RenderMeshResourceKey>,
        stats: inout RendererStats
    ) -> [MetalMeshBufferUploadRequest] {
        guard !submission.renderItems.isEmpty, !snapshot.visibleItems.hot.isEmpty else { return [] }

        meshSlotVerdicts.removeAll(keepingCapacity: true)
        indexMeshes(submission.renderItems)
        defer { clearMeshIndex() }
        var requests: [MetalMeshBufferUploadRequest] = []
        // Snapshot items are not 1:1 with submission items (an instance-set cluster drawn per instance
        // becomes several), so each snapshot item finds its live mesh by the collector's mesh slot.
        for snapshotItem in snapshot.visibleItems.hot {
            guard let mesh = mesh(slot: snapshotItem.meshSlot), !mesh.vertices.isEmpty else { continue }
            if let targetIDs, !targetIDs.contains(snapshotItem.objectID) {
                continue
            }
            if let culledObjectIDs,
               snapshotItem.renderLayer == .main,
               snapshotItem.rasterTransmission <= 0.001,
               culledObjectIDs.contains(snapshotItem.visibilityObjectID) {
                continue
            }
            // Items overwhelmingly share meshes (grid10k: 10,000 items over 100 meshes), and the real
            // lookup below locks the resource cache and hashes a UUID key. Do it once per distinct
            // mesh and replay the memoized verdict for the rest — per-item hit/miss stats stay exactly
            // as before, but ~10k locked, hashed lookups per frame collapse to one per distinct mesh.
            let slot = Int(snapshotItem.meshSlot)
            if slot >= meshSlotVerdicts.count {
                meshSlotVerdicts.append(
                    contentsOf: repeatElement(nil, count: slot - meshSlotVerdicts.count + 1)
                )
            }
            if let memoizedHit = meshSlotVerdicts[slot] {
                if memoizedHit {
                    stats.meshCacheHitCount += 1
                } else {
                    stats.meshCacheMissCount += 1
                }
                continue
            }
            meshSlotVerdicts[slot] = appendUploadRequestIfNeeded(
                for: mesh,
                material: material(slot: snapshotItem.meshSlot),
                requestedKeys: &requestedKeys,
                requests: &requests,
                stats: &stats
            )
        }
        return requests
    }

    func prepareSelectionWireResources(
        settings: RendererObjectOutlineSettings?,
        submission: SceneRenderSubmission,
        snapshot: RenderFrameSnapshot
    ) {
        guard let settings,
              settings.isEnabled,
              !settings.targetIDs.isEmpty,
              let edgeStyle = settings.edgeStyle,
              edgeStyle.isEnabled,
              !submission.renderItems.isEmpty,
              !snapshot.visibleItems.hot.isEmpty else {
            return
        }

        indexMeshes(submission.renderItems)
        defer { clearMeshIndex() }
        for snapshotItem in snapshot.visibleItems.hot {
            guard settings.targetIDs.contains(snapshotItem.objectID),
                  let mesh = mesh(slot: snapshotItem.meshSlot) else { continue }
            selectionWirePass.prepareBuffers(for: mesh, edgeStyle: edgeStyle)
        }
    }

    func prepareShadowMeshes(
        submission: SceneRenderSubmission,
        snapshot: RenderFrameSnapshot,
        requestedKeys: inout Set<RenderMeshResourceKey>,
        stats: inout RendererStats
    ) -> [MetalMeshBufferUploadRequest] {
        guard !submission.shadowItems.isEmpty, !snapshot.shadowItems.hot.isEmpty else { return [] }

        var requests: [MetalMeshBufferUploadRequest] = []
        meshSlotVerdicts.removeAll(keepingCapacity: true)
        indexMeshes(submission.shadowItems)
        defer { clearMeshIndex() }
        for snapshotItem in snapshot.shadowItems.hot {
            guard let mesh = mesh(slot: snapshotItem.meshSlot), !mesh.vertices.isEmpty,
                  snapshotItem.vertexCount > 0 else { continue }
            // One locked, hashed cache lookup per distinct mesh, as for the visible items.
            let slot = Int(snapshotItem.meshSlot)
            if slot >= meshSlotVerdicts.count {
                meshSlotVerdicts.append(contentsOf: repeatElement(nil, count: slot - meshSlotVerdicts.count + 1))
            }
            if let memoizedHit = meshSlotVerdicts[slot] {
                if memoizedHit {
                    stats.meshCacheHitCount += 1
                } else {
                    stats.meshCacheMissCount += 1
                }
                continue
            }
            meshSlotVerdicts[slot] = appendUploadRequestIfNeeded(
                for: mesh,
                material: material(slot: snapshotItem.meshSlot),
                requestedKeys: &requestedKeys,
                requests: &requests,
                stats: &stats
            )
        }
        return requests
    }

    /// Live meshes by the collector's dense mesh slot (one mesh per slot within a collect).
    private func indexMeshes(_ items: [RenderItem]) {
        meshesBySlot.removeAll(keepingCapacity: true)
        materialsBySlot.removeAll(keepingCapacity: true)
        for item in items {
            let slot = Int(item.meshIdentitySlot)
            if slot >= meshesBySlot.count {
                let growth = slot - meshesBySlot.count + 1
                meshesBySlot.append(contentsOf: repeatElement(nil, count: growth))
                materialsBySlot.append(contentsOf: repeatElement(nil, count: growth))
            }
            if meshesBySlot[slot] == nil {
                meshesBySlot[slot] = item.mesh
                materialsBySlot[slot] = item.material
            }
        }
    }

    private func clearMeshIndex() {
        meshesBySlot.removeAll(keepingCapacity: true)
        materialsBySlot.removeAll(keepingCapacity: true)
    }

    private func mesh(slot: UInt32) -> Mesh? {
        let index = Int(slot)
        return index < meshesBySlot.count ? meshesBySlot[index] : nil
    }

    private func material(slot: UInt32) -> (any Material)? {
        let index = Int(slot)
        return index < materialsBySlot.count ? materialsBySlot[index] : nil
    }

    /// Requests a GPU upload for `mesh` when the cache holds no valid buffers for it.
    ///
    /// - Returns: `true` when the cache already had valid buffers (a hit), so a caller walking many
    ///   items that share one mesh can memoize the verdict instead of repeating the lookup — which
    ///   locks the resource cache and hashes a UUID-keyed ``RenderMeshResourceKey``.
    @discardableResult
    private func appendUploadRequestIfNeeded(
        for mesh: Mesh,
        material: (any Material)?,
        requestedKeys: inout Set<RenderMeshResourceKey>,
        requests: inout [MetalMeshBufferUploadRequest],
        stats: inout RendererStats
    ) -> Bool {
        let key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        if resourceCache.hasValidBuffers(for: key) {
            stats.meshCacheHitCount += 1
            return true
        }

        stats.meshCacheMissCount += 1
        guard requestedKeys.insert(key).inserted else { return false }
        // Under `.deferWithPlaceholder` the mesh is prepared off the frame path instead; with no
        // upload request its buffers stay absent and every raster pass skips it until published.
        if resourceCache.defersUnpreparedMesh(mesh, key: key, material: material) {
            stats.deferredMeshCount += 1
            return false
        }
        requests.append(MetalMeshBufferUploadRequest(mesh: mesh))
        return false
    }
}
