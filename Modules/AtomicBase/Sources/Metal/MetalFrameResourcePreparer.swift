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
        var requests: [MetalMeshBufferUploadRequest] = []
        for (item, snapshotItem) in zip(submission.renderItems, snapshot.visibleItems.hot) {
            guard !item.mesh.vertices.isEmpty else { continue }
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
                for: item.mesh,
                material: item.material,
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

        for (item, snapshotItem) in zip(submission.renderItems, snapshot.visibleItems.hot) {
            guard settings.targetIDs.contains(snapshotItem.objectID) else { continue }
            selectionWirePass.prepareBuffers(for: item.mesh, edgeStyle: edgeStyle)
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
        for (item, snapshotItem) in zip(submission.shadowItems, snapshot.shadowItems.hot) {
            guard !item.mesh.vertices.isEmpty, snapshotItem.vertexCount > 0 else { continue }
            appendUploadRequestIfNeeded(
                for: item.mesh,
                material: item.material,
                requestedKeys: &requestedKeys,
                requests: &requests,
                stats: &stats
            )
        }
        return requests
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
