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
            appendUploadRequestIfNeeded(
                for: item.mesh,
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
                requestedKeys: &requestedKeys,
                requests: &requests,
                stats: &stats
            )
        }
        return requests
    }

    private func appendUploadRequestIfNeeded(
        for mesh: Mesh,
        requestedKeys: inout Set<RenderMeshResourceKey>,
        requests: inout [MetalMeshBufferUploadRequest],
        stats: inout RendererStats
    ) {
        let key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        if resourceCache.hasValidBuffers(for: key) {
            stats.meshCacheHitCount += 1
            return
        }

        stats.meshCacheMissCount += 1
        guard requestedKeys.insert(key).inserted else { return }
        requests.append(MetalMeshBufferUploadRequest(mesh: mesh))
    }
}
