import Foundation

/// Main-actor resource preload boundary for snapshot-driven Metal frame encoding.
///
/// Future off-main encoding should happen after this preparer has uploaded any live ``Mesh`` data
/// required by the frame. Passes that consume ``RenderFrameSnapshot`` can then resolve GPU buffers by
/// ``RenderMeshResourceKey`` without reading live scene objects on the worker queue.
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
        stats: inout RendererStats
    ) {
        guard !submission.renderItems.isEmpty, !snapshot.visibleItems.isEmpty else { return }

        for (item, snapshotItem) in zip(submission.renderItems, snapshot.visibleItems) {
            guard !item.mesh.vertices.isEmpty else { continue }
            if let targetIDs, !targetIDs.contains(snapshotItem.objectID) {
                continue
            }
            if let culledObjectIDs,
               snapshotItem.renderLayer == .main,
               snapshotItem.material.rasterTransmission <= 0.001,
               culledObjectIDs.contains(snapshotItem.visibilityObjectID) {
                continue
            }
            _ = resourceCache.buffers(for: item.mesh, stats: &stats)
        }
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
              !snapshot.visibleItems.isEmpty else {
            return
        }

        for (item, snapshotItem) in zip(submission.renderItems, snapshot.visibleItems) {
            guard settings.targetIDs.contains(snapshotItem.objectID) else { continue }
            selectionWirePass.prepareBuffers(for: item.mesh, edgeStyle: edgeStyle)
        }
    }

    func prepareShadowMeshes(
        submission: SceneRenderSubmission,
        snapshot: RenderFrameSnapshot,
        stats: inout RendererStats
    ) {
        guard !submission.shadowItems.isEmpty, !snapshot.shadowItems.isEmpty else { return }

        for (item, snapshotItem) in zip(submission.shadowItems, snapshot.shadowItems) {
            guard !item.mesh.vertices.isEmpty, snapshotItem.vertexCount > 0 else { continue }
            _ = resourceCache.buffers(for: item.mesh, stats: &stats)
        }
    }
}
