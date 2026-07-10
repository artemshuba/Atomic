import CoreGraphics
import Foundation

/// Conservative CPU-side gate for previous-frame Hi-Z culling.
///
/// The gate deliberately prefers disabling culling over risking a stale visibility decision. A
/// previous-frame occluded set is consumed only when the current frame's render inputs match the
/// signature of the frame that produced that set.
@MainActor
struct MetalHiZVisibilityCullingSignature: Equatable {
    var contentRevision: UInt64
    var drawableWidth: Int
    var drawableHeight: Int
    var viewProjectionHash: Int
    var renderItemPolicyHash: Int
}

@MainActor
enum MetalHiZVisibilityCullingGate {
    static func makeSignature(
        snapshot: RenderFrameSnapshot,
        viewProjectionMatrix: Matrix4x4
    ) -> MetalHiZVisibilityCullingSignature {
        let itemHash = renderItemPolicyHash(for: snapshot)
        return makeSignature(
            viewProjectionMatrix: viewProjectionMatrix,
            drawableWidth: snapshot.target.width,
            drawableHeight: snapshot.target.height,
            contentRevision: UInt64(truncatingIfNeeded: itemHash),
            renderItemPolicyHash: itemHash
        )
    }

    private static func makeSignature(
        viewProjectionMatrix: Matrix4x4,
        drawableWidth: Int,
        drawableHeight: Int,
        contentRevision: UInt64,
        renderItemPolicyHash: Int
    ) -> MetalHiZVisibilityCullingSignature {
        var viewHasher = Hasher()
        for index in 0 ..< 16 {
            viewHasher.combine(viewProjectionMatrix[index].bitPattern)
        }

        return MetalHiZVisibilityCullingSignature(
            contentRevision: contentRevision,
            drawableWidth: drawableWidth,
            drawableHeight: drawableHeight,
            viewProjectionHash: viewHasher.finalize(),
            renderItemPolicyHash: renderItemPolicyHash
        )
    }

    private static func renderItemPolicyHash(for snapshot: RenderFrameSnapshot) -> Int {
        // Reads only the hot POD array: the derived cull/transmission/depth-policy fields are
        // snapshot-time projections of the cold material, so this per-frame hash never walks the
        // material enum. The combine order and values match the pre-split hash exactly, so the
        // signature still changes precisely when these inputs change.
        var itemHasher = Hasher()
        let items = snapshot.visibleItems.hot
        itemHasher.combine(items.count)
        for item in items {
            itemHasher.combine(item.visibilityObjectID)
            itemHasher.combine(item.mesh.meshID)
            itemHasher.combine(item.mesh.contentVersion)
            itemHasher.combine(item.renderLayer.rawValue)
            itemHasher.combine(item.cullMode.rawValue)
            itemHasher.combine(item.rasterTransmission > 0.001)
            itemHasher.combine(item.depthPolicyHash)
            itemHasher.combine(item.worldBounds != nil)
            if let bounds = item.worldBounds {
                combine(bounds.min, into: &itemHasher)
                combine(bounds.max, into: &itemHasher)
            }
        }
        return itemHasher.finalize()
    }

    private static func combine(_ vector: Vector3, into hasher: inout Hasher) {
        hasher.combine(vector.x.bitPattern)
        hasher.combine(vector.y.bitPattern)
        hasher.combine(vector.z.bitPattern)
    }

    static func canConsumePreviousFrame(
        isEnabled: Bool,
        previousSignature: MetalHiZVisibilityCullingSignature?,
        currentSignature: MetalHiZVisibilityCullingSignature
    ) -> Bool {
        guard isEnabled, let previousSignature else { return false }
        return previousSignature == currentSignature
    }
}
