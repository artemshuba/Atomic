import CoreGraphics
import Foundation

/// Conservative CPU-side gate for Stage 2 previous-frame Hi-Z culling.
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
        submission: SceneRenderSubmission,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> MetalHiZVisibilityCullingSignature {
        var viewHasher = Hasher()
        for index in 0 ..< 16 {
            viewHasher.combine(viewProjectionMatrix[index].bitPattern)
        }

        var itemHasher = Hasher()
        itemHasher.combine(submission.renderItems.count)
        for item in submission.renderItems {
            itemHasher.combine(MetalHiZVisibilityPass.objectID(for: item.node))
            itemHasher.combine(item.node.worldTransformVersion)
            itemHasher.combine(item.mesh.id)
            itemHasher.combine(item.mesh.contentVersion)
            itemHasher.combine(item.renderLayer.rawValue)
            itemHasher.combine(item.material?.cullMode.rawValue)
            itemHasher.combine((item.material?.rasterTransmission ?? 0) > 0.001)
            if let material = item.material {
                itemHasher.combine(ObjectIdentifier(material as AnyObject))
            }
        }

        return MetalHiZVisibilityCullingSignature(
            contentRevision: Node.contentRevision,
            drawableWidth: max(1, Int(drawableSize.width.rounded())),
            drawableHeight: max(1, Int(drawableSize.height.rounded())),
            viewProjectionHash: viewHasher.finalize(),
            renderItemPolicyHash: itemHasher.finalize()
        )
    }

    static func culledObjectIDsForCurrentFrame(
        isEnabled: Bool,
        previousOccludedIDs: [UInt64],
        previousSignature: MetalHiZVisibilityCullingSignature?,
        currentSignature: MetalHiZVisibilityCullingSignature
    ) -> Set<UInt64>? {
        guard isEnabled,
              let previousSignature,
              previousSignature == currentSignature,
              !previousOccludedIDs.isEmpty else {
            return nil
        }
        return Set(previousOccludedIDs)
    }
}
