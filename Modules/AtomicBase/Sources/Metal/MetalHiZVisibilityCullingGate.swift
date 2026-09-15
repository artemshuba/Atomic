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
        let itemHash = RasterDepthContentSignature.hash(items: snapshot.visibleItems.hot,
                                                       clipPlane: snapshot.clipPlane)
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

    static func canConsumePreviousFrame(
        isEnabled: Bool,
        previousSignature: MetalHiZVisibilityCullingSignature?,
        currentSignature: MetalHiZVisibilityCullingSignature
    ) -> Bool {
        guard isEnabled, let previousSignature else { return false }
        return previousSignature == currentSignature
    }
}
