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
        submission: SceneRenderSubmission,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> MetalHiZVisibilityCullingSignature {
        let itemHash = renderItemPolicyHash(for: submission)
        return makeSignature(
            viewProjectionMatrix: viewProjectionMatrix,
            drawableWidth: max(1, Int(drawableSize.width.rounded())),
            drawableHeight: max(1, Int(drawableSize.height.rounded())),
            contentRevision: Node.contentRevision,
            renderItemPolicyHash: itemHash
        )
    }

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

    private static func renderItemPolicyHash(for submission: SceneRenderSubmission) -> Int {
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
        return itemHasher.finalize()
    }

    private static func renderItemPolicyHash(for snapshot: RenderFrameSnapshot) -> Int {
        var itemHasher = Hasher()
        itemHasher.combine(snapshot.visibleItems.count)
        for item in snapshot.visibleItems {
            itemHasher.combine(item.visibilityObjectID)
            itemHasher.combine(item.mesh.meshID)
            itemHasher.combine(item.mesh.contentVersion)
            itemHasher.combine(item.renderLayer.rawValue)
            itemHasher.combine(item.material.cullMode.rawValue)
            itemHasher.combine(item.material.rasterTransmission > 0.001)
            itemHasher.combine(materialDepthPolicyHash(item.material))
            itemHasher.combine(item.worldBounds != nil)
            if let bounds = item.worldBounds {
                combine(bounds.min, into: &itemHasher)
                combine(bounds.max, into: &itemHasher)
            }
        }
        return itemHasher.finalize()
    }

    private static func materialDepthPolicyHash(_ material: RasterMaterialSnapshot) -> Int {
        switch material {
        case .basic:
            return 0
        case .grid:
            return 1
        case .texture:
            return 2
        case .portalBackdrop:
            return 3
        case .shader(let material):
            var hasher = Hasher()
            hasher.combine(5)
            hasher.combine(material.shaderID)
            hasher.combine(material.rasterBlendMode.rawValue)
            hasher.combine(material.rasterTransmission.bitPattern)
            hasher.combine(material.fallback.lightingEnabled)
            hasher.combine(material.fallback.isEmissive)
            return hasher.finalize()
        case .fallback:
            return 4
        }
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
