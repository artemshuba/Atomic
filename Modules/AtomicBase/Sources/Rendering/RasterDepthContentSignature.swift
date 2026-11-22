import Foundation

/// Frozen depth-producing state shared by shadow caching and conservative Hi-Z reuse. Material
/// coverage is projected once per captured material, so this scan touches only hot value data.
/// This is an in-process cache fingerprint, not a persistent asset ID or GPU resource identity.
///
/// The signature does not depend on the items' order. The items arrive in render-state order, which
/// follows material identity: giving one object its own material (an editor hover highlight) moves it
/// in that order without changing any depth, and must not read as new depth content.
enum RasterDepthContentSignature {
    /// Odd multiplier that remixes each item's hash for the second, xor-combined accumulator, so two
    /// item sets with the same wrapping sum are still told apart.
    private static let remix: UInt64 = 0x9E37_79B9_7F4A_7C15

    static func hash(items: [RasterRenderItemHot], clipPlane: ClipPlane?) -> Int {
        // Commutative combination of independent per-item hashes: a sum and a remixed xor.
        var sum: UInt64 = 0
        var mixed: UInt64 = 0
        for item in items {
            let itemHash = UInt64(bitPattern: Int64(hash(item: item)))
            sum &+= itemHash
            mixed ^= itemHash &* remix
        }

        var hasher = Hasher()
        hasher.combine(clipPlane?.equation)
        hasher.combine(clipPlane?.boundEquation)
        hasher.combine(items.count)
        hasher.combine(sum)
        hasher.combine(mixed)
        return hasher.finalize()
    }

    private static func hash(item: RasterRenderItemHot) -> Int {
        var hasher = Hasher()
        hasher.combine(item.visibilityObjectID)
        hasher.combine(item.mesh)
        let columns = item.worldMatrix.simdMatrix.columns
        hasher.combine(columns.0)
        hasher.combine(columns.1)
        hasher.combine(columns.2)
        hasher.combine(columns.3)
        // An instance-set cluster's instance transforms change exactly when its block generation does.
        hasher.combine(item.instanceCount)
        hasher.combine(item.instanceGeneration)
        hasher.combine(item.renderLayer.rawValue)
        hasher.combine(item.ignoresClipPlane)
        // Moves the camera depth the mesh writes (Hi-Z), though not its shadow-map depth.
        hasher.combine(item.depthBias)
        hasher.combine(item.cullMode.rawValue)
        hasher.combine(item.rasterTransmission > 0.001)
        hasher.combine(item.depthPolicyHash)
        hasher.combine(item.castsShadow)
        hasher.combine(item.worldBounds != nil)
        if let bounds = item.worldBounds {
            hasher.combine(bounds.min.x); hasher.combine(bounds.min.y); hasher.combine(bounds.min.z)
            hasher.combine(bounds.max.x); hasher.combine(bounds.max.y); hasher.combine(bounds.max.z)
        }
        return hasher.finalize()
    }
}
