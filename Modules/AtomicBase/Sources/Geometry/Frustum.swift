import Foundation
import simd

/// A view frustum derived from a view-projection matrix, used for culling axis-aligned bounds.
public struct Frustum: Sendable {
    /// View-projection matrix used to derive the frustum planes/tests.
    public var viewProjectionMatrix: Matrix4x4 {
        didSet { clipMatrix = viewProjectionMatrix.simdMatrix }
    }

    /// The view-projection captured as a SIMD matrix once, up front. `intersects` runs once per mesh on
    /// the culling hot path and the matrix is constant for every mesh in a frame, so it must not
    /// re-extract it via 16 `Matrix4x4` subscripts (each a bounds check + `index / 4` / `index % 4` +
    /// nested subscript) on every call. Kept in sync if `viewProjectionMatrix` is reassigned.
    private var clipMatrix: simd_float4x4

    /// Creates a frustum from a view-projection matrix.
    public init(viewProjectionMatrix: Matrix4x4) {
        self.viewProjectionMatrix = viewProjectionMatrix
        self.clipMatrix = viewProjectionMatrix.simdMatrix
    }

    /// Whether `bounds` lies at least partially inside the frustum (conservative: may return `true`
    /// for some boxes just outside). Used by the render collector for per-mesh culling.
    public func intersects(_ bounds: AxisAlignedBoundingBox) -> Bool {
        let minB = bounds.min
        let maxB = bounds.max
        var combinedOutsideMask: UInt8 = 0b11_1111

        func includeCorner(_ x: Float, _ y: Float, _ z: Float) {
            // One SIMD matrix·vector (clip = M · [x, y, z, 1]) instead of 16 scalar subscripts and
            // multiplies. Equivalent to the previous per-row dot products: the rows of the source
            // matrix map to clip x/y/z/w.
            let clip = clipMatrix * SIMD4<Float>(x, y, z, 1)
            var outsideMask: UInt8 = 0
            if clip.x + clip.w < 0 { outsideMask |= 1 << 0 }
            if -clip.x + clip.w < 0 { outsideMask |= 1 << 1 }
            if clip.y + clip.w < 0 { outsideMask |= 1 << 2 }
            if -clip.y + clip.w < 0 { outsideMask |= 1 << 3 }
            if clip.z < 0 { outsideMask |= 1 << 4 }
            if -clip.z + clip.w < 0 { outsideMask |= 1 << 5 }
            combinedOutsideMask &= outsideMask
        }

        includeCorner(minB.x, minB.y, minB.z)
        includeCorner(maxB.x, minB.y, minB.z)
        includeCorner(minB.x, maxB.y, minB.z)
        includeCorner(maxB.x, maxB.y, minB.z)
        includeCorner(minB.x, minB.y, maxB.z)
        includeCorner(maxB.x, minB.y, maxB.z)
        includeCorner(minB.x, maxB.y, maxB.z)
        includeCorner(maxB.x, maxB.y, maxB.z)
        return combinedOutsideMask == 0
    }
}
