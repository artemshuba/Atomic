import Foundation

/// A view frustum derived from a view-projection matrix, used for culling axis-aligned bounds.
public struct Frustum: Sendable {
    public var viewProjectionMatrix: Matrix4x4

    public init(viewProjectionMatrix: Matrix4x4) {
        self.viewProjectionMatrix = viewProjectionMatrix
    }

    /// Whether `bounds` lies at least partially inside the frustum (conservative: may return `true`
    /// for some boxes just outside). Used by the render collector for per-mesh culling.
    public func intersects(_ bounds: AxisAlignedBoundingBox) -> Bool {
        // Index directly into the matrix; reading `.m` here would allocate a `[Float]` per call,
        // and this runs once per mesh per frame on the culling hot path.
        let matrix = viewProjectionMatrix
        let m0 = matrix[0]
        let m1 = matrix[1]
        let m2 = matrix[2]
        let m3 = matrix[3]
        let m4 = matrix[4]
        let m5 = matrix[5]
        let m6 = matrix[6]
        let m7 = matrix[7]
        let m8 = matrix[8]
        let m9 = matrix[9]
        let m10 = matrix[10]
        let m11 = matrix[11]
        let m12 = matrix[12]
        let m13 = matrix[13]
        let m14 = matrix[14]
        let m15 = matrix[15]
        let minX = bounds.min.x
        let minY = bounds.min.y
        let minZ = bounds.min.z
        let maxX = bounds.max.x
        let maxY = bounds.max.y
        let maxZ = bounds.max.z
        var combinedOutsideMask: UInt8 = 0b11_1111

        func includeCorner(_ x: Float, _ y: Float, _ z: Float) {
            let clipX = m0 * x + m1 * y + m2 * z + m3
            let clipY = m4 * x + m5 * y + m6 * z + m7
            let clipZ = m8 * x + m9 * y + m10 * z + m11
            let clipW = m12 * x + m13 * y + m14 * z + m15
            var outsideMask: UInt8 = 0
            if clipX + clipW < 0 { outsideMask |= 1 << 0 }
            if -clipX + clipW < 0 { outsideMask |= 1 << 1 }
            if clipY + clipW < 0 { outsideMask |= 1 << 2 }
            if -clipY + clipW < 0 { outsideMask |= 1 << 3 }
            if clipZ < 0 { outsideMask |= 1 << 4 }
            if -clipZ + clipW < 0 { outsideMask |= 1 << 5 }
            combinedOutsideMask &= outsideMask
        }

        includeCorner(minX, minY, minZ)
        includeCorner(maxX, minY, minZ)
        includeCorner(minX, maxY, minZ)
        includeCorner(maxX, maxY, minZ)
        includeCorner(minX, minY, maxZ)
        includeCorner(maxX, minY, maxZ)
        includeCorner(minX, maxY, maxZ)
        includeCorner(maxX, maxY, maxZ)
        return combinedOutsideMask == 0
    }
}
