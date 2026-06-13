import Foundation

public struct Frustum: Sendable {
    public var viewProjectionMatrix: Matrix4x4

    public init(viewProjectionMatrix: Matrix4x4) {
        self.viewProjectionMatrix = viewProjectionMatrix
    }

    public func intersects(_ bounds: AxisAlignedBoundingBox) -> Bool {
        let clipCorners = bounds.corners.map { corner in
            viewProjectionMatrix * Vector4(corner.x, corner.y, corner.z, 1)
        }

        return !allCornersAreOutside(clipCorners) { $0.x + $0.w }
            && !allCornersAreOutside(clipCorners) { -$0.x + $0.w }
            && !allCornersAreOutside(clipCorners) { $0.y + $0.w }
            && !allCornersAreOutside(clipCorners) { -$0.y + $0.w }
            && !allCornersAreOutside(clipCorners) { $0.z }
            && !allCornersAreOutside(clipCorners) { -$0.z + $0.w }
    }

    private func allCornersAreOutside(_ corners: [Vector4], distance: (Vector4) -> Float) -> Bool {
        corners.allSatisfy { distance($0) < 0 }
    }
}
