import simd

/// An occluder's triangles in world space.
struct SoundObstacle {
    typealias Triangle = (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)

    /// Lets a line through the common edge of two triangles hit at least one of them.
    private static let edgeTolerance: Float = 1e-5

    let triangles: [Triangle]
    /// What passes through it.
    let transmission: SoundLoss
    private let center: SIMD3<Float>
    private let radius: Float

    init(_ mesh: SoundMesh, material: SoundMaterial, pose: SoundPose) {
        transmission = material.transmission
        let matrix = pose.matrix
        let corners = mesh.positions.map { position in
            let corner = matrix * SIMD4(position.x, position.y, position.z, 1)
            return SIMD3(corner.x, corner.y, corner.z)
        }
        triangles = stride(from: 0, to: mesh.indices.count, by: 3).map { first in
            (corners[Int(mesh.indices[first])], corners[Int(mesh.indices[first + 1])],
             corners[Int(mesh.indices[first + 2])])
        }

        let low = corners.reduce(corners[0]) { simd_min($0, $1) }
        let high = corners.reduce(corners[0]) { simd_max($0, $1) }
        center = (low + high) / 2
        radius = simd_distance(low, high) / 2
    }

    /// Where a line first enters the obstacle, from 0 at `start` to 1 at `end`. Nil if it does not.
    func hit(from start: SIMD3<Float>, to end: SIMD3<Float>) -> Float? {
        let way = end - start, squaredLength = simd_length_squared(way)
        guard squaredLength > 0 else { return nil }

        let nearest = start + way * min(1, max(0, simd_dot(center - start, way) / squaredLength))
        guard simd_distance_squared(nearest, center) <= radius * radius else { return nil }

        var first: Float?
        for triangle in triangles {
            guard let share = Self.hit(triangle, start, way), share < first ?? .infinity else { continue }

            first = share
        }
        return first
    }

    private static func hit(_ triangle: Triangle, _ start: SIMD3<Float>, _ way: SIMD3<Float>) -> Float? {
        let side = triangle.1 - triangle.0, otherSide = triangle.2 - triangle.0
        let across = simd_cross(way, otherSide), determinant = simd_dot(side, across)
        guard determinant != 0 else { return nil }

        let offset = start - triangle.0
        let u = simd_dot(offset, across) / determinant
        let turned = simd_cross(offset, side)
        let v = simd_dot(way, turned) / determinant
        guard u >= -edgeTolerance, v >= -edgeTolerance, u + v <= 1 + edgeTolerance else { return nil }

        let share = simd_dot(otherSide, turned) / determinant
        return share > 0 && share < 1 ? share : nil
    }
}
