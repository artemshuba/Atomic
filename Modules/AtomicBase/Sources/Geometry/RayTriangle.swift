import Foundation

/// A ray/triangle intersection result: the ray distance `t` and the barycentric coordinates
/// `(u, v)` of the hit within the triangle.
///
/// Barycentrics follow the Möller–Trumbore convention: for a triangle `(v0, v1, v2)` the hit point
/// is `v0 * (1 - u - v) + v1 * u + v2 * v`. `u` weights the `v1` edge and `v2` weights `v` from
/// `v0`; both are in `0...1` with `u + v <= 1` for a point inside the triangle.
public struct RayTriangleHit: Sendable, Equatable {
    /// Distance along the ray (in the ray's own units) to the hit.
    public var distance: Float
    /// Barycentric coordinate weighting vertex `v1` (edge `v0 -> v1`).
    public var u: Float
    /// Barycentric coordinate weighting vertex `v2` (edge `v0 -> v2`).
    public var v: Float

    /// Creates a ray/triangle hit.
    public init(distance: Float, u: Float, v: Float) {
        self.distance = distance
        self.u = u
        self.v = v
    }

    /// The remaining barycentric weight on vertex `v0` (`1 - u - v`).
    public var w: Float { 1 - u - v }
}

/// CPU ray/triangle intersection primitives (Möller–Trumbore). Pure math, device-free — used by
/// ``ScenePicker`` for triangle-accurate picking and available to hosts for custom CPU ray queries.
public enum RayTriangle {
    /// The smallest denominator treated as a ray parallel to the triangle plane.
    private static let epsilon: Float = 1e-8

    /// Intersects `ray` with the triangle `(v0, v1, v2)` using the Möller–Trumbore algorithm.
    ///
    /// Returns the nearest forward hit (`distance >= 0`) with its barycentric coordinates, or `nil`
    /// when the ray is parallel to the triangle, misses it, or hits it behind the origin. The test is
    /// double-sided: front- and back-facing triangles both intersect.
    ///
    /// - Parameters:
    ///   - ray: The ray to test. `ray.direction` is assumed normalized (as ``Ray`` guarantees), so the
    ///     returned `distance` is in world/ray units.
    ///   - v0: First triangle vertex.
    ///   - v1: Second triangle vertex.
    ///   - v2: Third triangle vertex.
    /// - Returns: The hit, or `nil` on a miss.
    public static func intersect(
        ray: Ray,
        v0: Vector3,
        v1: Vector3,
        v2: Vector3
    ) -> RayTriangleHit? {
        let edge1 = v1 - v0
        let edge2 = v2 - v0
        let pVector = Vector3.cross(ray.direction, edge2)
        let determinant = Vector3.dot(edge1, pVector)

        // Ray is parallel to the triangle plane (or the triangle is degenerate).
        if abs(determinant) < epsilon {
            return nil
        }

        let inverseDeterminant = 1 / determinant
        let tVector = ray.origin - v0
        let u = Vector3.dot(tVector, pVector) * inverseDeterminant
        if u < 0 || u > 1 {
            return nil
        }

        let qVector = Vector3.cross(tVector, edge1)
        let v = Vector3.dot(ray.direction, qVector) * inverseDeterminant
        if v < 0 || u + v > 1 {
            return nil
        }

        let distance = Vector3.dot(edge2, qVector) * inverseDeterminant
        if distance < 0 {
            return nil
        }

        return RayTriangleHit(distance: distance, u: u, v: v)
    }
}
