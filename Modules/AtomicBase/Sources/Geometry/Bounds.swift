import Foundation

/// A ray with an origin and a normalized direction, used for picking and ray/bounds tests.
public struct Ray: Sendable {
    /// Ray origin in world space.
    public var origin: Vector3
    /// Normalized ray direction.
    public var direction: Vector3

    /// Creates a ray; `direction` is normalized on init.
    public init(origin: Vector3, direction: Vector3) {
        self.origin = origin
        self.direction = direction.normalized()
    }
}

/// An axis-aligned bounding box (AABB) defined by its `min` and `max` corners.
public struct AxisAlignedBoundingBox: Sendable, Equatable {
    /// Minimum corner.
    public var min: Vector3
    /// Maximum corner.
    public var max: Vector3

    /// Creates an axis-aligned bounding box from two corners.
    public init(min: Vector3, max: Vector3) {
        self.min = min
        self.max = max
    }

    /// The box center.
    public var center: Vector3 {
        (min + max) * 0.5
    }

    /// The eight corner points of the box.
    public var corners: [Vector3] {
        [
            Vector3(min.x, min.y, min.z),
            Vector3(max.x, min.y, min.z),
            Vector3(min.x, max.y, min.z),
            Vector3(max.x, max.y, min.z),
            Vector3(min.x, min.y, max.z),
            Vector3(max.x, min.y, max.z),
            Vector3(min.x, max.y, max.z),
            Vector3(max.x, max.y, max.z)
        ]
    }

    /// The smallest box enclosing the vertices' positions, or `nil` if empty.
    public static func enclosing(vertices: [Vertex]) -> AxisAlignedBoundingBox? {
        enclosing(points: vertices.map(\.position))
    }

    /// The smallest box enclosing the given points, or `nil` if empty.
    public static func enclosing(points: [Vector3]) -> AxisAlignedBoundingBox? {
        guard let first = points.first else { return nil }
        var minimum = first
        var maximum = first

        for point in points.dropFirst() {
            minimum = Vector3(
                Swift.min(minimum.x, point.x),
                Swift.min(minimum.y, point.y),
                Swift.min(minimum.z, point.z)
            )
            maximum = Vector3(
                Swift.max(maximum.x, point.x),
                Swift.max(maximum.y, point.y),
                Swift.max(maximum.z, point.z)
            )
        }

        return AxisAlignedBoundingBox(min: minimum, max: maximum)
    }

    /// The smallest box enclosing both this box and `other`.
    ///
    /// - Performance: A handful of scalar `min`/`max` operations, no allocation — safe on the
    ///   per-frame culling / BVH-refit path.
    public func union(_ other: AxisAlignedBoundingBox) -> AxisAlignedBoundingBox {
        AxisAlignedBoundingBox(
            min: Vector3(
                Swift.min(min.x, other.min.x),
                Swift.min(min.y, other.min.y),
                Swift.min(min.z, other.min.z)
            ),
            max: Vector3(
                Swift.max(max.x, other.max.x),
                Swift.max(max.y, other.max.y),
                Swift.max(max.z, other.max.z)
            )
        )
    }

    /// The box's surface area, used as the BVH-quality metric for the ``BoundingVolumeHierarchy`` refit
    /// vs. rebuild decision (surface-area heuristic): a node whose refitted bounds have grown far beyond
    /// their built area is a sign the tree's leaf partition no longer fits the geometry.
    ///
    /// - Performance: Three subtractions and a small polynomial; no allocation.
    public var surfaceArea: Float {
        let extent = max - min
        let dx = Swift.max(0, extent.x)
        let dy = Swift.max(0, extent.y)
        let dz = Swift.max(0, extent.z)
        return 2 * (dx * dy + dy * dz + dz * dx)
    }

    /// This box grown by `amount` on every axis in both directions.
    ///
    /// Used to cover geometry that reaches outside its authored bounds at draw time — vertex
    /// displacement in a host shader material (see ``MeshComponent/boundsPadding``). A non-positive
    /// `amount` returns the box unchanged.
    public func expanded(by amount: Float) -> AxisAlignedBoundingBox {
        guard amount > 0 else { return self }
        let delta = Vector3(amount, amount, amount)
        return AxisAlignedBoundingBox(min: min - delta, max: max + delta)
    }

    /// The AABB enclosing this box's corners after applying `matrix` (a re-fitted, still
    /// axis-aligned box, generally larger than a true oriented transform).
    public func transformed(by matrix: Matrix4x4) -> AxisAlignedBoundingBox {
        let transformedCorners = corners.map { corner -> Vector3 in
            let point = matrix * Vector4(corner.x, corner.y, corner.z, 1)
            return Vector3(point.x, point.y, point.z)
        }

        return AxisAlignedBoundingBox.enclosing(points: transformedCorners) ?? self
    }

    /// The distance along `ray` to its first intersection with the box, or `nil` if it misses.
    /// Returns `0` when the ray origin is inside.
    public func intersectionDistance(with ray: Ray) -> Float? {
        var tMin: Float = 0
        var tMax: Float = .greatestFiniteMagnitude

        if !intersectAxis(origin: ray.origin.x, direction: ray.direction.x, minimum: min.x, maximum: max.x, tMin: &tMin, tMax: &tMax) {
            return nil
        }
        if !intersectAxis(origin: ray.origin.y, direction: ray.direction.y, minimum: min.y, maximum: max.y, tMin: &tMin, tMax: &tMax) {
            return nil
        }
        if !intersectAxis(origin: ray.origin.z, direction: ray.direction.z, minimum: min.z, maximum: max.z, tMin: &tMin, tMax: &tMax) {
            return nil
        }

        return tMin >= 0 ? tMin : tMax
    }

    private func intersectAxis(
        origin: Float,
        direction: Float,
        minimum: Float,
        maximum: Float,
        tMin: inout Float,
        tMax: inout Float
    ) -> Bool {
        if abs(direction) < 0.000001 {
            return origin >= minimum && origin <= maximum
        }

        let inverseDirection = 1 / direction
        var near = (minimum - origin) * inverseDirection
        var far = (maximum - origin) * inverseDirection
        if near > far {
            swap(&near, &far)
        }

        tMin = Swift.max(tMin, near)
        tMax = Swift.min(tMax, far)
        return tMin <= tMax
    }
}
