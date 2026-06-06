import Foundation

public struct Ray: Sendable {
    public var origin: Vector3
    public var direction: Vector3

    public init(origin: Vector3, direction: Vector3) {
        self.origin = origin
        self.direction = direction.normalized()
    }
}

public struct AxisAlignedBoundingBox: Sendable {
    public var min: Vector3
    public var max: Vector3

    public init(min: Vector3, max: Vector3) {
        self.min = min
        self.max = max
    }

    public var center: Vector3 {
        (min + max) * 0.5
    }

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

    public static func enclosing(vertices: [Vertex]) -> AxisAlignedBoundingBox? {
        guard let first = vertices.first else { return nil }
        var minimum = first.position
        var maximum = first.position

        for vertex in vertices.dropFirst() {
            minimum = Vector3(
                Swift.min(minimum.x, vertex.position.x),
                Swift.min(minimum.y, vertex.position.y),
                Swift.min(minimum.z, vertex.position.z)
            )
            maximum = Vector3(
                Swift.max(maximum.x, vertex.position.x),
                Swift.max(maximum.y, vertex.position.y),
                Swift.max(maximum.z, vertex.position.z)
            )
        }

        return AxisAlignedBoundingBox(min: minimum, max: maximum)
    }

    public func transformed(by matrix: Matrix4x4) -> AxisAlignedBoundingBox {
        let transformedCorners = corners.map { corner -> Vector3 in
            let point = matrix * Vector4(corner.x, corner.y, corner.z, 1)
            return Vector3(point.x, point.y, point.z)
        }

        return AxisAlignedBoundingBox.enclosing(
            vertices: transformedCorners.map {
                Vertex(position: $0, color: .zero, normal: .zero, uv: .zero)
            }
        ) ?? self
    }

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

public extension Mesh {
    var bounds: AxisAlignedBoundingBox? {
        AxisAlignedBoundingBox.enclosing(vertices: vertices)
    }
}
