import Foundation

/// A world-space triangle prepared for ray tracing: positions, UVs, geometric normal, owning
/// geometry/material, and precomputed bounds + centroid (used by BVH construction).
public struct RenderTriangle: Sendable, Equatable {
    /// Index of the source geometry snapshot that produced this triangle.
    public let geometryIndex: Int
    /// Triangle index within the source geometry snapshot.
    public let triangleIndex: Int
    /// First world-space triangle vertex.
    public let v0: Vector3
    /// Second world-space triangle vertex.
    public let v1: Vector3
    /// Third world-space triangle vertex.
    public let v2: Vector3
    /// UV coordinate at ``v0`` after material UV transform.
    public let uv0: Vector2
    /// UV coordinate at ``v1`` after material UV transform.
    public let uv1: Vector2
    /// UV coordinate at ``v2`` after material UV transform.
    public let uv2: Vector2
    /// Geometric triangle normal in world space.
    public let normal: Vector3
    /// Material snapshot assigned to this triangle.
    public let material: RenderMaterialSnapshot
    /// World-space triangle bounds.
    public let bounds: AxisAlignedBoundingBox
    /// World-space triangle centroid.
    public let centroid: Vector3

    /// Creates a ray-traceable triangle.
    public init(
        geometryIndex: Int,
        triangleIndex: Int,
        v0: Vector3,
        v1: Vector3,
        v2: Vector3,
        uv0: Vector2 = .zero,
        uv1: Vector2 = .zero,
        uv2: Vector2 = .zero,
        normal: Vector3,
        material: RenderMaterialSnapshot
    ) {
        self.geometryIndex = geometryIndex
        self.triangleIndex = triangleIndex
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.uv0 = uv0
        self.uv1 = uv1
        self.uv2 = uv2
        self.normal = normal.normalized()
        self.material = material
        self.bounds = AxisAlignedBoundingBox.enclosing(points: [v0, v1, v2]) ?? AxisAlignedBoundingBox(min: v0, max: v0)
        self.centroid = (v0 + v1 + v2) / 3
    }
}

/// The result of a ray/scene intersection: distance, world-space hit position and shading basis
/// (normal/tangent/bitangent), interpolated UV, and the hit triangle's material and identity.
public struct RenderRayHit: Sendable, Equatable {
    /// Distance along the ray to the hit point.
    public let distance: Float
    /// World-space hit position.
    public let position: Vector3
    /// World-space shading normal.
    public let normal: Vector3
    /// World-space tangent aligned with increasing U at the hit point.
    public let tangent: Vector3
    /// World-space bitangent aligned with increasing V at the hit point.
    public let bitangent: Vector3
    /// Interpolated material UV at the hit point.
    public let uv: Vector2
    /// Material snapshot assigned to the hit triangle.
    public let material: RenderMaterialSnapshot
    /// Index of the source geometry snapshot that produced the hit triangle.
    public let geometryIndex: Int
    /// Triangle index within the source geometry snapshot.
    public let triangleIndex: Int

    /// Creates a ray hit result.
    public init(
        distance: Float,
        position: Vector3,
        normal: Vector3,
        tangent: Vector3 = .zero,
        bitangent: Vector3 = .zero,
        uv: Vector2 = .zero,
        material: RenderMaterialSnapshot,
        geometryIndex: Int,
        triangleIndex: Int
    ) {
        self.distance = distance
        self.position = position
        self.normal = normal
        self.tangent = tangent
        self.bitangent = bitangent
        self.uv = uv
        self.material = material
        self.geometryIndex = geometryIndex
        self.triangleIndex = triangleIndex
    }
}

/// A node in the flattened BVH: its bounds, child indices (interior) or a triangle range (leaf).
public struct RenderAccelerationNode: Sendable, Equatable {
    /// Bounds enclosing all triangles covered by this node.
    public let bounds: AxisAlignedBoundingBox
    /// Left child node index for interior nodes.
    public let leftChildIndex: Int?
    /// Right child node index for interior nodes.
    public let rightChildIndex: Int?
    /// First triangle index for a leaf (into the structure's reordered triangle array).
    public let triangleStart: Int
    /// Number of triangles in this leaf; `0` for interior nodes.
    public let triangleCount: Int

    /// Whether this is a leaf node (holds triangles rather than children).
    public var isLeaf: Bool {
        triangleCount > 0
    }

    /// Creates a BVH node.
    public init(
        bounds: AxisAlignedBoundingBox,
        leftChildIndex: Int? = nil,
        rightChildIndex: Int? = nil,
        triangleStart: Int = 0,
        triangleCount: Int = 0
    ) {
        self.bounds = bounds
        self.leftChildIndex = leftChildIndex
        self.rightChildIndex = rightChildIndex
        self.triangleStart = triangleStart
        self.triangleCount = triangleCount
    }
}

/// Reusable traversal storage for CPU BVH ray queries.
///
/// Create one scratch value per rendering worker/tile and pass it into repeated
/// ``RenderAccelerationStructure/intersect(_:tMin:tMax:scratch:)`` calls to avoid allocating
/// a traversal stack for every ray.
public struct RenderAccelerationTraversalScratch: Sendable {
    fileprivate var stack: [Int]

    /// Creates reusable traversal scratch with a reserved stack capacity.
    public init(reservedCapacity: Int = 64) {
        self.stack = []
        self.stack.reserveCapacity(max(1, reservedCapacity))
    }

    fileprivate mutating func reset(rootNodeIndex: Int) {
        stack.removeAll(keepingCapacity: true)
        stack.append(rootNodeIndex)
    }
}

/// CPU fallback acceleration structure for ray/progressive render paths.
/// It is intentionally backend-neutral; a future Metal RT backend can build GPU AS from the same snapshot.
public struct RenderAccelerationStructure: Sendable, Equatable {
    /// Triangles reordered for BVH leaf traversal.
    public let triangles: [RenderTriangle]
    /// Flattened BVH nodes.
    public let nodes: [RenderAccelerationNode]
    /// Root node index, or `nil` when the structure is empty.
    public let rootNodeIndex: Int?

    /// Builds the BVH from a scene snapshot.
    ///
    /// - Performance: This walks every triangle in the snapshot and builds the tree (roughly
    ///   O(n log n)). Build it once and reuse the structure across many rays/frames — pass it to
    ///   ``intersect(_:tMin:tMax:scratch:)`` and the `FirstHitPreviewRenderer` overloads that take a
    ///   prebuilt structure. Rebuild only when the geometry changes.
    public init(snapshot: SceneRenderSnapshot, leafTriangleLimit: Int = 4) {
        var builder = RenderAccelerationStructureBuilder(leafTriangleLimit: leafTriangleLimit)
        self = builder.build(snapshot: snapshot)
    }

    fileprivate init(triangles: [RenderTriangle], nodes: [RenderAccelerationNode], rootNodeIndex: Int?) {
        self.triangles = triangles
        self.nodes = nodes
        self.rootNodeIndex = rootNodeIndex
    }

    /// Returns the closest triangle hit along `ray` within `tMin...tMax`, or `nil` for a miss.
    /// Traverses the BVH front-to-back with early-out against the running closest distance.
    ///
    /// - Performance: This convenience allocates a fresh traversal stack on every call. In a
    ///   ray-tracing loop (many rays per frame) use ``intersect(_:tMin:tMax:scratch:)`` with a
    ///   reused ``RenderAccelerationTraversalScratch`` instead.
    public func intersect(_ ray: Ray, tMin: Float = 0.0001, tMax: Float = .greatestFiniteMagnitude) -> RenderRayHit? {
        guard let rootNodeIndex else { return nil }
        var scratch = RenderAccelerationTraversalScratch()
        return intersect(ray, tMin: tMin, tMax: tMax, rootNodeIndex: rootNodeIndex, scratch: &scratch)
    }

    /// Returns the closest triangle hit using caller-owned traversal storage.
    ///
    /// Use this overload in CPU ray-tracing loops to avoid a per-ray stack allocation.
    public func intersect(
        _ ray: Ray,
        tMin: Float = 0.0001,
        tMax: Float = .greatestFiniteMagnitude,
        scratch: inout RenderAccelerationTraversalScratch
    ) -> RenderRayHit? {
        guard let rootNodeIndex else { return nil }
        return intersect(ray, tMin: tMin, tMax: tMax, rootNodeIndex: rootNodeIndex, scratch: &scratch)
    }

    private func intersect(
        _ ray: Ray,
        tMin: Float,
        tMax: Float,
        rootNodeIndex: Int,
        scratch: inout RenderAccelerationTraversalScratch
    ) -> RenderRayHit? {
        var closestDistance = tMax
        var closestHit: RenderRayHit?
        scratch.reset(rootNodeIndex: rootNodeIndex)

        while let nodeIndex = scratch.stack.popLast() {
            let node = nodes[nodeIndex]
            guard let boundsDistance = node.bounds.intersectionDistance(with: ray),
                  boundsDistance <= closestDistance else {
                continue
            }

            if node.isLeaf {
                let end = node.triangleStart + node.triangleCount
                for triangleIndex in node.triangleStart..<end {
                    let triangle = triangles[triangleIndex]
                    guard let hit = triangle.intersection(with: ray, tMin: tMin, tMax: closestDistance) else {
                        continue
                    }
                    closestDistance = hit.distance
                    closestHit = hit
                }
            } else {
                if let right = node.rightChildIndex { scratch.stack.append(right) }
                if let left = node.leftChildIndex { scratch.stack.append(left) }
            }
        }

        return closestHit
    }
}

private struct RenderAccelerationStructureBuilder {
    private let leafTriangleLimit: Int
    private var orderedTriangles: [RenderTriangle] = []
    private var nodes: [RenderAccelerationNode] = []

    init(leafTriangleLimit: Int) {
        self.leafTriangleLimit = max(1, leafTriangleLimit)
    }

    mutating func build(snapshot: SceneRenderSnapshot) -> RenderAccelerationStructure {
        let sourceTriangles = makeTriangles(from: snapshot)
        guard !sourceTriangles.isEmpty else {
            return RenderAccelerationStructure(triangles: [], nodes: [], rootNodeIndex: nil)
        }

        let root = buildNode(triangles: sourceTriangles)
        return RenderAccelerationStructure(triangles: orderedTriangles, nodes: nodes, rootNodeIndex: root)
    }

    private func makeTriangles(from snapshot: SceneRenderSnapshot) -> [RenderTriangle] {
        var result: [RenderTriangle] = []
        for (geometryIndex, item) in snapshot.items.enumerated() {
            result.append(contentsOf: makeTriangles(from: item, geometryIndex: geometryIndex))
        }
        return result
    }

    private func makeTriangles(from item: RenderGeometrySnapshot, geometryIndex: Int) -> [RenderTriangle] {
        let vertices = item.vertices
        guard vertices.count >= 3 else { return [] }

        var triangles: [RenderTriangle] = []
        let appendTriangle: (Int, Int, Int, Int) -> RenderTriangle? = { triangleIndex, i0, i1, i2 in
            guard vertices.indices.contains(i0), vertices.indices.contains(i1), vertices.indices.contains(i2) else {
                return nil
            }
            let p0 = transform(vertices[i0].position, by: item.worldMatrix)
            let p1 = transform(vertices[i1].position, by: item.worldMatrix)
            let p2 = transform(vertices[i2].position, by: item.worldMatrix)
            let uv0 = transformedUV(vertices[i0].uv, material: item.material)
            let uv1 = transformedUV(vertices[i1].uv, material: item.material)
            let uv2 = transformedUV(vertices[i2].uv, material: item.material)
            let normal = Vector3.cross(p1 - p0, p2 - p0).normalized()
            guard normal.length() > 0 else { return nil }
            return RenderTriangle(
                geometryIndex: geometryIndex,
                triangleIndex: triangleIndex,
                v0: p0,
                v1: p1,
                v2: p2,
                uv0: uv0,
                uv1: uv1,
                uv2: uv2,
                normal: normal,
                material: item.material
            )
        }

        if item.indices.isEmpty {
            var triangleIndex = 0
            var vertexIndex = 0
            while vertexIndex + 2 < vertices.count {
                if let triangle = appendTriangle(triangleIndex, vertexIndex, vertexIndex + 1, vertexIndex + 2) {
                    triangles.append(triangle)
                }
                triangleIndex += 1
                vertexIndex += 3
            }
        } else {
            var triangleIndex = 0
            var index = 0
            while index + 2 < item.indices.count {
                if let triangle = appendTriangle(
                    triangleIndex,
                    Int(item.indices[index]),
                    Int(item.indices[index + 1]),
                    Int(item.indices[index + 2])
                ) {
                    triangles.append(triangle)
                }
                triangleIndex += 1
                index += 3
            }
        }

        return triangles
    }

    private mutating func buildNode(triangles: [RenderTriangle]) -> Int {
        let bounds = AxisAlignedBoundingBox.enclosing(boxes: triangles.map(\.bounds))
            ?? AxisAlignedBoundingBox(min: .zero, max: .zero)
        let nodeIndex = nodes.count
        nodes.append(RenderAccelerationNode(bounds: bounds))

        if triangles.count <= leafTriangleLimit {
            let start = orderedTriangles.count
            orderedTriangles.append(contentsOf: triangles)
            nodes[nodeIndex] = RenderAccelerationNode(bounds: bounds, triangleStart: start, triangleCount: triangles.count)
            return nodeIndex
        }

        let axis = splitAxis(for: triangles)
        let sorted = triangles.sorted { lhs, rhs in
            component(lhs.centroid, axis: axis) < component(rhs.centroid, axis: axis)
        }
        let midpoint = sorted.count / 2
        let left = Array(sorted[..<midpoint])
        let right = Array(sorted[midpoint...])

        let leftIndex = buildNode(triangles: left)
        let rightIndex = buildNode(triangles: right)
        nodes[nodeIndex] = RenderAccelerationNode(bounds: bounds, leftChildIndex: leftIndex, rightChildIndex: rightIndex)
        return nodeIndex
    }

    private func splitAxis(for triangles: [RenderTriangle]) -> Int {
        let bounds = AxisAlignedBoundingBox.enclosing(points: triangles.map(\.centroid))
            ?? AxisAlignedBoundingBox(min: .zero, max: .zero)
        let extent = bounds.max - bounds.min
        if extent.x >= extent.y && extent.x >= extent.z { return 0 }
        if extent.y >= extent.z { return 1 }
        return 2
    }
}

private extension RenderTriangle {
    func intersection(with ray: Ray, tMin: Float, tMax: Float) -> RenderRayHit? {
        let edge1 = v1 - v0
        let edge2 = v2 - v0
        let p = Vector3.cross(ray.direction, edge2)
        let determinant = Vector3.dot(edge1, p)
        guard abs(determinant) > 0.000001 else { return nil }

        let inverseDeterminant = 1 / determinant
        let t = ray.origin - v0
        let u = Vector3.dot(t, p) * inverseDeterminant
        guard u >= 0, u <= 1 else { return nil }

        let q = Vector3.cross(t, edge1)
        let v = Vector3.dot(ray.direction, q) * inverseDeterminant
        guard v >= 0, u + v <= 1 else { return nil }

        let distance = Vector3.dot(edge2, q) * inverseDeterminant
        guard distance >= tMin, distance <= tMax else { return nil }

        let position = ray.origin + ray.direction * distance
        let basis = tangentBasis(edge1: edge1, edge2: edge2, uv0: uv0, uv1: uv1, uv2: uv2, normal: normal)
        var shadingNormal = normal
        var shadingBitangent = basis.bitangent
        if Vector3.dot(normal, ray.direction) > 0 {
            shadingNormal = -normal
            shadingBitangent = -shadingBitangent
        }
        let w = 1 - u - v
        let uv = uv0 * w + uv1 * u + uv2 * v
        return RenderRayHit(
            distance: distance,
            position: position,
            normal: shadingNormal,
            tangent: basis.tangent,
            bitangent: shadingBitangent,
            uv: uv,
            material: material,
            geometryIndex: geometryIndex,
            triangleIndex: triangleIndex
        )
    }
}

private extension AxisAlignedBoundingBox {
    static func enclosing(boxes: [AxisAlignedBoundingBox]) -> AxisAlignedBoundingBox? {
        guard let first = boxes.first else { return nil }
        var minimum = first.min
        var maximum = first.max
        for box in boxes.dropFirst() {
            minimum = Vector3(
                Swift.min(minimum.x, box.min.x),
                Swift.min(minimum.y, box.min.y),
                Swift.min(minimum.z, box.min.z)
            )
            maximum = Vector3(
                Swift.max(maximum.x, box.max.x),
                Swift.max(maximum.y, box.max.y),
                Swift.max(maximum.z, box.max.z)
            )
        }
        return AxisAlignedBoundingBox(min: minimum, max: maximum)
    }
}

private func transform(_ point: Vector3, by matrix: Matrix4x4) -> Vector3 {
    let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
    return Vector3(transformed.x, transformed.y, transformed.z)
}

private func transformedUV(_ uv: Vector2, material: RenderMaterialSnapshot) -> Vector2 {
    guard case .texture(let material) = material else { return uv }
    return Vector2(
        uv.x * material.uvTransform.scale.x + material.uvTransform.offset.x,
        uv.y * material.uvTransform.scale.y + material.uvTransform.offset.y
    )
}

private func tangentBasis(
    edge1: Vector3,
    edge2: Vector3,
    uv0: Vector2,
    uv1: Vector2,
    uv2: Vector2,
    normal: Vector3
) -> (tangent: Vector3, bitangent: Vector3) {
    let deltaUV1 = uv1 - uv0
    let deltaUV2 = uv2 - uv0
    let determinant = deltaUV1.x * deltaUV2.y - deltaUV1.y * deltaUV2.x
    guard abs(determinant) > 0.000001 else {
        return fallbackTangentBasis(normal: normal)
    }

    let surfaceNormal = normal.normalized()
    let inverseDeterminant = 1 / determinant
    let tangentCandidate = (edge1 * deltaUV2.y - edge2 * deltaUV1.y) * inverseDeterminant
    let bitangentCandidate = (edge2 * deltaUV1.x - edge1 * deltaUV2.x) * inverseDeterminant
    let tangent = tangentCandidate - surfaceNormal * Vector3.dot(surfaceNormal, tangentCandidate)
    let handedness: Float = Vector3.dot(Vector3.cross(surfaceNormal, tangent), bitangentCandidate) < 0 ? -1 : 1
    guard tangent.length() > 0.000001, bitangentCandidate.length() > 0.000001 else {
        return fallbackTangentBasis(normal: surfaceNormal)
    }

    let normalizedTangent = tangent.normalized()
    let bitangent = Vector3.cross(surfaceNormal, normalizedTangent).normalized() * handedness
    return (normalizedTangent, bitangent)
}

private func fallbackTangentBasis(normal: Vector3) -> (tangent: Vector3, bitangent: Vector3) {
    let surfaceNormal = normal.normalized()
    let reference = abs(surfaceNormal.y) < 0.9 ? Vector3(0, 1, 0) : Vector3(1, 0, 0)
    let tangent = Vector3.cross(reference, surfaceNormal).normalized()
    let bitangent = Vector3.cross(surfaceNormal, tangent).normalized()
    return (tangent, bitangent)
}

private func component(_ vector: Vector3, axis: Int) -> Float {
    switch axis {
    case 0: return vector.x
    case 1: return vector.y
    default: return vector.z
    }
}
