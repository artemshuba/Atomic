import Foundation
import simd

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
    /// Secondary (baked-lighting) UV at ``v0``. `Vertex.uv1` verbatim — the material UV transform is not
    /// applied, matching the raster lightmap path. `.zero` for meshes with no second UV set.
    public let lightmapUV0: Vector2
    /// Secondary (baked-lighting) UV at ``v1``. See ``lightmapUV0``.
    public let lightmapUV1: Vector2
    /// Secondary (baked-lighting) UV at ``v2``. See ``lightmapUV0``.
    public let lightmapUV2: Vector2
    /// Geometric triangle normal in world space.
    public let normal: Vector3
    /// World-space vertex normal at ``v0`` (the mesh's authored normal through the item's normal matrix),
    /// interpolated into the shading normal at a hit. Defaults to ``normal`` (flat shading) when the
    /// caller has no vertex normals.
    public let vertexNormal0: Vector3
    /// World-space vertex normal at ``v1``. See ``vertexNormal0``.
    public let vertexNormal1: Vector3
    /// World-space vertex normal at ``v2``. See ``vertexNormal0``.
    public let vertexNormal2: Vector3
    /// World-space authored tangent at ``v0``, in the material's UV space, or ``VertexTangent/none``:
    /// the path tracer then derives the normal-map frame from the triangle's UVs.
    public let vertexTangent0: VertexTangent
    /// World-space authored tangent at ``v1``. See ``vertexTangent0``.
    public let vertexTangent1: VertexTangent
    /// World-space authored tangent at ``v2``. See ``vertexTangent0``.
    public let vertexTangent2: VertexTangent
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
        lightmapUV0: Vector2 = .zero,
        lightmapUV1: Vector2 = .zero,
        lightmapUV2: Vector2 = .zero,
        normal: Vector3,
        vertexNormal0: Vector3? = nil,
        vertexNormal1: Vector3? = nil,
        vertexNormal2: Vector3? = nil,
        vertexTangent0: VertexTangent = .none,
        vertexTangent1: VertexTangent = .none,
        vertexTangent2: VertexTangent = .none,
        material: RenderMaterialSnapshot
    ) {
        self.geometryIndex = geometryIndex
        self.triangleIndex = triangleIndex
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.vertexNormal0 = vertexNormal0 ?? normal
        self.vertexNormal1 = vertexNormal1 ?? normal
        self.vertexNormal2 = vertexNormal2 ?? normal
        self.vertexTangent0 = vertexTangent0
        self.vertexTangent1 = vertexTangent1
        self.vertexTangent2 = vertexTangent2
        self.uv0 = uv0
        self.uv1 = uv1
        self.uv2 = uv2
        self.lightmapUV0 = lightmapUV0
        self.lightmapUV1 = lightmapUV1
        self.lightmapUV2 = lightmapUV2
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
    /// - Performance: Balanced median splits use stable sorting at each level: O(n log² n) time
    ///   and O(n) scratch/output storage. Full triangle payloads are not copied at each split.
    ///   Build once and reuse across many rays/frames — pass caller-owned
    ///   scratch storage to ``intersect(_:tMin:tMax:scratch:)`` and rebuild only when the geometry changes.
    public init(snapshot: SceneRenderSnapshot, leafTriangleLimit: Int = 4) {
        var builder = RenderAccelerationStructureBuilder(leafTriangleLimit: leafTriangleLimit)
        self = builder.build(snapshot: snapshot)
    }

    fileprivate init(triangles: [RenderTriangle], nodes: [RenderAccelerationNode], rootNodeIndex: Int?) {
        self.triangles = triangles
        self.nodes = nodes
        self.rootNodeIndex = rootNodeIndex
    }

    /// Bounds of the root node, or `nil` for an empty structure. Its surface area is the cheap quality
    /// proxy a caller compares before and after ``refit(snapshot:)`` to decide when a refitted tree has
    /// degraded far enough to be worth rebuilding.
    public var rootBounds: AxisAlignedBoundingBox? {
        guard let rootNodeIndex, nodes.indices.contains(rootNodeIndex) else { return nil }
        return nodes[rootNodeIndex].bounds
    }

    /// Rebakes this structure's world-space triangles from `snapshot` and refits the node bounds, keeping
    /// the tree topology built earlier.
    ///
    /// This is the *instances moved* half of the acceleration lifecycle: a frame in which object
    /// transforms (or material UV transforms) changed but no mesh was added, removed, or edited recomputes
    /// the baked triangle attributes and the bounds bottom-up instead of re-splitting the tree. Cost is
    /// linear in triangles + nodes with no sorting or recursion. It allocates a new triangle array
    /// and copies the node array on mutation; a balanced rebuild uses O(n log² n) stable sorting.
    ///
    /// The refitted tree stays **correct** — every node still encloses its subtree, so traversal returns
    /// the same closest hit — but its split planes were chosen for the old placement, so traversal quality
    /// decays as objects drift away from their build-time clusters. Callers should compare
    /// ``rootBounds`` surface area against the built structure's and rebuild past a threshold, as the
    /// compute path-tracer pass does. Root area is only a heuristic: internal overlap can worsen without
    /// changing the root, so it does not establish a bound on traversal quality.
    ///
    /// - Parameter snapshot: The current frame's snapshot. It must have the same topology the structure
    ///   was built from — same item order, same mesh content — which the caller establishes by comparing
    ///   a geometry-content key. Any mismatch found while walking returns `nil`.
    /// - Returns: The refitted structure, or `nil` when the snapshot no longer matches this structure's
    ///   topology (the caller must then rebuild).
    /// - Performance: Allocates one triangle array and one node array; call it at most once per frame and
    ///   keep the result as the new cached structure.
    public func refit(snapshot: SceneRenderSnapshot) -> RenderAccelerationStructure? {
        guard let rootNodeIndex, nodes.indices.contains(rootNodeIndex) else { return nil }

        var refittedTriangles: [RenderTriangle] = []
        refittedTriangles.reserveCapacity(triangles.count)
        for triangle in triangles {
            guard snapshot.items.indices.contains(triangle.geometryIndex),
                  let refitted = triangle.refitted(in: snapshot.items[triangle.geometryIndex]) else {
                return nil
            }
            refittedTriangles.append(refitted)
        }

        // Children are always appended after their parent by `buildNode`, so walking the flat node array
        // in reverse visits every child before its parent — a bottom-up refit without a work stack.
        var refittedNodes = nodes
        for index in stride(from: refittedNodes.count - 1, through: 0, by: -1) {
            let node = refittedNodes[index]
            let bounds: AxisAlignedBoundingBox?
            if node.isLeaf {
                let end = node.triangleStart + node.triangleCount
                guard node.triangleStart >= 0, end <= refittedTriangles.count else { return nil }
                bounds = AxisAlignedBoundingBox.enclosing(
                    triangleBoundsIn: refittedTriangles,
                    range: node.triangleStart..<end
                )
            } else {
                guard Self.childIndexIsBelow(node.leftChildIndex, parent: index, count: refittedNodes.count),
                      Self.childIndexIsBelow(node.rightChildIndex, parent: index, count: refittedNodes.count) else {
                    return nil
                }
                bounds = AxisAlignedBoundingBox.enclosing(
                    node.leftChildIndex.map { refittedNodes[$0].bounds },
                    node.rightChildIndex.map { refittedNodes[$0].bounds }
                )
            }
            guard let bounds else { return nil }
            refittedNodes[index] = RenderAccelerationNode(
                bounds: bounds,
                leftChildIndex: node.leftChildIndex,
                rightChildIndex: node.rightChildIndex,
                triangleStart: node.triangleStart,
                triangleCount: node.triangleCount
            )
        }

        return RenderAccelerationStructure(
            triangles: refittedTriangles,
            nodes: refittedNodes,
            rootNodeIndex: rootNodeIndex
        )
    }

    /// A child index is usable for the reverse bottom-up walk only when it exists and sits *after* its
    /// parent, which every tree this type builds satisfies. A structure that violates it (hand-built in a
    /// test, or a future builder change) fails the refit and falls back to a rebuild rather than reading
    /// bounds that have not been refitted yet.
    private static func childIndexIsBelow(_ index: Int?, parent: Int, count: Int) -> Bool {
        guard let index else { return true }
        return index > parent && index < count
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
    private var nodes: [RenderAccelerationNode] = []
    // Heavy payloads stay in source order until final in-place permutation. Every recursive split uses
    // same lightweight index storage; bounds/centroids are derived once, not inside comparisons.
    private var sourceTriangles: [RenderTriangle] = []
    private var triangleBounds: [AxisAlignedBoundingBox] = []
    private var centroids: [Vector3] = []
    private var order: [Int] = []
    private var sortScratch: [Int] = []

    init(leafTriangleLimit: Int) {
        self.leafTriangleLimit = max(1, leafTriangleLimit)
    }

    mutating func build(snapshot: SceneRenderSnapshot) -> RenderAccelerationStructure {
        sourceTriangles = makeTriangles(from: snapshot)
        guard !sourceTriangles.isEmpty else {
            return RenderAccelerationStructure(triangles: [], nodes: [], rootNodeIndex: nil)
        }

        triangleBounds = sourceTriangles.map(\.bounds)
        centroids = sourceTriangles.map(\.centroid)
        order = Array(sourceTriangles.indices)
        sortScratch = Array(repeating: 0, count: sourceTriangles.count)
        nodes.reserveCapacity(sourceTriangles.count / leafTriangleLimit * 2 + 1)
        let root = buildNode(range: sourceTriangles.indices)
        permuteTrianglesIntoLeafOrder()
        return RenderAccelerationStructure(triangles: sourceTriangles, nodes: nodes, rootNodeIndex: root)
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
        let worldTangent = WorldTangentTransform(worldMatrix: item.worldMatrix, material: item.material)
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
                lightmapUV0: vertices[i0].uv1,
                lightmapUV1: vertices[i1].uv1,
                lightmapUV2: vertices[i2].uv1,
                normal: normal,
                vertexNormal0: worldVertexNormal(vertices[i0].normal, by: item.normalMatrix, fallback: normal),
                vertexNormal1: worldVertexNormal(vertices[i1].normal, by: item.normalMatrix, fallback: normal),
                vertexNormal2: worldVertexNormal(vertices[i2].normal, by: item.normalMatrix, fallback: normal),
                vertexTangent0: worldTangent(vertices[i0].tangent),
                vertexTangent1: worldTangent(vertices[i1].tangent),
                vertexTangent2: worldTangent(vertices[i2].tangent),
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

    private mutating func buildNode(range: Range<Int>) -> Int {
        let first = order[range.lowerBound]
        var bounds = triangleBounds[first]
        var centroidBounds = AxisAlignedBoundingBox(min: centroids[first], max: centroids[first])
        for position in range.dropFirst() {
            let index = order[position]
            bounds = bounds.union(triangleBounds[index])
            let center = centroids[index]
            centroidBounds = centroidBounds.union(AxisAlignedBoundingBox(min: center, max: center))
        }
        let nodeIndex = nodes.count
        nodes.append(RenderAccelerationNode(bounds: bounds))
        if range.count <= leafTriangleLimit {
            nodes[nodeIndex] = RenderAccelerationNode(
                bounds: bounds, triangleStart: range.lowerBound, triangleCount: range.count)
            return nodeIndex
        }
        let extent = centroidBounds.max - centroidBounds.min
        let axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2
        stableSort(range: range, axis: axis)
        let midpoint = range.lowerBound + range.count / 2
        let left = buildNode(range: range.lowerBound..<midpoint)
        let right = buildNode(range: midpoint..<range.upperBound)
        nodes[nodeIndex] = RenderAccelerationNode(bounds: bounds, leftChildIndex: left, rightChildIndex: right)
        return nodeIndex
    }

    /// `order[destination]` names the original source slot. Follow each permutation cycle while
    /// keeping one displaced payload alive, then mark its destinations as visited with identity
    /// indices. The source array is build-owned, so publication needs no second full payload array.
    private mutating func permuteTrianglesIntoLeafOrder() {
        for start in order.indices where order[start] != start {
            let displaced = sourceTriangles[start]
            var destination = start
            while order[destination] != start {
                let source = order[destination]
                sourceTriangles[destination] = sourceTriangles[source]
                order[destination] = destination
                destination = source
            }
            sourceTriangles[destination] = displaced
            order[destination] = destination
        }
    }

    /// Bottom-up stable merge sorting over a slice of the shared index array. Equal-centroid values
    /// take the left run first, preserving the old recursive stable-sort topology and hit tie order.
    /// Scratch is allocated once for the entire build; no recursive slice owns a copied payload array.
    private mutating func stableSort(range: Range<Int>, axis: Int) {
        var width = 1
        while width < range.count {
            var lower = range.lowerBound
            while lower < range.upperBound {
                let middle = min(lower + width, range.upperBound)
                let upper = min(middle + width, range.upperBound)
                if middle < upper && component(centroids[order[middle]], axis: axis)
                    < component(centroids[order[middle - 1]], axis: axis) {
                    var left = lower
                    var right = middle
                    for destination in lower..<upper {
                        if right < upper && (left == middle || component(centroids[order[right]], axis: axis)
                            < component(centroids[order[left]], axis: axis)) {
                            sortScratch[destination] = order[right]
                            right += 1
                        } else {
                            sortScratch[destination] = order[left]
                            left += 1
                        }
                    }
                    for position in lower..<upper { order[position] = sortScratch[position] }
                }
                lower = upper
            }
            width *= 2
        }
    }

}

private extension RenderTriangle {
    /// Rebakes this triangle's world-space attributes from `item`, keeping its identity
    /// (`geometryIndex`/`triangleIndex`) and therefore its slot in the structure's ordered triangle array.
    ///
    /// The vertex indices are re-derived from ``triangleIndex`` exactly the way the builder assigned it —
    /// `3t…3t+2` into the index buffer, or into the vertex buffer for a non-indexed mesh — so no
    /// per-triangle back-reference has to be stored. Returns `nil` when the item can no longer supply that
    /// triangle, which means the topology changed and the caller must rebuild.
    func refitted(in item: RenderGeometrySnapshot) -> RenderTriangle? {
        let vertices = item.vertices
        let worldTangent = WorldTangentTransform(worldMatrix: item.worldMatrix, material: item.material)
        let base = triangleIndex * 3
        let i0: Int
        let i1: Int
        let i2: Int
        if item.indices.isEmpty {
            (i0, i1, i2) = (base, base + 1, base + 2)
        } else {
            guard base + 2 < item.indices.count else { return nil }
            i0 = Int(item.indices[base])
            i1 = Int(item.indices[base + 1])
            i2 = Int(item.indices[base + 2])
        }
        guard vertices.indices.contains(i0), vertices.indices.contains(i1), vertices.indices.contains(i2) else {
            return nil
        }

        let p0 = transform(vertices[i0].position, by: item.worldMatrix)
        let p1 = transform(vertices[i1].position, by: item.worldMatrix)
        let p2 = transform(vertices[i2].position, by: item.worldMatrix)
        // A placement can flatten a triangle that was non-degenerate at build time (a zero-scaled
        // transform). Its slot must survive — the tree topology is fixed — so keep the built normal; the
        // Möller–Trumbore determinant guard makes such a triangle unhittable anyway.
        let crossProduct = Vector3.cross(p1 - p0, p2 - p0)
        let refittedNormal = crossProduct.length() > 0 ? crossProduct : normal
        return RenderTriangle(
            geometryIndex: geometryIndex,
            triangleIndex: triangleIndex,
            v0: p0,
            v1: p1,
            v2: p2,
            uv0: transformedUV(vertices[i0].uv, material: item.material),
            uv1: transformedUV(vertices[i1].uv, material: item.material),
            uv2: transformedUV(vertices[i2].uv, material: item.material),
            lightmapUV0: vertices[i0].uv1,
            lightmapUV1: vertices[i1].uv1,
            lightmapUV2: vertices[i2].uv1,
            normal: refittedNormal,
            vertexNormal0: worldVertexNormal(vertices[i0].normal, by: item.normalMatrix, fallback: refittedNormal),
            vertexNormal1: worldVertexNormal(vertices[i1].normal, by: item.normalMatrix, fallback: refittedNormal),
            vertexNormal2: worldVertexNormal(vertices[i2].normal, by: item.normalMatrix, fallback: refittedNormal),
            vertexTangent0: worldTangent(vertices[i0].tangent),
            vertexTangent1: worldTangent(vertices[i1].tangent),
            vertexTangent2: worldTangent(vertices[i2].tangent),
            material: item.material
        )
    }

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
    /// Encloses a contiguous slice of triangle bounds without materializing an intermediate array —
    /// the refit walks every leaf every frame, so the allocation would dominate it.
    static func enclosing(
        triangleBoundsIn triangles: [RenderTriangle],
        range: Range<Int>
    ) -> AxisAlignedBoundingBox? {
        guard let first = range.first else { return nil }
        var minimum = triangles[first].bounds.min
        var maximum = triangles[first].bounds.max
        for index in range.dropFirst() {
            let bounds = triangles[index].bounds
            minimum = Vector3(
                Swift.min(minimum.x, bounds.min.x),
                Swift.min(minimum.y, bounds.min.y),
                Swift.min(minimum.z, bounds.min.z)
            )
            maximum = Vector3(
                Swift.max(maximum.x, bounds.max.x),
                Swift.max(maximum.y, bounds.max.y),
                Swift.max(maximum.z, bounds.max.z)
            )
        }
        return AxisAlignedBoundingBox(min: minimum, max: maximum)
    }

    /// Union of up to two optional child bounds; `nil` only when both are absent.
    static func enclosing(
        _ lhs: AxisAlignedBoundingBox?,
        _ rhs: AxisAlignedBoundingBox?
    ) -> AxisAlignedBoundingBox? {
        switch (lhs, rhs) {
        case (nil, nil):
            return nil
        case (let box?, nil), (nil, let box?):
            return box
        case (let left?, let right?):
            return AxisAlignedBoundingBox(
                min: Vector3(
                    Swift.min(left.min.x, right.min.x),
                    Swift.min(left.min.y, right.min.y),
                    Swift.min(left.min.z, right.min.z)
                ),
                max: Vector3(
                    Swift.max(left.max.x, right.max.x),
                    Swift.max(left.max.y, right.max.y),
                    Swift.max(left.max.z, right.max.z)
                )
            )
        }
    }


}

private func transform(_ point: Vector3, by matrix: Matrix4x4) -> Vector3 {
    let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
    return Vector3(transformed.x, transformed.y, transformed.z)
}

/// An authored vertex normal in world space (through the item's normal matrix, the inverse transpose
/// of its world rotation/scale), or `fallback` — the face normal — when the mesh carries no usable
/// normal at that vertex, so such a triangle shades flat rather than black.
func worldVertexNormal(_ normal: Vector3, by normalMatrix: simd_float3x3, fallback: Vector3) -> Vector3 {
    let transformed = normalMatrix * normal.simd
    let length = simd_length(transformed)
    guard length > 1e-6, length.isFinite else { return fallback }
    return Vector3(transformed / length)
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
