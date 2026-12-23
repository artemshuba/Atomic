import simd
import AtomicBase
import AtomicCollision

/// Immutable triangle soup for a static ``CollisionShape/triangleMesh(_:)`` collider.
///
/// Positions are in collider-local space (relative to ``ColliderComponent/center``); triangles keep
/// the caller's index-buffer order, so a hit's `triangleIndex` is the triangle's ordinal in that
/// buffer. Construction validates the input and builds a bounding-volume hierarchy once
/// (`AtomicCollision`'s deterministic ``TriangleSpatialIndex``); copies share it, so assigning the
/// shape to colliders, scene queries, and solver steps never rebuilds it.
///
/// Triangles are two-sided, flat surfaces: rays, casts, and overlaps meet them from either side and
/// report the face normal turned toward the query, and a mesh has no inside even when it is closed.
/// Zero-area triangles are kept for index stability but never produce contact.
///
/// - Important: Static only. A mesh on a dynamic or kinematic rigid body is treated as immovable by
///   the reference solver; it still reports its body type to scene queries. Node scale is ignored, as
///   for every collider: bake scale into the positions.
/// - Performance: Construction is `O(n log² n)` in the triangle count; equality compares the shared
///   storage by identity first and falls back to comparing the geometry.
public struct TriangleMeshShape: Sendable, Equatable {
    private final class Storage: Sendable {
        let index: TriangleSpatialIndex
        let indices: [Int]
        let boundsMinimum: SIMD3<Float>
        let boundsMaximum: SIMD3<Float>

        init(index: TriangleSpatialIndex, indices: [Int]) {
            self.index = index
            self.indices = indices
            var lower = index.surface.positions.first ?? .zero
            var upper = lower
            for position in index.surface.positions {
                lower = simd_min(lower, position)
                upper = simd_max(upper, position)
            }
            boundsMinimum = lower
            boundsMaximum = upper
        }
    }

    private let storage: Storage

    /// Creates a mesh from local positions and triangle indices (three per triangle).
    ///
    /// - Throws: `AtomicCollision.IndexedTriangleSurfaceError` when a position is not finite, the
    ///   index count is not a multiple of three, an index is out of range, or a triangle repeats a
    ///   vertex index.
    public init(positions: [Vector3], indices: [Int]) throws {
        let surface = try IndexedTriangleSurface(
            positions: positions.map(\.simdVector),
            triangleVertexIndices: indices,
            renderVertexSourceIDs: Array(positions.indices),
            sourceVertexCount: positions.count
        )
        storage = Storage(index: TriangleSpatialIndex(surface: surface), indices: indices)
    }

    /// Creates a mesh from a render mesh's vertex positions and triangles. A non-indexed mesh reads
    /// its vertices as sequential triples. Collision geometry stays explicit: nothing builds this
    /// from a ``MeshComponent`` automatically.
    ///
    /// - Throws: The same validation errors as ``init(positions:indices:)``.
    public init(mesh: Mesh) throws {
        let positions = mesh.deformedVertices.map(\.position)
        let indices = mesh.indices.isEmpty
            ? Array(0..<(positions.count - positions.count % 3))
            : mesh.indices.map { Int($0) }
        try self.init(positions: positions, indices: indices)
    }

    /// Vertex positions in collider-local space, as given.
    public var positions: [Vector3] { storage.index.surface.positions.map(\.vector3) }

    /// Triangle vertex indices, three per triangle, as given.
    public var indices: [Int] { storage.indices }

    /// Number of triangles.
    public var triangleCount: Int { storage.index.surface.triangleCount }

    /// Local-space bounds of the vertices, or `nil` for a mesh without triangles.
    public var bounds: AxisAlignedBoundingBox? {
        guard triangleCount > 0 else { return nil }
        return AxisAlignedBoundingBox(min: storage.boundsMinimum.vector3, max: storage.boundsMaximum.vector3)
    }

    public static func == (lhs: TriangleMeshShape, rhs: TriangleMeshShape) -> Bool {
        lhs.storage === rhs.storage || lhs.storage.index.surface == rhs.storage.index.surface
    }

    // MARK: - Internal access for queries and the solver

    var spatialIndex: TriangleSpatialIndex { storage.index }

    var localBounds: (minimum: SIMD3<Float>, maximum: SIMD3<Float>) {
        (storage.boundsMinimum, storage.boundsMaximum)
    }

    /// The three local-space corners of triangle `ordinal`.
    func triangle(_ ordinal: Int) -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let surface = storage.index.surface
        let corners = surface.triangles[ordinal].renderVertexIndices
        return (surface.positions[corners.x], surface.positions[corners.y], surface.positions[corners.z])
    }
}
