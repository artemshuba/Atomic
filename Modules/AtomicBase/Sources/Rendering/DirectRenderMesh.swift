import Foundation

/// A mesh drawn by a ``DirectRenderFrame``, named by its GPU resource rather than carried: the frame
/// copies no vertices. The resource must be resident when the frame renders, prepared with
/// ``Renderer/prepareResources(for:priority:)`` and kept by its ticket.
public struct DirectRenderMesh: Sendable, Equatable {
    /// The GPU resource: the mesh's identity and content version.
    public let key: RenderMeshResourceKey
    /// Vertices in the mesh.
    public let vertexCount: Int
    /// Triangles in the mesh.
    public let triangleCount: Int
    /// Whether the mesh draws through an index buffer rather than sequential vertex triples.
    public let isIndexed: Bool
    /// Local-space bounds, when the mesh has vertices.
    public let bounds: AxisAlignedBoundingBox?

    /// Names `mesh` as it is now. A later edit of the mesh is a different resource.
    public init(_ mesh: Mesh) {
        let isIndexed = !mesh.indices.isEmpty
        self.key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        self.vertexCount = mesh.vertices.count
        self.triangleCount = isIndexed ? mesh.indices.count / 3 : mesh.vertices.count / 3
        self.isIndexed = isIndexed
        self.bounds = mesh.bounds
    }
}
