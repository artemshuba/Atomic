import Metal

/// The compute function that deforms a mesh's vertices, one thread per vertex (``MeshDeformer``).
///
/// The function reads the rest vertices at ``restVertexBufferIndex``, writes the same number of deformed ones
/// at ``deformedVertexBufferIndex``, and reads the mesh's `float4` parameters at ``parameterBufferIndex`` and
/// the deformer's constant buffers from ``firstConstantBufferIndex`` on. Its thread position in the grid is
/// the vertex index. It must write every member of every vertex.
///
/// As for shader materials, the engine compiles no source: the owner of the kernel supplies the library.
public struct MeshDeformationKernel: Sendable {
    /// Buffer index of the rest vertices (`const device AtomicMeshVertex*`).
    public static let restVertexBufferIndex = 0
    /// Buffer index of the vertices to write (`device AtomicMeshVertex*`).
    public static let deformedVertexBufferIndex = 1
    /// Buffer index of the mesh's parameters (`constant float4*`, or any type made of them).
    public static let parameterBufferIndex = 2
    /// Buffer index of the first of ``MeshDeformer/constants``.
    public static let firstConstantBufferIndex = 3

    /// The Metal declaration of ``Vertex`` as the kernel's buffers hold it, for a library built from source.
    public static let vertexDeclaration = """
    struct AtomicMeshVertex {
        packed_float3 position;
        packed_float3 color;
        packed_float3 normal;
        packed_float2 uv;
        packed_float2 uv1;
        uint tangent; // VertexTangent.packed: int1010102Normalized, zero for none
    };
    """

    /// Names the compiled pipeline: kernels with one identifier share it.
    public let identifier: String
    /// The compute function's name in the library.
    public let functionName: String
    /// Supplies the library. Called once per renderer, on a background thread.
    public let makeLibrary: @Sendable (any MTLDevice) throws -> any MTLLibrary

    /// Creates a kernel.
    public init(identifier: String, functionName: String,
                makeLibrary: @escaping @Sendable (any MTLDevice) throws -> any MTLLibrary) {
        self.identifier = identifier
        self.functionName = functionName
        self.makeLibrary = makeLibrary
    }
}
