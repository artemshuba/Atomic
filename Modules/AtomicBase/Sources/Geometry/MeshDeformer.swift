// atomic-feature: geometry.mesh_deformation

import Foundation

/// Computes a mesh's vertices from unchanging rest vertices and a few parameters, on the GPU where the
/// renderer can and on the CPU everywhere else.
///
/// A deformer holds what stays the same from frame to frame: the rest vertices, the kernel and the
/// kernel's constant buffers. ``Mesh/deform(with:parameters:bounds:)`` supplies what changes. The
/// renderer runs the kernel once per new set of parameters, before the frame's first pass, so every raster
/// pass draws the deformed vertices without a shader variant of its own.
///
/// `AtomicBase` gives the parameters no meaning: skinning, wind or a wave are the kernel's business.
///
/// - Important: The kernel and ``evaluate`` must compute the same vertices. Ray tracing, the path tracer,
///   picking and export read ``evaluate``, as does a raster frame whose kernel is still compiling.
/// - Note: Share one deformer between meshes that have the same rest vertices: its GPU buffers are made once
///   and live as long as it does.
public final class MeshDeformer: Sendable {
    /// Computes the deformed vertices on the CPU: as many as the rest vertices, in the same order.
    public typealias Evaluator = @Sendable (_ restVertices: [Vertex], _ parameters: [SIMD4<Float>]) -> [Vertex]

    /// The vertices before deformation.
    public let restVertices: [Vertex]
    /// The GPU form of the deformation.
    public let kernel: MeshDeformationKernel
    /// Contents of the kernel's constant buffers, bound in order from
    /// ``MeshDeformationKernel/firstConstantBufferIndex``. None may be empty.
    public let constants: [Data]
    /// The CPU form of the deformation.
    public let evaluate: Evaluator

    /// Creates a deformer of `restVertices`.
    public init(restVertices: [Vertex], kernel: MeshDeformationKernel, constants: [Data] = [],
                evaluate: @escaping Evaluator) {
        precondition(constants.allSatisfy { !$0.isEmpty }, "a constant buffer without contents")
        self.restVertices = restVertices
        self.kernel = kernel
        self.constants = constants
        self.evaluate = evaluate
    }
}

/// One state of a deformed mesh: its deformer and the parameters it is evaluated for.
public struct MeshDeformation: Sendable {
    public let deformer: MeshDeformer
    /// What the kernel reads at ``MeshDeformationKernel/parameterBufferIndex``.
    public let parameters: [SIMD4<Float>]

    /// The deformed vertices, computed now on the CPU.
    /// - Performance: O(vertices) and allocates on every call.
    func evaluateVertices() -> [Vertex] {
        let vertices = deformer.evaluate(deformer.restVertices, parameters)
        precondition(vertices.count == deformer.restVertices.count, "a deformer keeps the vertex count")
        return vertices
    }
}
