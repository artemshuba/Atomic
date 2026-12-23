import AtomicAnimationCore
import AtomicBase
import Foundation
import simd

/// A skinned mesh deformed by the renderer: the mesh keeps its rest vertices and gets a matrix per joint.
struct GPUSkin {
    private let deformer: MeshDeformer
    private let jointBounds: SkinJointBounds
    /// Skeleton joint index for each skin joint.
    private let skeletonJoints: [Int]
    private let inverseBindMatrices: [simd_float4x4]

    /// Prepares `template`, whose vertices take the geometry's rest positions, normals and tangents.
    ///
    /// Returns `nil` for a mesh that has to stay on the CPU: one with morph targets the skeleton drives, or
    /// without influences.
    ///
    /// - Throws: ``Skin/BindingError/missingJoint(_:)`` when the skin names a joint the skeleton lacks.
    init?(geometry: SkinnedGeometry, template: Mesh, skeleton: Skeleton) throws {
        let binding = geometry.skin.binding
        let isMorphed = geometry.morphs.contains { skeleton.morphChannelIndex(of: $0.channel) != nil }
        guard !isMorphed, !binding.joints.isEmpty else { return nil }

        skeletonJoints = try geometry.skin.jointNames.map { name in
            guard let index = skeleton.index(of: name) else { throw Skin.BindingError.missingJoint(name) }
            return index
        }
        inverseBindMatrices = geometry.skin.inverseBindMatrices
        jointBounds = SkinJointBounds(positions: geometry.positions, skin: geometry.skin)

        var restVertices = template.vertices
        SkinnedAttributes(positions: geometry.positions, normals: geometry.normals, tangents: geometry.tangents)
            .write(to: &restVertices)
        deformer = MeshDeformer(
            restVertices: restVertices,
            kernel: SkinningKernel.kernel,
            constants: [Self.data(binding.offsets), Self.data(binding.joints), Self.data(binding.weights)],
            evaluate: { Self.evaluate(binding, restVertices: $0, parameters: $1) })
    }

    /// Poses `mesh` for the skeleton's joint model transforms.
    func pose(_ mesh: inout Mesh, modelTransforms: [simd_float4x4]) {
        var palette: [simd_float4x4] = []
        palette.reserveCapacity(skeletonJoints.count)
        for (joint, inverseBind) in zip(skeletonJoints, inverseBindMatrices) {
            palette.append(modelTransforms[joint] * inverseBind)
        }

        var parameters: [SIMD4<Float>] = []
        parameters.reserveCapacity(palette.count * 4)
        for matrix in palette {
            parameters += [matrix.columns.0, matrix.columns.1, matrix.columns.2, matrix.columns.3]
        }
        mesh.deform(with: deformer, parameters: parameters,
                    bounds: jointBounds.enclosing(palette: palette).map(AxisAlignedBoundingBox.init(corners:)))
    }

    /// The kernel's work on the CPU.
    private static func evaluate(_ binding: SkinBinding, restVertices: [Vertex],
                                 parameters: [SIMD4<Float>]) -> [Vertex] {
        let palette = stride(from: 0, to: parameters.count, by: 4).map {
            simd_float4x4(parameters[$0], parameters[$0 + 1], parameters[$0 + 2], parameters[$0 + 3])
        }
        let rest = SkinnedAttributes(vertices: restVertices)
        var deformed = rest
        _ = binding.blend(rest, palette: palette, into: &deformed)

        var vertices = restVertices
        deformed.write(to: &vertices)
        return vertices
    }

    private static func data<Element>(_ values: [Element]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }
}
