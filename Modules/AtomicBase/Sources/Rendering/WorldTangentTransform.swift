//
//  WorldTangentTransform.swift
//  AtomicBase
//
//  Moves authored vertex tangents into world space for the path tracer, as the raster vertex and
// fragment stages do.
//

import simd

/// One item's rule for authored tangents: the world matrix's linear part, whether it mirrors, and the
/// material's UV mirroring. Built once per item, applied per vertex.
struct WorldTangentTransform {
    /// The world matrix's rotation and scale.
    private let linear: simd_float3x3
    /// Flips for the tangent (x) and the bitangent (y): a negative material UV scale mirrors the map
    /// along that axis, and a mirroring world matrix flips the bitangent's side.
    private let flips: SIMD2<Float>

    init(worldMatrix: Matrix4x4, material: RenderMaterialSnapshot) {
        linear = simd_float3x3(rows: [
            SIMD3<Float>(worldMatrix[0, 0], worldMatrix[0, 1], worldMatrix[0, 2]),
            SIMD3<Float>(worldMatrix[1, 0], worldMatrix[1, 1], worldMatrix[1, 2]),
            SIMD3<Float>(worldMatrix[2, 0], worldMatrix[2, 1], worldMatrix[2, 2]),
        ])

        let uvScale = PathTracerInstancePlacementKey.uvTransform(of: material).scale
        let handedness: Float = simd_determinant(linear) < 0 ? -1 : 1
        flips = SIMD2(Self.sign(uvScale.x), Self.sign(uvScale.y) * handedness)
    }

    /// The tangent in world space, in the material's UV space; ``VertexTangent/none`` stays none.
    func callAsFunction(_ tangent: VertexTangent) -> VertexTangent {
        guard tangent.isAuthored else { return .none }

        let direction = linear * tangent.direction.simd * flips.x
        return VertexTangent(Vector3(direction), bitangentSign: tangent.bitangentSign * flips.x * flips.y)
    }

    private static func sign(_ value: Float) -> Float {
        value < 0 ? -1 : 1
    }
}
