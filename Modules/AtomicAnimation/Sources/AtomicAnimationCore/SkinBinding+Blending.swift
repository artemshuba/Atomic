import simd

/// The vertex attributes linear blend skinning moves, as one array each.
package struct SkinnedAttributes {
    package var positions: [SIMD3<Float>]
    package var normals: [SIMD3<Float>]
    /// Tangents (xyz, with the bitangent's sign in w), or empty when the mesh has none.
    package var tangents: [SIMD4<Float>]

    package init(positions: [SIMD3<Float>], normals: [SIMD3<Float>], tangents: [SIMD4<Float>]) {
        self.positions = positions
        self.normals = normals
        self.tangents = tangents
    }
}

extension SkinBinding {
    /// Linear blend skinning: writes `rest` moved by `palette` (a matrix per skin joint, mesh space to model
    /// space) into `output`, whose arrays already have the size of the rest ones. A vertex without influences
    /// keeps its rest attributes. Returns the smallest box around the positions, or `nil` without vertices.
    ///
    /// The one CPU implementation: ``SkinDeformer`` and the CPU form of GPU skinning both run it, and the GPU
    /// kernel repeats its steps.
    ///
    /// - Performance: Allocation-free; O(influences).
    package func blend(
        _ rest: SkinnedAttributes,
        palette: [simd_float4x4],
        into output: inout SkinnedAttributes
    ) -> (min: SIMD3<Float>, max: SIMD3<Float>)? {
        precondition(rest.positions.count == vertexCount && output.positions.count == vertexCount,
                     "attributes of another mesh")
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        offsets.withUnsafeBufferPointer { offsets in
        joints.withUnsafeBufferPointer { joints in
        weights.withUnsafeBufferPointer { weights in
        palette.withUnsafeBufferPointer { palette in
        rest.positions.withUnsafeBufferPointer { positions in
        rest.normals.withUnsafeBufferPointer { normals in
        rest.tangents.withUnsafeBufferPointer { tangents in
        output.positions.withUnsafeMutableBufferPointer { outPositions in
        output.normals.withUnsafeMutableBufferPointer { outNormals in
        output.tangents.withUnsafeMutableBufferPointer { outTangents in
            let hasTangents = !outTangents.isEmpty
            for vertex in 0..<outPositions.count {
                let start = Int(offsets[vertex]), end = Int(offsets[vertex + 1])
                guard start < end else {
                    outPositions[vertex] = positions[vertex]
                    outNormals[vertex] = normals[vertex]
                    if hasTangents { outTangents[vertex] = tangents[vertex] }
                    low = simd_min(low, positions[vertex])
                    high = simd_max(high, positions[vertex])
                    continue
                }

                var c0 = SIMD4<Float>.zero, c1 = SIMD4<Float>.zero, c2 = SIMD4<Float>.zero, c3 = SIMD4<Float>.zero
                for influence in start..<end {
                    let matrix = palette[Int(joints[influence])], weight = weights[influence]
                    c0 += matrix.columns.0 * weight
                    c1 += matrix.columns.1 * weight
                    c2 += matrix.columns.2 * weight
                    c3 += matrix.columns.3 * weight
                }

                let p = positions[vertex], n = normals[vertex]
                let position = SIMD3(c0.x, c0.y, c0.z) * p.x + SIMD3(c1.x, c1.y, c1.z) * p.y
                    + SIMD3(c2.x, c2.y, c2.z) * p.z + SIMD3(c3.x, c3.y, c3.z)
                let normal = SIMD3(c0.x, c0.y, c0.z) * n.x + SIMD3(c1.x, c1.y, c1.z) * n.y
                    + SIMD3(c2.x, c2.y, c2.z) * n.z
                let length = simd_length(normal)
                outPositions[vertex] = position
                outNormals[vertex] = length > 0 ? normal / length : n
                low = simd_min(low, position)
                high = simd_max(high, position)

                if hasTangents {
                    let t = tangents[vertex]
                    let tangent = SIMD3(c0.x, c0.y, c0.z) * t.x + SIMD3(c1.x, c1.y, c1.z) * t.y
                        + SIMD3(c2.x, c2.y, c2.z) * t.z
                    let tangentLength = simd_length(tangent)
                    outTangents[vertex] = tangentLength > 0 ? SIMD4(tangent / tangentLength, t.w) : t
                }
            }
        }
        }
        }
        }
        }
        }
        }
        }
        }
        }
        return vertexCount == 0 ? nil : (low, high)
    }
}
