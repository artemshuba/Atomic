import AtomicAnimationCore
import AtomicBase
import simd

extension SkinnedAttributes {
    /// The skinned attributes of `vertices`; without tangents when no vertex has an authored one.
    init(vertices: [Vertex]) {
        self.init(
            positions: vertices.map { SIMD3($0.position.x, $0.position.y, $0.position.z) },
            normals: vertices.map { SIMD3($0.normal.x, $0.normal.y, $0.normal.z) },
            tangents: Self.tangents(of: vertices))
    }

    /// The authored tangents of `vertices` (zero where one has none), or empty when none has.
    static func tangents(of vertices: [Vertex]) -> [SIMD4<Float>] {
        guard vertices.contains(where: \.tangent.isAuthored) else { return [] }
        return vertices.map {
            let direction = $0.tangent.direction
            return SIMD4(direction.x, direction.y, direction.z, $0.tangent.bitangentSign)
        }
    }

    /// Replaces the skinned attributes of `vertices`, one per position; without tangents theirs stay.
    func write(to vertices: inout [Vertex]) {
        positions.withUnsafeBufferPointer { positions in
            normals.withUnsafeBufferPointer { normals in
                for index in vertices.indices {
                    let p = positions[index], n = normals[index]
                    vertices[index].position = Vector3(p.x, p.y, p.z)
                    vertices[index].normal = Vector3(n.x, n.y, n.z)
                }
            }
        }
        tangents.withUnsafeBufferPointer { tangents in
            for index in tangents.indices {
                let t = tangents[index]
                vertices[index].tangent = VertexTangent(Vector3(t.x, t.y, t.z), bitangentSign: t.w)
            }
        }
    }
}

extension AxisAlignedBoundingBox {
    init(corners: (min: SIMD3<Float>, max: SIMD3<Float>)) {
        self.init(min: Vector3(corners.min.x, corners.min.y, corners.min.z),
                  max: Vector3(corners.max.x, corners.max.y, corners.max.z))
    }
}
