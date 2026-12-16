import Foundation
import simd

public extension Mesh {
    /// The mesh with lightmap charts in its vertices' `uv1`, marked ``isLightmapped``.
    ///
    /// Triangles are grouped into flat charts: one per plane and connected piece, so a wall's two faces,
    /// its ends and its top each get their own. Each chart is laid flat in metres, without stretch, and
    /// the charts are packed side by side with `gap` metres between them. Vertices shared by two charts
    /// are split, so the result can hold more vertices than the source; the first uv set, normals and
    /// tangents are kept. Meant for the flat, mostly rectangular surfaces of a building shell; curved
    /// geometry gets one chart per facet.
    ///
    /// - Parameter gap: Space between charts, in metres. It keeps light from one chart from bleeding into
    ///   the next in the atlas, so it should hold at least three lightmap texels. Default `0.3`.
    func withLightmapCharts(gap: Float = 0.3) -> Mesh {
        let triangles = LightmapChartBuilder.triangles(of: self)
        guard !triangles.isEmpty else { return self }

        let charts = LightmapChartBuilder.charts(for: triangles, vertices: vertices)
        let placements = LightmapChartBuilder.pack(charts, gap: max(gap, 0))
        var newVertices: [Vertex] = []
        var newIndices: [UInt32] = []
        newVertices.reserveCapacity(vertices.count)
        newIndices.reserveCapacity(triangles.count * 3)
        for (chart, offset) in zip(charts, placements) {
            var remap: [UInt32: UInt32] = [:]
            for triangle in chart.triangles {
                for corner in triangles[triangle] {
                    if let existing = remap[corner] {
                        newIndices.append(existing)
                        continue
                    }
                    var vertex = vertices[Int(corner)]
                    let flat = chart.project(vertex.position) - chart.lower + offset
                    vertex.uv1 = Vector2(flat.x, flat.y)
                    let index = UInt32(newVertices.count)
                    newVertices.append(vertex)
                    remap[corner] = index
                    newIndices.append(index)
                }
            }
        }

        var mesh = Mesh(id: id, vertices: newVertices, indices: newIndices)
        mesh.isLightmapped = true
        return mesh
    }
}

/// Groups a mesh's triangles into flat charts and packs them (``Mesh/withLightmapCharts(gap:)``).
enum LightmapChartBuilder {
    /// One flat chart: triangles on one plane that touch, and the plane's 2D frame.
    struct Chart {
        var triangles: [Int]
        var axisU: SIMD3<Float>
        var axisV: SIMD3<Float>
        var lower: SIMD2<Float>
        var upper: SIMD2<Float>

        var size: SIMD2<Float> { upper - lower }

        func project(_ position: Vector3) -> SIMD2<Float> {
            let point = SIMD3<Float>(position.x, position.y, position.z)
            return SIMD2<Float>(simd_dot(point, axisU), simd_dot(point, axisV))
        }
    }

    /// Two faces count as one plane when their normals agree to this cosine…
    static let planeNormalTolerance: Float = 0.999
    /// …and their planes lie this close, in metres.
    static let planeDistanceTolerance: Float = 0.001
    /// Positions closer than this, in metres, are one point when joining triangles into pieces.
    private static let weldTolerance: Float = 0.0005
    /// A plane this close to level lays its chart along world x and z.
    private static let levelPlaneCosine: Float = 0.9

    /// The mesh's triangles as index triples, skipping out-of-range ones.
    static func triangles(of mesh: Mesh) -> [[UInt32]] {
        let vertexCount = mesh.vertices.count
        var result: [[UInt32]] = []
        if mesh.indices.isEmpty {
            var index = 0
            while index + 2 < vertexCount {
                result.append([UInt32(index), UInt32(index + 1), UInt32(index + 2)])
                index += 3
            }
            return result
        }

        var index = 0
        while index + 2 < mesh.indices.count {
            let triangle = Array(mesh.indices[index..<(index + 3)])
            if triangle.allSatisfy({ Int($0) < vertexCount }) {
                result.append(triangle)
            }
            index += 3
        }
        return result
    }

    /// Splits the triangles into charts by plane, then by connected piece within a plane.
    static func charts(for triangles: [[UInt32]], vertices: [Vertex]) -> [Chart] {
        // Planes first: a face normal and its distance from the origin.
        var planes: [(normal: SIMD3<Float>, distance: Float, triangles: [Int])] = []
        for (index, triangle) in triangles.enumerated() {
            guard let (normal, distance) = plane(of: triangle.map { point(vertices[Int($0)].position) }) else {
                continue
            }

            if let plane = planes.firstIndex(where: {
                simd_dot($0.normal, normal) > planeNormalTolerance
                    && abs($0.distance - distance) < planeDistanceTolerance
            }) {
                planes[plane].triangles.append(index)
            } else {
                planes.append((normal, distance, [index]))
            }
        }

        var charts: [Chart] = []
        for plane in planes {
            let (axisU, axisV) = frame(for: plane.normal)
            for piece in connectedPieces(of: plane.triangles, triangles: triangles, vertices: vertices) {
                var chart = Chart(triangles: piece, axisU: axisU, axisV: axisV,
                                  lower: SIMD2<Float>(repeating: .greatestFiniteMagnitude),
                                  upper: SIMD2<Float>(repeating: -.greatestFiniteMagnitude))
                for triangle in piece {
                    for corner in triangles[triangle] {
                        let flat = chart.project(vertices[Int(corner)].position)
                        chart.lower = simd_min(chart.lower, flat)
                        chart.upper = simd_max(chart.upper, flat)
                    }
                }
                charts.append(chart)
            }
        }
        return charts
    }

    /// Where each chart's lower corner goes, in metres: shelves of charts, tallest first.
    static func pack(_ charts: [Chart], gap: Float) -> [SIMD2<Float>] {
        let area = charts.reduce(Float(0)) { $0 + ($1.size.x + gap) * ($1.size.y + gap) }
        let widest = charts.map { $0.size.x + gap }.max() ?? 0
        let shelfWidth = max(area.squareRoot(), widest)
        let order = charts.indices.sorted { charts[$0].size.y > charts[$1].size.y }

        var placements = [SIMD2<Float>](repeating: .zero, count: charts.count)
        var cursor = SIMD2<Float>(gap, gap)
        var shelfHeight: Float = 0
        for index in order {
            let size = charts[index].size
            if cursor.x + size.x + gap > shelfWidth + gap, cursor.x > gap {
                cursor = SIMD2<Float>(gap, cursor.y + shelfHeight + gap)
                shelfHeight = 0
            }
            placements[index] = cursor
            cursor.x += size.x + gap
            shelfHeight = max(shelfHeight, size.y)
        }
        return placements
    }

    /// The unit normal of the triangle `points` and its plane's distance from the origin; nil for a sliver.
    static func plane(of points: [SIMD3<Float>]) -> (normal: SIMD3<Float>, distance: Float)? {
        let cross = simd_cross(points[1] - points[0], points[2] - points[0])
        let length = simd_length(cross)
        guard length > 1e-12 else { return nil }

        let normal = cross / length
        return (normal, simd_dot(normal, points[0]))
    }

    /// Two axes in the plane: along world x and z for a level plane, else level and up.
    static func frame(for normal: SIMD3<Float>) -> (SIMD3<Float>, SIMD3<Float>) {
        if abs(normal.y) > levelPlaneCosine {
            return (SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 0, 1))
        }
        let axisU = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), normal))
        let axisV = simd_cross(normal, axisU)
        return (axisU, axisV)
    }

    /// The triangles of one plane split into pieces that share a corner position.
    private static func connectedPieces(of members: [Int], triangles: [[UInt32]], vertices: [Vertex]) -> [[Int]] {
        var parent = Array(members.indices)
        func root(_ index: Int) -> Int {
            var current = index
            while parent[current] != current {
                parent[current] = parent[parent[current]]
                current = parent[current]
            }
            return current
        }

        var owner: [SIMD3<Int32>: Int] = [:]
        for (slot, triangle) in members.enumerated() {
            for corner in triangles[triangle] {
                let key = weldKey(vertices[Int(corner)].position)
                if let other = owner[key] {
                    parent[root(slot)] = root(other)
                } else {
                    owner[key] = slot
                }
            }
        }

        var pieces: [Int: [Int]] = [:]
        var order: [Int] = []
        for (slot, triangle) in members.enumerated() {
            let key = root(slot)
            if pieces[key] == nil { order.append(key) }
            pieces[key, default: []].append(triangle)
        }
        return order.compactMap { pieces[$0] }
    }

    private static func weldKey(_ position: Vector3) -> SIMD3<Int32> {
        SIMD3<Int32>(Int32((position.x / weldTolerance).rounded()),
                     Int32((position.y / weldTolerance).rounded()),
                     Int32((position.z / weldTolerance).rounded()))
    }

    static func point(_ position: Vector3) -> SIMD3<Float> {
        SIMD3<Float>(position.x, position.y, position.z)
    }
}
