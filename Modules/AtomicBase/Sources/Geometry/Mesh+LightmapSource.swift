import Foundation
import simd

public extension Mesh {
    /// How far past a chart's edge the atlas holds its light, in metres. Less than half the gap between charts.
    static let lightmapReach: Float = 0.15

    /// The mesh reading its light from the place one of `sources` has in the scene lightmap's atlas: what is drawn
    /// in the place of geometry that is lit unseen, such as a wall whose corners changed when the walls beside it
    /// were taken away.
    ///
    /// Faces lie in the source's charts where they share its planes. One that runs on past a chart, as a wall does at
    /// a corner whose other wall is gone, reads the chart to ``lightmapReach`` past its edge and is stretched over the
    /// rest. The other faces get a negative `uv1` and are lit as if they were in no atlas. Of the sources the one that
    /// holds the most of the mesh's area is taken. Both must be placed alike in the world. The result is not
    /// ``isLightmapped`` itself, so drawing it lays no atlas out again. Without a source that holds any of it the
    /// mesh is returned as it is.
    ///
    /// - Parameter sources: Meshes made by ``withLightmapCharts(gap:)``.
    func readingLightmap(of sources: [Mesh]) -> Mesh {
        let triangles = LightmapChartBuilder.triangles(of: self)
        var best: (mesh: Mesh, area: Float)?
        for source in sources where source.isLightmapped {
            let reader = LightmapSourceReader(source: source)
            guard let read = reader.read(self, triangles: triangles), read.area > best?.area ?? 0 else { continue }

            best = read
        }
        return best?.mesh ?? self
    }
}

/// Finds faces in the charts of one lightmapped mesh (``Mesh/readingLightmap(of:)``).
private struct LightmapSourceReader {
    /// One chart of the source: its plane, its place in `uv1` and what it covers there.
    private struct Chart {
        let normal: SIMD3<Float>
        let distance: Float
        let axisU: SIMD3<Float>
        let axisV: SIMD3<Float>
        let offset: SIMD2<Float>
        var lower: SIMD2<Float>
        var upper: SIMD2<Float>

        func uv(of point: SIMD3<Float>) -> SIMD2<Float> {
            SIMD2(simd_dot(point, axisU), simd_dot(point, axisV)) + offset
        }

        /// The place nearest `uv` the atlas holds light for.
        func held(_ uv: SIMD2<Float>) -> SIMD2<Float> {
            simd_clamp(uv, lower - Mesh.lightmapReach, upper + Mesh.lightmapReach)
        }

        /// How far outside the chart's bounds `uv` lies, in metres.
        func overhang(of uv: SIMD2<Float>) -> Float {
            let past = simd_max(simd_max(lower - uv, uv - upper), .zero)
            return max(past.x, past.y)
        }
    }

    /// A vertex of the result: one of the mesh's, in one of the charts or in none.
    private struct Corner: Hashable {
        let vertex: UInt32
        let chart: Int?
    }

    /// How far past a chart a face of it may run on, in metres: a thick wall's thickness, which a wall gains at a
    /// corner whose other wall is gone.
    private static let longestOverhang: Float = 0.6
    /// `uv1` of a face without a place in the source.
    private static let noPlace = Vector2(-1, -1)
    /// Triangles whose charts place them this close, in metres, are in one chart.
    private static let offsetTolerance: Float = 0.001

    private let source: Mesh
    private let charts: [Chart]

    init(source: Mesh) {
        self.source = source
        charts = Self.charts(of: source)
    }

    /// `mesh` reading the source's light, and the area of it that does; nil when none does.
    func read(_ mesh: Mesh, triangles: [[UInt32]]) -> (mesh: Mesh, area: Float)? {
        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        var placed: [Corner: UInt32] = [:]
        var area: Float = 0
        for triangle in triangles {
            let points = triangle.map { LightmapChartBuilder.point(mesh.vertices[Int($0)].position) }
            let chart = chart(holding: points)
            if chart != nil {
                area += simd_length(simd_cross(points[1] - points[0], points[2] - points[0])) / 2
            }
            for (vertex, point) in zip(triangle, points) {
                let corner = Corner(vertex: vertex, chart: chart)
                if let index = placed[corner] {
                    indices.append(index)
                    continue
                }

                var copy = mesh.vertices[Int(vertex)]
                let place = chart.map { charts[$0].held(charts[$0].uv(of: point)) }
                copy.uv1 = place.map { Vector2($0.x, $0.y) } ?? Self.noPlace
                let index = UInt32(vertices.count)
                vertices.append(copy)
                placed[corner] = index
                indices.append(index)
            }
        }
        guard area > 0 else { return nil }

        var result = Mesh(id: mesh.id, vertices: vertices, indices: indices)
        result.lightmapSource = Mesh.LightmapSource(source)
        return (result, area)
    }

    /// The chart on the plane of the triangle `points` that it runs on past the least; nil when it starts in none.
    private func chart(holding points: [SIMD3<Float>]) -> Int? {
        guard let (normal, distance) = LightmapChartBuilder.plane(of: points) else { return nil }

        var nearest: (index: Int, overhang: Float)?
        for (index, chart) in charts.enumerated() where Self.isSamePlane(chart, normal: normal, distance: distance) {
            let overhangs = points.map { chart.overhang(of: chart.uv(of: $0)) }
            guard let least = overhangs.min(), let overhang = overhangs.max(),
                  least <= Mesh.lightmapReach, overhang <= Self.longestOverhang,
                  overhang < nearest?.overhang ?? .infinity else { continue }

            nearest = (index, overhang)
        }
        return nearest?.index
    }

    private static func charts(of source: Mesh) -> [Chart] {
        var charts: [Chart] = []
        for triangle in LightmapChartBuilder.triangles(of: source) {
            let corners = triangle.map { source.vertices[Int($0)] }
            let points = corners.map { LightmapChartBuilder.point($0.position) }
            guard let (normal, distance) = LightmapChartBuilder.plane(of: points) else { continue }

            let uvs = corners.map { SIMD2<Float>($0.uv1.x, $0.uv1.y) }
            let lower = simd_min(simd_min(uvs[0], uvs[1]), uvs[2])
            let upper = simd_max(simd_max(uvs[0], uvs[1]), uvs[2])
            let (axisU, axisV) = LightmapChartBuilder.frame(for: normal)
            let offset = uvs[0] - SIMD2(simd_dot(points[0], axisU), simd_dot(points[0], axisV))
            if let known = charts.firstIndex(where: {
                isSamePlane($0, normal: normal, distance: distance) && simd_distance($0.offset, offset) < offsetTolerance
            }) {
                charts[known].lower = simd_min(charts[known].lower, lower)
                charts[known].upper = simd_max(charts[known].upper, upper)
            } else {
                charts.append(Chart(normal: normal, distance: distance, axisU: axisU, axisV: axisV, offset: offset,
                                    lower: lower, upper: upper))
            }
        }
        return charts
    }

    private static func isSamePlane(_ chart: Chart, normal: SIMD3<Float>, distance: Float) -> Bool {
        simd_dot(chart.normal, normal) > LightmapChartBuilder.planeNormalTolerance
            && abs(chart.distance - distance) < LightmapChartBuilder.planeDistanceTolerance
    }
}
