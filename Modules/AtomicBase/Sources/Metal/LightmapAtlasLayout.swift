import Foundation
import simd

/// Where the lightmapped geometry lies in the scene lightmap's atlas (``MetalLightmapPass``): one
/// rectangle per placed mesh, sized from its `uv1` charts at the texel size, and every atlas texel that
/// lies on one of its triangles.
struct LightmapAtlasLayout {
    /// One placed mesh: what its geometry holds (``contentKey(of:)``) and the exact world matrix it is
    /// drawn with. Not the mesh's identity: a host that builds its scene again makes the same walls as new
    /// meshes, and they must find their charts where they were.
    struct ChartKey: Hashable {
        var content: Int
        var world: SIMD16<Float>
    }

    /// One texel on lightmapped geometry; mirrors `LightmapTexel` in `Lightmap.metal`.
    struct Texel {
        /// xyz = world position, w = the atlas texel, `x | y << 16`, as bits.
        var position: SIMD4<Float>
        /// xyz = world normal.
        var normal: SIMD4<Float>
    }

    /// Texels kept free around each chart, so the bilinear lookup at its edge reads its own light.
    private static let chartPadding = 3
    /// How far outside a triangle, in texels, a texel centre may lie and still belong to it, so the
    /// texels along a chart's edge are baked rather than dilated.
    private static let edgeReach: Float = 0.75
    /// The same for the shadows' denser grid, in texels: every bilinear tap needs a value, diagonal taps at
    /// corners too.
    private static let shadowEdgeReach: Float = 1.42
    /// How far inside a chart's edge, in metres, the shadows of the texels beyond it are traced: on the edge itself
    /// they would see past the surface, a floor's from under its outer wall.
    private static let shadowEdgeInset: Float = 0.02
    /// Growth of the texel size each time the charts do not fit the largest atlas.
    private static let texelGrowth: Float = 1.25
    /// Room left over the charts' total area when choosing the atlas width.
    private static let packingSlack: Float = 1.15

    var width: Int
    var height: Int
    var texelSize: Float
    var texels: [Texel]
    var orderedKeys: [ChartKey] = []
    /// Each placed mesh's `uv1` scale (xy) and offset (zw) into atlas uv.
    var scaleOffsets: [ChartKey: SIMD4<Float>]

    /// The layout for `items`, keyed by `keys` (one per item), or `nil` when none has triangles. The texel
    /// size grows until the charts fit `maxSize`.
    static func make(items: [RenderGeometrySnapshot], keys: [ChartKey], texelSize: Float,
                     maxSize: Int, refineForShadows: Bool = false,
                     preferredOrder: [ChartKey]? = nil) -> LightmapAtlasLayout? {
        var placed: [ChartKey: RenderGeometrySnapshot] = [:]
        var order: [ChartKey] = []
        for (item, key) in zip(items, keys) where item.triangleCount > 0 && placed[key] == nil {
            placed[key] = item
            order.append(key)
        }
        guard !order.isEmpty else { return nil }

        if let preferredOrder, Set(order) == Set(preferredOrder) { order = preferredOrder }
        let bounds = order.map { chartBounds(of: placed[$0]!) }
        var texel = texelSize
        for _ in 0..<32 {
            if let packing = pack(bounds, texelSize: texel, maxSize: maxSize) {
                return rasterize(order.map { placed[$0]! }, keys: order, bounds: bounds, packing: packing,
                                 texelSize: texel, refineForShadows: refineForShadows)
            }
            texel *= texelGrowth
        }
        return nil
    }

    /// A hash of what decides a mesh's charts and texels: its triangles, and its vertices' positions,
    /// normals and lightmap uvs. Costs a pass over the mesh; callers keep it per mesh generation.
    static func contentKey(of item: RenderGeometrySnapshot) -> Int {
        var hasher = Hasher()
        hasher.combine(item.vertices.count)
        for vertex in item.vertices {
            hasher.combine(vertex.position.x)
            hasher.combine(vertex.position.y)
            hasher.combine(vertex.position.z)
            hasher.combine(vertex.normal.x)
            hasher.combine(vertex.normal.y)
            hasher.combine(vertex.normal.z)
            hasher.combine(vertex.uv1.x)
            hasher.combine(vertex.uv1.y)
        }
        hasher.combine(item.indices)
        return hasher.finalize()
    }

    static func worldKey(_ matrix: Matrix4x4) -> SIMD16<Float> {
        let m = matrix.metalSIMD
        return SIMD16<Float>(lowHalf: SIMD8<Float>(lowHalf: m.columns.0, highHalf: m.columns.1),
                             highHalf: SIMD8<Float>(lowHalf: m.columns.2, highHalf: m.columns.3))
    }

    // MARK: - Packing

    private struct Packing {
        var width: Int
        var height: Int
        /// Each chart's lower corner in the atlas, padding included.
        var origins: [SIMD2<Int>]
        var sizes: [SIMD2<Int>]
    }

    /// The bounds of a mesh's `uv1`, in metres.
    private static func chartBounds(of item: RenderGeometrySnapshot) -> (lower: SIMD2<Float>, upper: SIMD2<Float>) {
        var lower = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var upper = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)
        for vertex in item.vertices {
            let uv = SIMD2<Float>(vertex.uv1.x, vertex.uv1.y)
            lower = simd_min(lower, uv)
            upper = simd_max(upper, uv)
        }
        return (lower, upper)
    }

    /// Shelf-packs the charts' rectangles at `texelSize`, or `nil` when they do not fit `maxSize`.
    private static func pack(_ bounds: [(lower: SIMD2<Float>, upper: SIMD2<Float>)], texelSize: Float,
                             maxSize: Int) -> Packing? {
        let sizes = bounds.map { bound -> SIMD2<Int> in
            let extent = simd_max(bound.upper - bound.lower, .zero) / texelSize
            return SIMD2<Int>(Int(extent.x.rounded(.up)) + 1 + 2 * chartPadding,
                              Int(extent.y.rounded(.up)) + 1 + 2 * chartPadding)
        }
        let area = sizes.reduce(0) { $0 + $1.x * $1.y }
        let widest = sizes.map(\.x).max() ?? 1
        var width = 64
        while Float(width) < (Float(area).squareRoot() * packingSlack) || width < widest {
            width *= 2
        }
        guard width <= maxSize else { return nil }

        let order = sizes.indices.sorted { sizes[$0].y > sizes[$1].y }
        var origins = [SIMD2<Int>](repeating: .zero, count: sizes.count)
        var cursor = SIMD2<Int>(0, 0)
        var shelfHeight = 0
        for index in order {
            let size = sizes[index]
            if cursor.x + size.x > width {
                cursor = SIMD2<Int>(0, cursor.y + shelfHeight)
                shelfHeight = 0
            }
            origins[index] = cursor
            cursor.x += size.x
            shelfHeight = max(shelfHeight, size.y)
        }
        let height = (cursor.y + shelfHeight + 3) / 4 * 4
        guard height <= maxSize else { return nil }
        return Packing(width: width, height: height, origins: origins, sizes: sizes)
    }

    // MARK: - Texels

    /// The texel nearest a triangle so far within one chart: how far outside it the centre lies (texels),
    /// and the world point and normal there.
    private struct Candidate {
        var distance: Float = .greatestFiniteMagnitude
        var position = SIMD3<Float>.zero
        var normal = SIMD3<Float>.zero
    }

    private static func rasterize(_ items: [RenderGeometrySnapshot], keys: [ChartKey],
                                  bounds: [(lower: SIMD2<Float>, upper: SIMD2<Float>)], packing: Packing,
                                  texelSize: Float, refineForShadows: Bool) -> LightmapAtlasLayout? {
        // Preserve normalized UVs so indirect and direct lighting can share the draw binding.
        let side = max(packing.width, packing.height)
        if refineForShadows && side > 2048 { return nil }
        let factor = refineForShadows && side <= 1024 ? 2 : 1
        let atlasSize = SIMD2<Float>(Float(packing.width), Float(packing.height))
        var texels: [Texel] = []
        var scaleOffsets: [ChartKey: SIMD4<Float>] = [:]
        for (index, item) in items.enumerated() {
            let origin = SIMD2<Float>(Float(packing.origins[index].x + chartPadding),
                                      Float(packing.origins[index].y + chartPadding))
            let lower = bounds[index].lower
            // Atlas texel = (uv1 - lower) / texelSize + origin; atlas uv = texel / atlasSize.
            let scale = SIMD2<Float>(repeating: 1 / texelSize) / atlasSize
            let offset = (origin - lower / texelSize) / atlasSize
            scaleOffsets[keys[index]] = SIMD4<Float>(scale.x, scale.y, offset.x, offset.y)
            appendTexels(of: item, chartOrigin: packing.origins[index] &* factor,
                         chartSize: packing.sizes[index] &* factor,
                         edgeReach: refineForShadows
                            ? max(shadowEdgeReach, Mesh.lightmapReach / texelSize * Float(factor)) : edgeReach,
                         edgeInset: refineForShadows ? shadowEdgeInset / texelSize * Float(factor) : 0,
                         toTexel: { uv in ((uv - lower) / texelSize + origin) * Float(factor) }, into: &texels)
        }
        return LightmapAtlasLayout(width: packing.width * factor, height: packing.height * factor,
                                   texelSize: texelSize / Float(factor), texels: texels,
                                   orderedKeys: keys, scaleOffsets: scaleOffsets)
    }

    /// Finds, for every texel of one chart, the nearest of the item's triangles, and keeps the texels on
    /// or just beside one. Those beside lie `edgeInset` texels inside its edge.
    private static func appendTexels(of item: RenderGeometrySnapshot, chartOrigin: SIMD2<Int>, chartSize: SIMD2<Int>,
                                     edgeReach: Float, edgeInset: Float, toTexel: (SIMD2<Float>) -> SIMD2<Float>,
                                     into texels: inout [Texel]) {
        var candidates = [Candidate](repeating: Candidate(), count: chartSize.x * chartSize.y)
        let vertices = item.vertices
        let indices = item.indices

        for triangle in 0..<item.triangleCount {
            let corners = indices.isEmpty
                ? (triangle * 3, triangle * 3 + 1, triangle * 3 + 2)
                : (Int(indices[triangle * 3]), Int(indices[triangle * 3 + 1]), Int(indices[triangle * 3 + 2]))
            guard vertices.indices.contains(corners.0), vertices.indices.contains(corners.1),
                  vertices.indices.contains(corners.2) else { continue }

            let world = [corners.0, corners.1, corners.2].map { worldPoint(vertices[$0].position, item.worldMatrix) }
            let flat = [corners.0, corners.1, corners.2].map {
                toTexel(SIMD2<Float>(vertices[$0].uv1.x, vertices[$0].uv1.y))
            }
            let cross = simd_cross(world[1] - world[0], world[2] - world[0])
            guard simd_length(cross) > 1e-10 else { continue }

            let normal = simd_normalize(cross)
            rasterizeTriangle(flat: flat, world: world, normal: normal, chartOrigin: chartOrigin,
                              chartSize: chartSize, edgeReach: edgeReach, edgeInset: edgeInset,
                              candidates: &candidates)
        }

        for y in 0..<chartSize.y {
            for x in 0..<chartSize.x {
                let candidate = candidates[y * chartSize.x + x]
                guard candidate.distance <= edgeReach else { continue }
                let atlasX = UInt32(chartOrigin.x + x)
                let atlasY = UInt32(chartOrigin.y + y)
                let packed = Float(bitPattern: atlasX | atlasY << 16)
                texels.append(Texel(position: SIMD4<Float>(candidate.position, packed),
                                    normal: SIMD4<Float>(candidate.normal, 0)))
            }
        }
    }

    private static func rasterizeTriangle(flat: [SIMD2<Float>], world: [SIMD3<Float>], normal: SIMD3<Float>,
                                          chartOrigin: SIMD2<Int>, chartSize: SIMD2<Int>, edgeReach: Float,
                                          edgeInset: Float, candidates: inout [Candidate]) {
        let lower = simd_min(simd_min(flat[0], flat[1]), flat[2])
        let upper = simd_max(simd_max(flat[0], flat[1]), flat[2])
        let minX = max(Int((lower.x - edgeReach).rounded(.down)), chartOrigin.x)
        let minY = max(Int((lower.y - edgeReach).rounded(.down)), chartOrigin.y)
        let maxX = min(Int((upper.x + edgeReach).rounded(.up)), chartOrigin.x + chartSize.x - 1)
        let maxY = min(Int((upper.y + edgeReach).rounded(.up)), chartOrigin.y + chartSize.y - 1)
        guard minX <= maxX, minY <= maxY else { return }

        for y in minY...maxY {
            for x in minX...maxX {
                let centre = SIMD2<Float>(Float(x) + 0.5, Float(y) + 0.5)
                var (distance, weights) = nearestPoint(centre, flat[0], flat[1], flat[2])
                let slot = (y - chartOrigin.y) * chartSize.x + (x - chartOrigin.x)
                guard distance <= edgeReach, distance < candidates[slot].distance else { continue }

                if distance > 0, edgeInset > 0 {
                    let edge = flat[0] * weights.x + flat[1] * weights.y + flat[2] * weights.z
                    let inside = edge + (edge - centre) / distance * edgeInset
                    weights = nearestPoint(inside, flat[0], flat[1], flat[2]).1
                }
                candidates[slot] = Candidate(
                    distance: distance,
                    position: world[0] * weights.x + world[1] * weights.y + world[2] * weights.z,
                    normal: normal)
            }
        }
    }

    /// Distance from `p` to the triangle (zero inside) and the barycentric weights of the nearest point.
    private static func nearestPoint(_ p: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>,
                                     _ c: SIMD2<Float>) -> (Float, SIMD3<Float>) {
        let area = cross2(b - a, c - a)
        if abs(area) > 1e-12 {
            let wa = cross2(b - p, c - p) / area
            let wb = cross2(c - p, a - p) / area
            let wc = 1 - wa - wb
            if wa >= 0, wb >= 0, wc >= 0 {
                return (0, SIMD3<Float>(wa, wb, wc))
            }
        }

        var best: (Float, SIMD3<Float>) = (.greatestFiniteMagnitude, SIMD3<Float>(1, 0, 0))
        let edges: [(SIMD2<Float>, SIMD2<Float>, Int, Int)] = [(a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)]
        for (start, end, first, second) in edges {
            let edge = end - start
            let lengthSquared = simd_length_squared(edge)
            let t = lengthSquared > 0 ? min(max(simd_dot(p - start, edge) / lengthSquared, 0), 1) : 0
            let distance = simd_length(p - (start + edge * t))
            if distance < best.0 {
                var weights = SIMD3<Float>.zero
                weights[first] = 1 - t
                weights[second] = t
                best = (distance, weights)
            }
        }
        return best
    }

    private static func cross2(_ u: SIMD2<Float>, _ v: SIMD2<Float>) -> Float {
        u.x * v.y - u.y * v.x
    }

    private static func worldPoint(_ point: Vector3, _ matrix: Matrix4x4) -> SIMD3<Float> {
        let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
        return SIMD3<Float>(transformed.x, transformed.y, transformed.z)
    }
}
