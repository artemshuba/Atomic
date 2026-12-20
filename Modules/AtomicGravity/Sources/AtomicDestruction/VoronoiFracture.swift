import Foundation
import AtomicBase
import AtomicGravity

/// One baked fracture piece: render mesh + convex collider + where it sits in the source's local space.
public struct FractureChunk {
    /// Render mesh, centered on the chunk's own origin (its centroid).
    public let mesh: Mesh
    /// Convex collider, vertices in the chunk's local space (matching `mesh`).
    public let hull: ConvexHull
    /// The chunk's centroid in the *source* object's local space (where to place the chunk node).
    public let localCenter: Vector3
    /// Chunk volume (used to distribute mass).
    public let volume: Float
}

/// A breakable link between two baked chunks: they share a fracture face of `area`.
///
/// Emitted once per adjacent pair (`chunkA < chunkB`); Phase B3 turns each bond into a breakable
/// weld with strength proportional to `area`.
public struct FractureBond: Sendable, Equatable {
    /// Index into the bake's `chunks` array.
    public let chunkA: Int
    /// Index into the bake's `chunks` array; always `> chunkA`.
    public let chunkB: Int
    /// Shared-face area, in the source object's local-space units².
    public let area: Float
    /// Shared-face centroid, in the source object's local space (same space as `FractureChunk.localCenter`).
    public let centroid: Vector3

    /// Connects two authored chunks in ascending index order, using local-space contact geometry.
    public init(chunkA: Int, chunkB: Int, area: Float, centroid: Vector3) {
        precondition(chunkA >= 0 && chunkA < chunkB && area.isFinite && area >= 0)
        self.chunkA = chunkA
        self.chunkB = chunkB
        self.area = area
        self.centroid = centroid
    }
}

/// The result of a Voronoi fracture bake: the chunks plus the adjacency (bond) graph between them.
public struct FractureBake {
    /// The baked chunks, in the order chunk indices referenced by `bonds` mean.
    public let chunks: [FractureChunk]
    /// One entry per pair of chunks that share a fracture face, sorted by `(chunkA, chunkB)`.
    public let bonds: [FractureBond]
}

/// Procedural convex fracture by clipping a box against per-seed Voronoi bisector planes.
///
/// Each cell is the box clipped by the perpendicular bisector to every other seed, which is always a
/// convex polyhedron — so it maps directly to a `ConvexHull` collider and a render `Mesh`. Baking is
/// deterministic for a given `seed`.
public enum VoronoiFracture {
    /// Fractures an axis-aligned cube of edge `size`, centered at the origin, into convex chunks.
    ///
    /// `anisotropy` > 1 stretches space along a random axis before the Voronoi diagram is computed, so
    /// the cells come out thin along that axis once mapped back — sharp glassy slivers instead of
    /// equiaxed (ceramic-looking) chunks. `anisotropy == 1` gives chunky isotropic pieces.
    ///
    /// This is a thin wrapper over ``bakeCube(size:chunkCount:color:seed:anisotropy:)`` that drops the
    /// bond graph, kept so existing callers (``DestructionSystem``, editor demos, older tests) compile
    /// unchanged.
    public static func fractureCube(
        size: Float,
        chunkCount: Int,
        color: Vector3,
        seed: UInt64 = 0x9E3779B9,
        anisotropy: Float = 1
    ) -> [FractureChunk] {
        bakeCube(size: size, chunkCount: chunkCount, color: color, seed: seed, anisotropy: anisotropy).chunks
    }

    /// Fractures an axis-aligned cube of edge `size`, centered at the origin, into convex chunks and
    /// persists the cell adjacency (bond) graph between them.
    ///
    /// Adjacency falls out of the clip exactly: every face of a Voronoi cell is either inherited from
    /// the source box (no neighbor) or is the cap created by clipping against another seed's bisector
    /// plane (a neighbor across that face) — see `clip(_:planePoint:planeNormal:source:)`. Persisting
    /// that tag as each cell is built is exact and free; matching faces by plane equations after the
    /// fact would be the fragile alternative.
    ///
    /// - Parameters mirror ``fractureCube(size:chunkCount:color:seed:anisotropy:)``.
    /// - Returns: the baked chunks plus one ``FractureBond`` per pair of chunks that share a fracture
    ///   face, both computed in the *unwarped* (final, source-local) space so bond areas reflect the
    ///   actual cross-section regardless of `anisotropy`.
    public static func bakeCube(
        size: Float,
        chunkCount: Int,
        color: Vector3,
        seed: UInt64 = 0x9E3779B9,
        anisotropy: Float = 1
    ) -> FractureBake {
        var rng = SplitMix64(seed: seed)
        let seeds = (0..<max(1, chunkCount)).map { _ in
            Vector3(
                (rng.nextUnit() - 0.5) * size,
                (rng.nextUnit() - 0.5) * size,
                (rng.nextUnit() - 0.5) * size
            )
        }
        let axis = randomUnitVector(&rng)
        return bake(size: size, seeds: seeds, color: color, axis: axis, anisotropy: anisotropy)
    }

    /// Test seam: bakes from explicit seed positions and a fixed warp axis, bypassing the RNG so
    /// tests can construct exact geometry (e.g. two seeds symmetric about the cube center) instead of
    /// searching for a lucky `seed`. Not part of the public API — internal, `@testable`-only.
    static func bake(size: Float, seeds: [Vector3], color: Vector3, axis: Vector3, anisotropy: Float = 1) -> FractureBake {
        // Warp space along a random axis (stretch by `factor`); the inverse maps cells back into the
        // original cube, now sliced thin along that axis.
        let factor = max(1, anisotropy)
        func warp(_ point: Vector3, by scale: Float) -> Vector3 {
            point + axis * (Vector3.dot(point, axis) * (scale - 1))
        }

        let box = boxPolyhedron(size: Vector3(size, size, size)).map { face in
            TaggedFace(vertices: face.map { warp($0, by: factor) }, source: nil)
        }
        let warpedSeeds = seeds.map { warp($0, by: factor) }
        let inverse = 1 / factor

        // Indexed by seed index (not compacted): `nil` where a seed's cell degenerated away.
        let cells = voronoiCells(box: box, seeds: warpedSeeds)

        // Unwarp every cell's faces back into source-local space up front, so both chunk-building and
        // bond-area/centroid computation work in the same (final) space the spec requires. Tags are
        // unaffected by the warp (it only moves vertex positions).
        let unwarpedCells: [[TaggedFace]?] = cells.map { cell in
            cell.map { face in
                face.map { f in TaggedFace(vertices: f.vertices.map { warp($0, by: inverse) }, source: f.source) }
            }
        }

        // Build chunks and bonds from the *same* surviving-cell index mapping: `makeChunk` can return
        // nil for a degenerate cell, so a plain `compactMap` would silently desync any index computed
        // from the pre-compaction cell array. Track (seedIndex -> survivingChunkIndex) explicitly and
        // reuse it for both chunks and bonds so they can never disagree about what index means what.
        var chunks: [FractureChunk] = []
        var survivingIndex: [Int: Int] = [:]
        for (seedIndex, cell) in unwarpedCells.enumerated() {
            guard let cell, let chunk = makeChunk(faces: cell.map(\.vertices), color: color) else { continue }
            survivingIndex[seedIndex] = chunks.count
            chunks.append(chunk)
        }

        var bonds: [FractureBond] = []
        for (seedIndex, cell) in unwarpedCells.enumerated() {
            guard let cell, let chunkA = survivingIndex[seedIndex] else { continue }
            for face in cell {
                // Emit each adjacent pair once: only from the lower seed index's cell, and only if the
                // neighbor's cell also survived compaction.
                guard let neighborSeed = face.source, neighborSeed > seedIndex else { continue }
                guard let chunkB = survivingIndex[neighborSeed] else { continue }
                let (area, centroid) = polygonAreaAndCentroid(face.vertices)
                guard area > 1e-6 else { continue }
                bonds.append(FractureBond(chunkA: chunkA, chunkB: chunkB, area: area, centroid: centroid))
            }
        }
        bonds.sort { ($0.chunkA, $0.chunkB) < ($1.chunkA, $1.chunkB) }

        return FractureBake(chunks: chunks, bonds: bonds)
    }

    private static func randomUnitVector(_ rng: inout SplitMix64) -> Vector3 {
        let z = rng.nextUnit() * 2 - 1
        let theta = rng.nextUnit() * 2 * .pi
        let radius = (max(0, 1 - z * z)).squareRoot()
        return Vector3(radius * cos(theta), radius * sin(theta), z)
    }

    // MARK: - Voronoi cells

    /// A polyhedron face tagged with the seed index that created it, if any: `nil` for faces
    /// inherited from the source box, or the other seed's index for a bisector clip cap. Clipping an
    /// existing face only trims its vertex loop — the tag survives unchanged; if a clip fully removes
    /// a tagged face, that adjacency simply disappears from the result (no cleanup needed).
    private struct TaggedFace {
        var vertices: [Vector3]
        var source: Int?
    }

    /// Builds one cell per seed by clipping the box against every other seed's bisector plane, tagging
    /// each bisector's cap face with that seed's index. The result is indexed by seed index (not
    /// compacted) — index `i` may be `nil` for a seed whose cell degenerated below 4 faces — so a
    /// tagged `source` always maps directly back into this array; `bakeCube` builds its own
    /// surviving-chunk remap on top of this instead of assuming the array is already dense.
    private static func voronoiCells(box: [TaggedFace], seeds: [Vector3]) -> [[TaggedFace]?] {
        var cells: [[TaggedFace]?] = []
        for (index, seed) in seeds.enumerated() {
            var cell: [TaggedFace]? = box
            for (other, otherSeed) in seeds.enumerated() where other != index {
                guard let current = cell else { break }
                // Keep the half-space closer to `seed`: dot(x - midpoint, otherSeed - seed) <= 0.
                cell = clip(current, planePoint: (seed + otherSeed) * 0.5, planeNormal: otherSeed - seed, source: other)
            }
            cells.append((cell?.count ?? 0) >= 4 ? cell : nil)
        }
        return cells
    }

    private static func boxPolyhedron(size: Vector3) -> [[Vector3]] {
        let h = size * 0.5
        let v = [
            Vector3(-h.x, -h.y, -h.z), Vector3(h.x, -h.y, -h.z), Vector3(h.x, h.y, -h.z), Vector3(-h.x, h.y, -h.z),
            Vector3(-h.x, -h.y, h.z), Vector3(h.x, -h.y, h.z), Vector3(h.x, h.y, h.z), Vector3(-h.x, h.y, h.z)
        ]
        return [
            [v[0], v[1], v[2], v[3]],
            [v[5], v[4], v[7], v[6]],
            [v[4], v[0], v[3], v[7]],
            [v[1], v[5], v[6], v[2]],
            [v[4], v[5], v[1], v[0]],
            [v[3], v[2], v[6], v[7]]
        ]
    }

    // MARK: - Convex clipping

    /// Clips a convex polyhedron (tagged faces as ordered loops) by a plane, keeping the side where
    /// `dot(x - planePoint, planeNormal) <= 0`. Returns `nil` if everything is clipped away. The new
    /// cap face created by this clip (if any) is tagged with `source`; every trimmed face keeps its
    /// existing tag.
    private static func clip(
        _ faces: [TaggedFace], planePoint: Vector3, planeNormal rawNormal: Vector3, source: Int
    ) -> [TaggedFace]? {
        let eps: Float = 1e-5
        guard rawNormal.length() > 0 else { return faces }
        let normal = rawNormal.normalized()
        var result: [TaggedFace] = []
        var capPoints: [Vector3] = []

        for face in faces {
            var clipped: [Vector3] = []
            let count = face.vertices.count
            for i in 0..<count {
                let a = face.vertices[i]
                let b = face.vertices[(i + 1) % count]
                let da = Vector3.dot(a - planePoint, normal)
                let db = Vector3.dot(b - planePoint, normal)
                if da <= eps { clipped.append(a) }
                if (da < -eps && db > eps) || (da > eps && db < -eps) {
                    let t = da / (da - db)
                    let crossing = a + (b - a) * t
                    clipped.append(crossing)
                    capPoints.append(crossing)
                }
            }
            let cleaned = dedupLoop(clipped)
            if cleaned.count >= 3 { result.append(TaggedFace(vertices: cleaned, source: face.source)) }
        }

        if result.isEmpty { return nil }
        let cap = dedupPoints(capPoints)
        if cap.count >= 3 { result.append(TaggedFace(vertices: orderConvexPolygon(cap, normal: normal), source: source)) }
        return result
    }

    // MARK: - Cell → chunk

    private static func makeChunk(faces: [[Vector3]], color: Vector3) -> FractureChunk? {
        let vertices = dedupPoints(faces.flatMap { $0 })
        guard vertices.count >= 4 else { return nil }
        let centroid = average(vertices)
        let localVertices = vertices.map { $0 - centroid }

        var hullFaces: [ConvexHull.Face] = []
        var meshVertices: [Vertex] = []
        var meshIndices: [UInt32] = []
        var volume: Float = 0

        for face in faces {
            let raw = dedupLoop(face)
            guard raw.count >= 3 else { continue }

            var normal = newellNormal(raw)
            if Vector3.dot(normal, average(raw) - centroid) < 0 { normal = -normal }

            // Order the loop CCW about its outward normal so the fan triangles wind consistently
            // (right-hand normal outward = front-facing in the renderer); otherwise half the faces
            // get back-face culled.
            let loop = orderConvexPolygon(raw, normal: normal)

            hullFaces.append(ConvexHull.Face(normal: normal, indices: loop.map { nearestIndex(of: $0, in: vertices) }))

            let base = UInt32(meshVertices.count)
            for point in loop {
                meshVertices.append(Vertex(position: point - centroid, color: color, normal: normal))
            }
            for k in 1..<(loop.count - 1) {
                meshIndices.append(base)
                meshIndices.append(base + UInt32(k))
                meshIndices.append(base + UInt32(k + 1))
                let a = loop[0] - centroid
                let b = loop[k] - centroid
                let c = loop[k + 1] - centroid
                volume += abs(Vector3.dot(a, Vector3.cross(b, c))) / 6
            }
        }

        guard !hullFaces.isEmpty, volume > 1e-9 else { return nil }
        return FractureChunk(
            mesh: Mesh(vertices: meshVertices, indices: meshIndices),
            hull: ConvexHull(vertices: localVertices, faces: hullFaces),
            localCenter: centroid,
            volume: volume
        )
    }

    // MARK: - Geometry helpers

    private static func dedupPoints(_ points: [Vector3], tolerance: Float = 1e-4) -> [Vector3] {
        var out: [Vector3] = []
        for point in points where !out.contains(where: { ($0 - point).length() < tolerance }) {
            out.append(point)
        }
        return out
    }

    private static func dedupLoop(_ points: [Vector3], tolerance: Float = 1e-4) -> [Vector3] {
        guard points.count > 1 else { return points }
        var out: [Vector3] = []
        for point in points {
            if let last = out.last, (last - point).length() < tolerance { continue }
            out.append(point)
        }
        if out.count > 1, let first = out.first, let last = out.last, (first - last).length() < tolerance {
            out.removeLast()
        }
        return out
    }

    private static func orderConvexPolygon(_ points: [Vector3], normal: Vector3) -> [Vector3] {
        let center = average(points)
        var u = Vector3.cross(normal, Vector3(1, 0, 0))
        if u.length() < 1e-4 { u = Vector3.cross(normal, Vector3(0, 0, 1)) }
        u = u.normalized()
        let v = Vector3.cross(normal, u)
        return points.sorted { p, q in
            atan2(Vector3.dot(p - center, v), Vector3.dot(p - center, u))
                < atan2(Vector3.dot(q - center, v), Vector3.dot(q - center, u))
        }
    }

    private static func newellNormal(_ loop: [Vector3]) -> Vector3 {
        var normal = Vector3.zero
        let count = loop.count
        for i in 0..<count {
            let a = loop[i]
            let b = loop[(i + 1) % count]
            normal = normal + Vector3(
                (a.y - b.y) * (a.z + b.z),
                (a.z - b.z) * (a.x + b.x),
                (a.x - b.x) * (a.y + b.y)
            )
        }
        return normal.length() > 0 ? normal.normalized() : Vector3(0, 1, 0)
    }

    private static func nearestIndex(of point: Vector3, in vertices: [Vector3]) -> Int {
        var best = 0
        var bestDistance = Float.greatestFiniteMagnitude
        for (index, vertex) in vertices.enumerated() {
            let distance = (vertex - point).length()
            if distance < bestDistance {
                bestDistance = distance
                best = index
            }
        }
        return best
    }

    private static func average(_ points: [Vector3]) -> Vector3 {
        guard !points.isEmpty else { return .zero }
        var sum = Vector3.zero
        for point in points { sum = sum + point }
        return sum / Float(points.count)
    }

    /// Area and area-weighted centroid of a planar convex polygon loop, via fan triangulation from
    /// `loop[0]` (the loop is already a deduplicated, angularly-ordered convex cap — see
    /// `orderConvexPolygon` — so a fan is always valid, same approach `makeChunk` uses for volume).
    private static func polygonAreaAndCentroid(_ loop: [Vector3]) -> (area: Float, centroid: Vector3) {
        let cleaned = dedupLoop(loop)
        guard cleaned.count >= 3 else { return (0, average(cleaned)) }
        let origin = cleaned[0]
        var area: Float = 0
        var weightedCentroid = Vector3.zero
        for k in 1..<(cleaned.count - 1) {
            let a = origin
            let b = cleaned[k]
            let c = cleaned[k + 1]
            let triArea = Vector3.cross(b - a, c - a).length() * 0.5
            guard triArea > 0 else { continue }
            let triCentroid = (a + b + c) / 3
            area += triArea
            weightedCentroid = weightedCentroid + triCentroid * triArea
        }
        guard area > 0 else { return (0, average(cleaned)) }
        return (area, weightedCentroid / area)
    }
}

/// Small deterministic RNG so fracture bakes are reproducible.
private struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func nextUnit() -> Float {
        Float(next() >> 11) * (1.0 / 9007199254740992.0)
    }
}
