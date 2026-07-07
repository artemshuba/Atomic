//
//  Primitives+Extrude.swift
//  AtomicBase
//
//  Created by Artem Shuba on 06/07/2026.
//

import Foundation

extension Primitives {
    /// Errors thrown by ``extrude(profile:depth:color:)`` for input that cannot produce a valid mesh.
    public enum ExtrudeError: Error, Equatable, CustomStringConvertible {
        /// The profile has fewer than 3 points (not a polygon).
        case tooFewPoints(Int)
        /// The profile encloses no area (all points collinear, or zero signed area).
        case degenerate
        /// The profile is self-intersecting, or ear-clipping could not triangulate it (typically the
        /// symptom of a non-simple polygon such as a figure-eight).
        case selfIntersecting
        /// `depth` is not a positive, finite value.
        case invalidDepth(Float)
        /// A profile point is non-finite (NaN/inf).
        case nonFinitePoint(Int)

        public var description: String {
            switch self {
            case let .tooFewPoints(count):
                return "Profile needs at least 3 points; got \(count)."
            case .degenerate:
                return "Profile is degenerate (collinear points / zero enclosed area)."
            case .selfIntersecting:
                return "Profile is self-intersecting or not a simple polygon; ear-clipping failed."
            case let .invalidDepth(depth):
                return "Depth must be positive and finite; got \(depth)."
            case let .nonFinitePoint(index):
                return "Profile point \(index) is not finite (NaN/inf)."
            }
        }
    }

    /// Extrudes a 2D polygon *profile* into a solid prism.
    ///
    /// ## Convention (quote this verbatim in tooling/prompts)
    /// The profile is a polygon in the **XY plane** (each point is `[x, y]`, x horizontal, y up).
    /// It is extruded along **+Z** by `depth` (the model's depth). The generated mesh is **centered on
    /// its local origin**: the bounding-box center is at `(0, 0, 0)`, so a host can treat the node
    /// position as the object's center exactly like ``cube(size:)`` or ``sphere(radius:...)``.
    ///
    /// This makes the extrusion ideal for architectural cross-sections drawn as a front elevation:
    /// - **Gable roof:** triangle profile `[[-w/2, 0], [w/2, 0], [0, h]]` extruded along depth `d`
    ///   yields a ridge running along z, spanning width `w`, rising `h`, `d` deep. Rotate the node if a
    ///   different ridge axis is wanted.
    /// - Walls, road/kerb sections, stair steps, and picture frames are all the same mechanism: draw
    ///   the cross-section, give it depth.
    ///
    /// ## Geometry
    /// - The profile winding may be given clockwise or counter-clockwise; it is normalized internally
    ///   to CCW so both caps and the side walls come out with correct outward normals under the
    ///   renderer's CCW-front convention.
    /// - **Caps** (front `+Z`, back `-Z`) are triangulated by ear clipping, so convex *and* simple
    ///   concave polygons (L-shapes, U-shapes) are supported. Caps are flat-shaded (planar normals).
    /// - **Sides** are hard-edged per profile segment: each edge becomes its own quad with its own
    ///   normal, so profile corners stay sharp (no smoothing across corners).
    /// - **UVs:** side faces unwrap by perimeter distance (u) × depth (v); caps are planar-mapped from
    ///   the profile's XY extent into `0...1`. `uv1` mirrors `uv0` so the mesh is lightmap-compatible.
    ///
    /// - Parameters:
    ///   - profile: The 2D cross-section polygon (`>= 3` points), simple (non-self-intersecting),
    ///     in the XY plane. Winding may be CW or CCW.
    ///   - depth: Extrusion length along `+Z` (`> 0`, finite).
    ///   - color: Per-vertex color for the whole mesh.
    /// - Returns: A centered, closed prism ``Mesh``.
    /// - Throws: ``ExtrudeError`` for too-few / non-finite / degenerate / self-intersecting profiles
    ///   or a non-positive depth. Never returns a garbage or open mesh.
    public static func extrude(
        profile: [Vector2],
        depth: Float,
        color: Vector3 = Vector3(0.72, 0.78, 0.86)
    ) throws -> Mesh {
        guard depth.isFinite, depth > 0 else { throw ExtrudeError.invalidDepth(depth) }

        // Validate + condition the profile (dedupe, CCW-normalize, ear-clip caps) with the same
        // rejection semantics the sweep generator shares.
        let (points, capTriangles) = try conditionedProfile(profile)

        // Center the mesh: profile XY bbox center, and depth centered on z (±depth/2).
        let (minXY, maxXY) = profileBounds(points)
        let centerX = (minXY.x + maxXY.x) * 0.5
        let centerY = (minXY.y + maxXY.y) * 0.5
        let extentX = max(maxXY.x - minXY.x, 1e-6)
        let extentY = max(maxXY.y - minXY.y, 1e-6)
        let halfDepth = depth * 0.5

        let centered = points.map { Vector2($0.x - centerX, $0.y - centerY) }

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        let n = centered.count
        // Sides: 4 verts per segment. Caps: n verts each. Reserve generously.
        vertices.reserveCapacity(n * 4 + n * 2)
        indices.reserveCapacity(n * 6 + capTriangles.count * 2)

        // MARK: Sides (hard-edged per segment)
        // Perimeter distance for the side u coordinate.
        var perimeter: Float = 0
        for i in 0..<n {
            perimeter += (centered[(i + 1) % n] - centered[i]).length()
        }
        let perimeterOrOne = perimeter > 0 ? perimeter : 1

        var runningDistance: Float = 0
        for i in 0..<n {
            let a = centered[i]
            let b = centered[(i + 1) % n]
            let edge = b - a
            let edgeLength = edge.length()
            // The CCW profile's outward normal points to the right of the edge direction (in XY):
            // for edge (dx, dy), outward = (dy, -dx). This faces away from the interior.
            let outward2D = Vector2(edge.y, -edge.x).normalized()
            let normal = Vector3(outward2D.x, outward2D.y, 0)

            let u0 = runningDistance / perimeterOrOne
            let u1 = (runningDistance + edgeLength) / perimeterOrOne
            runningDistance += edgeLength

            // Front (+Z) at v spanning the depth, back (-Z). Two triangles, CCW toward `outward`.
            let base = UInt32(vertices.count)
            // 0: a front, 1: b front, 2: b back, 3: a back
            vertices.append(Vertex(position: Vector3(a.x, a.y,  halfDepth), color: color, normal: normal, uv: Vector2(u0, 1), uv1: Vector2(u0, 1)))
            vertices.append(Vertex(position: Vector3(b.x, b.y,  halfDepth), color: color, normal: normal, uv: Vector2(u1, 1), uv1: Vector2(u1, 1)))
            vertices.append(Vertex(position: Vector3(b.x, b.y, -halfDepth), color: color, normal: normal, uv: Vector2(u1, 0), uv1: Vector2(u1, 0)))
            vertices.append(Vertex(position: Vector3(a.x, a.y, -halfDepth), color: color, normal: normal, uv: Vector2(u0, 0), uv1: Vector2(u0, 0)))
            // Wound so the triangle normal aligns with `outward` (verified by PrimitiveWindingTests).
            indices.append(contentsOf: [base, base + 2, base + 1, base, base + 3, base + 2])
        }

        // MARK: Caps
        // Front cap (+Z), normal +Z. CCW profile viewed from +Z is already front-facing.
        let frontBase = UInt32(vertices.count)
        for p in centered {
            let u = (p.x - (minXY.x - centerX)) / extentX
            let v = (p.y - (minXY.y - centerY)) / extentY
            vertices.append(Vertex(position: Vector3(p.x, p.y, halfDepth), color: color, normal: Vector3(0, 0, 1), uv: Vector2(u, v), uv1: Vector2(u, v)))
        }
        for tri in capTriangles {
            // CCW (a,b,c) in XY → seen from +Z this winds CCW → front-facing at +Z.
            indices.append(contentsOf: [frontBase + UInt32(tri.0), frontBase + UInt32(tri.1), frontBase + UInt32(tri.2)])
        }

        // Back cap (-Z), normal -Z. Reverse winding so it faces -Z.
        let backBase = UInt32(vertices.count)
        for p in centered {
            let u = (p.x - (minXY.x - centerX)) / extentX
            let v = (p.y - (minXY.y - centerY)) / extentY
            // Mirror u so the back cap texture is not flipped-through.
            vertices.append(Vertex(position: Vector3(p.x, p.y, -halfDepth), color: color, normal: Vector3(0, 0, -1), uv: Vector2(1 - u, v), uv1: Vector2(1 - u, v)))
        }
        for tri in capTriangles {
            indices.append(contentsOf: [backBase + UInt32(tri.2), backBase + UInt32(tri.1), backBase + UInt32(tri.0)])
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// Validates and conditions a 2D cross-section polygon shared by ``extrude(profile:depth:color:)``
    /// and ``sweep(profile:path:color:smoothness:)``: rejects too-few / non-finite / degenerate /
    /// self-intersecting profiles with the same ``ExtrudeError`` cases, normalizes winding to CCW, and
    /// ear-clips the caps once.
    ///
    /// - Returns: The deduped, CCW-normalized profile points and the shared cap triangulation
    ///   (index triples into those points).
    /// - Throws: ``ExtrudeError`` — identical rejection semantics for both generators.
    static func conditionedProfile(
        _ profile: [Vector2]
    ) throws -> (points: [Vector2], capTriangles: [(Int, Int, Int)]) {
        guard profile.count >= 3 else { throw ExtrudeError.tooFewPoints(profile.count) }
        for (index, point) in profile.enumerated() where !(point.x.isFinite && point.y.isFinite) {
            throw ExtrudeError.nonFinitePoint(index)
        }

        var points = dedupedProfile(profile)
        guard points.count >= 3 else { throw ExtrudeError.degenerate }

        let signedArea = polygonSignedArea(points)
        guard abs(signedArea) > 1e-8 else { throw ExtrudeError.degenerate }
        if signedArea < 0 { points.reverse() }

        let capTriangles = try earClip(points)
        return (points, capTriangles)
    }

    // MARK: - Profile helpers

    /// Drops consecutive duplicate points (within an epsilon) and a duplicate closing point.
    ///
    /// - Note: `internal` (not `private`) so ``sweep(profile:path:color:smoothness:)`` reuses the exact
    ///   same profile conditioning as ``extrude(profile:depth:color:)`` rather than duplicating it.
    static func dedupedProfile(_ profile: [Vector2]) -> [Vector2] {
        var result: [Vector2] = []
        result.reserveCapacity(profile.count)
        for point in profile {
            if let last = result.last, (point - last).length() < 1e-7 { continue }
            result.append(point)
        }
        // If the polygon repeats its first point at the end, drop it.
        if result.count >= 2, let first = result.first, let last = result.last,
           (first - last).length() < 1e-7 {
            result.removeLast()
        }
        return result
    }

    /// Twice the signed area of the polygon (positive when CCW in a Y-up XY plane).
    /// `internal` so ``sweep(profile:path:color:smoothness:)`` reuses the same winding test.
    static func polygonSignedArea(_ points: [Vector2]) -> Float {
        var sum: Float = 0
        let n = points.count
        for i in 0..<n {
            let a = points[i]
            let b = points[(i + 1) % n]
            sum += a.x * b.y - b.x * a.y
        }
        return sum * 0.5
    }

    /// `internal` so the sweep generator reuses the same profile bounds computation.
    static func profileBounds(_ points: [Vector2]) -> (min: Vector2, max: Vector2) {
        var minX = points[0].x, minY = points[0].y
        var maxX = points[0].x, maxY = points[0].y
        for p in points {
            minX = Swift.min(minX, p.x); minY = Swift.min(minY, p.y)
            maxX = Swift.max(maxX, p.x); maxY = Swift.max(maxY, p.y)
        }
        return (Vector2(minX, minY), Vector2(maxX, maxY))
    }

    // MARK: - Ear clipping

    /// Triangulates a simple, CCW polygon by ear clipping. Returns index triples into `points`.
    ///
    /// Robust to concave polygons; throws ``ExtrudeError/selfIntersecting`` if no ear can be found
    /// (the classic symptom of a non-simple / self-intersecting polygon).
    /// `internal` so the sweep generator triangulates its end caps with the same routine.
    static func earClip(_ points: [Vector2]) throws -> [(Int, Int, Int)] {
        let n = points.count
        if n == 3 { return [(0, 1, 2)] }

        var remaining = Array(0..<n)
        var triangles: [(Int, Int, Int)] = []
        triangles.reserveCapacity(n - 2)

        var guardCounter = 0
        let guardLimit = n * n + 1

        while remaining.count > 3 {
            guardCounter += 1
            if guardCounter > guardLimit { throw ExtrudeError.selfIntersecting }

            var earFound = false
            let count = remaining.count
            for i in 0..<count {
                let iPrev = remaining[(i + count - 1) % count]
                let iCurr = remaining[i]
                let iNext = remaining[(i + 1) % count]
                let a = points[iPrev]
                let b = points[iCurr]
                let c = points[iNext]

                // Convex vertex? (left turn for CCW polygon)
                if cross2(b - a, c - b) <= 0 { continue }

                // No other remaining vertex inside triangle (a, b, c)?
                var isEar = true
                for j in remaining where j != iPrev && j != iCurr && j != iNext {
                    if pointInTriangle(points[j], a, b, c) {
                        isEar = false
                        break
                    }
                }
                if !isEar { continue }

                triangles.append((iPrev, iCurr, iNext))
                remaining.remove(at: i)
                earFound = true
                break
            }
            if !earFound { throw ExtrudeError.selfIntersecting }
        }
        // Final triangle.
        triangles.append((remaining[0], remaining[1], remaining[2]))
        return triangles
    }

    /// 2D cross product (z-component of the 3D cross of the lifted vectors).
    @inline(__always)
    private static func cross2(_ a: Vector2, _ b: Vector2) -> Float {
        a.x * b.y - a.y * b.x
    }

    /// Point-in-triangle test using barycentric sign checks (inclusive of edges is fine; we exclude
    /// the triangle's own vertices before calling this).
    private static func pointInTriangle(_ p: Vector2, _ a: Vector2, _ b: Vector2, _ c: Vector2) -> Bool {
        let d1 = cross2(b - a, p - a)
        let d2 = cross2(c - b, p - b)
        let d3 = cross2(a - c, p - c)
        let hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0)
        let hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0)
        // Inside (or on edge) when all cross products share a sign.
        return !(hasNeg && hasPos)
    }
}
