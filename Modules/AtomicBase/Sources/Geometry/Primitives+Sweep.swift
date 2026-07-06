//
//  Primitives+Sweep.swift
//  AtomicBase
//
//  Created by Artem Shuba on 06/07/2026.
//

import Foundation

extension Primitives {
    /// Errors thrown by ``sweep(profile:path:color:smoothness:)`` for input that cannot produce a
    /// valid swept mesh.
    ///
    /// Profile-shape failures (too-few / non-finite / degenerate / self-intersecting profile) are
    /// reported through ``ExtrudeError`` — the sweep generator reuses the extrude profile validation
    /// verbatim, so a caller catches profile problems the same way for both primitives.
    public enum SweepError: Error, Equatable, CustomStringConvertible {
        /// The path has fewer than 2 points (not a polyline).
        case tooFewPathPoints(Int)
        /// A path point is non-finite (NaN/inf).
        case nonFinitePathPoint(Int)
        /// The path has zero total length (all points coincide within an epsilon).
        case zeroLengthPath
        /// A joint's turn is too sharp for a stable miter: the tangent nearly reverses (approaches a
        /// 180° hairpin), which would blow the miter length up without bound. The associated value is
        /// the offending sampled-centerline index.
        case miterBlowup(Int)

        public var description: String {
            switch self {
            case let .tooFewPathPoints(count):
                return "Path needs at least 2 points; got \(count)."
            case let .nonFinitePathPoint(index):
                return "Path point \(index) is not finite (NaN/inf)."
            case .zeroLengthPath:
                return "Path has zero length (all points coincide)."
            case let .miterBlowup(index):
                return "Path reverses on itself near sample \(index) (near-180° hairpin); "
                    + "miter length exceeds the clamp. Split the path or soften the turn."
            }
        }
    }

    /// Sweeps a 2D polygon *profile* along a ground *path*, producing a road/curb/fence/path ribbon.
    ///
    /// ## Convention (quote this verbatim in tooling/prompts)
    /// - **Profile:** a polygon in the local **cross-section plane**, `[x, y]` with x running *across*
    ///   the path (left↔right) and y running **up** (+Y world). Same rules as ``extrude(profile:depth:color:)``:
    ///   simple (non-self-intersecting), any winding (normalized to CCW internally), ear-clipped end caps.
    /// - **Path:** `>= 2` points on the **ground plane**, each `[x, z]` in **world meters**
    ///   (x east, z south under the renderer's convention); the sweep places the profile perpendicular
    ///   to the path with profile-X in the ground plane and profile-Y straight up.
    /// - The path is smoothed with a **Catmull-Rom** spline *through* every input point (open path — the
    ///   endpoints are not joined), then tessellated (see `smoothness`). The profile follows the path
    ///   tangent with **no roll** (roads stay flat; banking is not a v1 feature).
    ///
    /// ## Centering — deliberately different from ``extrude``
    /// Unlike every other `Primitives.*` generator (which centers the mesh on its local origin), a
    /// swept road's points are **world-meaningful**: the AI authors the centerline in world space and
    /// places the node at the origin. So this mesh is **not recentered** — vertex positions stay exactly
    /// as authored, and the mesh's local origin *is* the path's coordinate origin. `bounds` is computed
    /// normally from those positions. Do not treat the node position as the object's center for a swept
    /// mesh.
    ///
    /// ## Frame & mitered joints
    /// The sweep frame at each centerline sample is: **forward** = the path tangent (projected onto the
    /// ground plane, y = 0); **up** = +Y (fixed, no roll); **right** = up × forward (in the ground
    /// plane). Profile-X maps onto *right*, profile-Y onto *up*. At interior samples the cross-section is
    /// placed on the **angle bisector** of the incoming/outgoing segments (a mitered joint), and the
    /// offsets are scaled by `1 / cos(halfAngle)` so the ribbon keeps constant width through turns.
    /// The miter scale is clamped: past `miterLimit` (≈ a 155° turn) the join would spike, and a
    /// near-180° reversal throws ``SweepError/miterBlowup(_:)`` rather than emitting a self-crossing
    /// spike. Centripetal Catmull-Rom (see below) makes such reversals rare on well-formed paths.
    ///
    /// ## Geometry
    /// - **Sides** (profile edges swept along the path) are **hard-edged across profile corners** (each
    ///   profile edge is its own strip with its own normal) but **smooth ALONG the path** (consecutive
    ///   samples share vertices, so the ribbon does not facet down its length).
    /// - **Caps** at both path ends are ear-clipped and flat-shaded, facing along ∓ the end tangent.
    /// - **UVs:** `u` = profile perimeter distance (so a cross-section texture wraps the section), `v` =
    ///   path arclength in meters (so a road texture **tiles along the length**). `uv1` mirrors `uv0`.
    ///
    /// ## Catmull-Rom parameterization & tessellation
    /// The centerline uses **centripetal** Catmull-Rom (α = 0.5). Centripetal parameterization is the
    /// standard defence against the cusps and self-intersections uniform Catmull-Rom produces when
    /// control points bunch up or turn sharply — the right default for author-drawn road points.
    /// Endpoints are handled by reflecting a phantom point so the spline still passes through the first
    /// and last input point. Each spline span is tessellated at a fixed **segments per meter** given by
    /// `smoothness` (default 2 seg/m), clamped to `[1, 64]` segments per span so counts stay sane for
    /// both very short and very long spans.
    ///
    /// - Parameters:
    ///   - profile: The 2D cross-section polygon (`>= 3` points), simple, in the section's XY plane.
    ///   - path: The ground centerline (`>= 2` points), each `[x, z]` in world meters.
    ///   - color: Per-vertex color for the whole mesh.
    ///   - smoothness: Centerline tessellation density in **segments per meter** (default `2`, clamped
    ///     to `> 0`). Higher = smoother curves at more triangles.
    /// - Returns: A closed swept ribbon ``Mesh`` in world-space positions (not recentered).
    /// - Throws: ``SweepError`` for fewer than 2 path points, a non-finite path point, a zero-length
    ///   path, or a near-180° hairpin beyond the miter clamp; ``ExtrudeError`` for profile failures
    ///   (reused verbatim from ``extrude(profile:depth:color:)``).
    public static func sweep(
        profile: [Vector2],
        path: [Vector2],
        color: Vector3 = Vector3(0.72, 0.78, 0.86),
        smoothness: Float = 2
    ) throws -> Mesh {
        // Validate + condition the cross-section with the same rules (and errors) as `extrude`.
        let (profilePoints, capTriangles) = try conditionedProfile(profile)

        // MARK: Validate the path
        guard path.count >= 2 else { throw SweepError.tooFewPathPoints(path.count) }
        for (index, point) in path.enumerated() where !(point.x.isFinite && point.y.isFinite) {
            throw SweepError.nonFinitePathPoint(index)
        }
        let controlPoints = dedupedPath(path)
        guard controlPoints.count >= 2 else { throw SweepError.zeroLengthPath }

        // MARK: Sample the centripetal Catmull-Rom centerline
        let segmentsPerMeter = smoothness.isFinite && smoothness > 0 ? smoothness : 2
        let centerline = sampleCatmullRom(controlPoints, segmentsPerMeter: segmentsPerMeter)
        guard centerline.count >= 2 else { throw SweepError.zeroLengthPath }

        // MARK: Build per-sample frames (right/up) with mitered, width-preserving joints
        let frames = try buildFrames(centerline)

        // Cumulative arclength along the sampled centerline drives the v texture coordinate.
        var arclength = [Float](repeating: 0, count: frames.count)
        for i in 1..<frames.count {
            arclength[i] = arclength[i - 1] + (frames[i].origin - frames[i - 1].origin).length()
        }
        guard let totalLength = arclength.last, totalLength > 1e-6 else { throw SweepError.zeroLengthPath }

        // MARK: Profile perimeter (u coordinate)
        let n = profilePoints.count
        var perimeter: Float = 0
        for i in 0..<n {
            perimeter += (profilePoints[(i + 1) % n] - profilePoints[i]).length()
        }
        let perimeterOrOne = perimeter > 0 ? perimeter : 1

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        let sampleCount = frames.count
        // Sides: each profile edge is its own strip → 2 verts per sample per edge.
        // Caps: n verts each end.
        vertices.reserveCapacity(n * 2 * sampleCount + n * 2)
        indices.reserveCapacity(n * (sampleCount - 1) * 6 + capTriangles.count * 2)

        // MARK: Sides — hard-edged per profile edge, smooth along the path.
        // For each profile edge (a, b), a strip runs down the path; two adjacent samples form a quad.
        var runningU: Float = 0
        for edge in 0..<n {
            let a2 = profilePoints[edge]
            let b2 = profilePoints[(edge + 1) % n]
            let edgeLength = (b2 - a2).length()
            let uA = runningU / perimeterOrOne
            let uB = (runningU + edgeLength) / perimeterOrOne
            runningU += edgeLength

            // Outward direction of this profile edge in the cross-section plane. For a CCW profile the
            // outward normal is to the right of the edge direction: (dy, -dx).
            let edge2 = b2 - a2
            let outward2D = Vector2(edge2.y, -edge2.x).normalized()

            let stripBase = UInt32(vertices.count)
            for (s, frame) in frames.enumerated() {
                let v = arclength[s] / totalLength
                // World normal: profile-X onto right, profile-Y onto up (no roll).
                let normal = (frame.right * outward2D.x + frame.up * outward2D.y).normalized()
                let posA = frame.point(a2)
                let posB = frame.point(b2)
                vertices.append(Vertex(position: posA, color: color, normal: normal,
                                       uv: Vector2(uA, v), uv1: Vector2(uA, v)))
                vertices.append(Vertex(position: posB, color: color, normal: normal,
                                       uv: Vector2(uB, v), uv1: Vector2(uB, v)))
            }
            // Stitch quads between consecutive samples. Layout per sample: [a, b].
            for s in 0..<(sampleCount - 1) {
                let i0 = stripBase + UInt32(s * 2)       // a at s
                let i1 = stripBase + UInt32(s * 2 + 1)   // b at s
                let i2 = stripBase + UInt32((s + 1) * 2)     // a at s+1
                let i3 = stripBase + UInt32((s + 1) * 2 + 1) // b at s+1
                // Wound so the face normal aligns with `outward` (verified by PrimitiveWindingTests).
                indices.append(contentsOf: [i0, i3, i2, i0, i1, i3])
            }
        }

        // MARK: Caps at both ends.
        let (minXY, maxXY) = Primitives.profileBounds(profilePoints)
        let extentX = max(maxXY.x - minXY.x, 1e-6)
        let extentY = max(maxXY.y - minXY.y, 1e-6)

        // Start cap: faces backward (−forward). Profile viewed from behind winds CW → reverse.
        let startFrame = frames[0]
        let startNormal = (-startFrame.forward).normalized()
        let startBase = UInt32(vertices.count)
        for p in profilePoints {
            let u = (p.x - minXY.x) / extentX
            let vv = (p.y - minXY.y) / extentY
            vertices.append(Vertex(position: startFrame.point(p), color: color, normal: startNormal,
                                   uv: Vector2(u, vv), uv1: Vector2(u, vv)))
        }
        for tri in capTriangles {
            indices.append(contentsOf: [startBase + UInt32(tri.2), startBase + UInt32(tri.1), startBase + UInt32(tri.0)])
        }

        // End cap: faces forward (+forward). CCW profile viewed from the front is already front-facing.
        let endFrame = frames[sampleCount - 1]
        let endNormal = endFrame.forward.normalized()
        let endBase = UInt32(vertices.count)
        for p in profilePoints {
            let u = (p.x - minXY.x) / extentX
            let vv = (p.y - minXY.y) / extentY
            // Mirror u so the end cap texture is not flipped-through (matches extrude's back cap).
            vertices.append(Vertex(position: endFrame.point(p), color: color, normal: endNormal,
                                   uv: Vector2(1 - u, vv), uv1: Vector2(1 - u, vv)))
        }
        for tri in capTriangles {
            indices.append(contentsOf: [endBase + UInt32(tri.0), endBase + UInt32(tri.1), endBase + UInt32(tri.2)])
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    // MARK: - Sweep frame

    /// A cross-section placement along the path: an origin on the centerline plus an orthonormal-ish
    /// `right`/`up`/`forward` basis. `right` may be miter-scaled (non-unit) so the ribbon keeps
    /// constant *ground-plane* width through turns; `up` stays unit +Y (a horizontal turn must not
    /// stretch the road's height — there is no roll); `forward` stays unit for cap normals.
    private struct SweepFrame {
        var origin: Vector3
        var right: Vector3   // profile-X axis (in ground plane), miter-scaled through joints
        var up: Vector3      // profile-Y axis, always unit +Y (no roll, no vertical miter stretch)
        var forward: Vector3 // unit path tangent (ground plane)

        /// World position of a profile point `[x, y]` placed in this frame.
        @inline(__always)
        func point(_ p: Vector2) -> Vector3 {
            origin + right * p.x + up * p.y
        }
    }

    /// Miter scale clamp. `1 / cos(halfAngle)` grows without bound as a joint approaches a 180° reversal;
    /// we cap it at `miterLimit`. Beyond the corresponding angle we throw rather than emit a spike.
    /// `1 / cos(halfAngle) = miterLimit` at `halfAngle ≈ 78°`, i.e. a full turn of ≈ 156°.
    private static let miterLimit: Float = 5

    /// Builds a sweep frame per centerline sample.
    ///
    /// `up` is fixed to +Y (no roll). `forward` is the ground-plane tangent. At interior samples the
    /// frame is mitered onto the bisector of the two adjacent tangents and its `right` is scaled by
    /// `1 / cos(halfAngle)` so the swept *width* is preserved through the turn (`up`/height is not
    /// scaled — a horizontal turn does not stretch the road vertically). A near-180° reversal
    /// (bisector collapses) or a miter scale past ``miterLimit`` throws ``SweepError/miterBlowup(_:)``.
    private static func buildFrames(_ centerline: [Vector3]) throws -> [SweepFrame] {
        let count = centerline.count
        // Per-segment unit tangents (count - 1 of them).
        var segmentTangents: [Vector3] = []
        segmentTangents.reserveCapacity(count - 1)
        for i in 0..<(count - 1) {
            segmentTangents.append((centerline[i + 1] - centerline[i]).normalized())
        }

        let up = Vector3(0, 1, 0)
        var frames: [SweepFrame] = []
        frames.reserveCapacity(count)

        for i in 0..<count {
            // Incoming / outgoing tangents at this sample (endpoints reuse their single segment).
            let tIn = i > 0 ? segmentTangents[i - 1] : segmentTangents[0]
            let tOut = i < count - 1 ? segmentTangents[i] : segmentTangents[count - 2]

            // Miter forward = normalized sum of the two tangents (angle bisector direction).
            let sum = tIn + tOut
            let sumLen = sum.length()
            let forward: Vector3
            let miterScale: Float
            if sumLen < 1e-4 {
                // Tangents nearly cancel → ~180° reversal at this sample.
                throw SweepError.miterBlowup(i)
            } else {
                forward = sum / sumLen
                // right (unit) = up × forward, in the ground plane (forward has y ≈ 0).
                // The width-preserving miter scale is 1 / cos(halfAngle) where halfAngle is between
                // the segment tangent and the bisector: cos(halfAngle) = dot(tOut, forward).
                let cosHalf = max(Vector3.dot(tOut, forward), 1e-4)
                miterScale = 1 / cosHalf
                if miterScale > miterLimit { throw SweepError.miterBlowup(i) }
            }
            let right = Vector3.cross(up, forward).normalized()

            frames.append(SweepFrame(
                origin: centerline[i],
                right: right * miterScale, // widen ground-plane offset through the turn
                up: up,                    // height is unchanged by a horizontal turn (no roll)
                forward: forward
            ))
        }
        return frames
    }

    // MARK: - Path conditioning & Catmull-Rom

    /// Drops consecutive duplicate 2D path points (within an epsilon). Unlike a closed profile, an open
    /// path never drops its closing point.
    private static func dedupedPath(_ path: [Vector2]) -> [Vector2] {
        var result: [Vector2] = []
        result.reserveCapacity(path.count)
        for point in path {
            if let last = result.last, (point - last).length() < 1e-6 { continue }
            result.append(point)
        }
        return result
    }

    /// Samples an open **centripetal** Catmull-Rom spline through `controlPoints` (each `[x, z]`),
    /// lifting to world space on the ground plane (`y = 0`). Endpoints are handled by reflecting a
    /// phantom control point so the curve still passes through the first and last point.
    ///
    /// Each span is tessellated at `segmentsPerMeter` (by the chord length of that span), clamped to
    /// `[1, 64]` segments so both tiny and huge spans keep sane counts. Two control points degenerate
    /// to a straight line (1 span), which reproduces an extrude-equivalent straight ribbon.
    private static func sampleCatmullRom(_ controlPoints: [Vector2], segmentsPerMeter: Float) -> [Vector3] {
        let count = controlPoints.count
        // Lift ground points to world (x, 0, z).
        func lift(_ p: Vector2) -> Vector3 { Vector3(p.x, 0, p.y) }

        if count == 2 {
            // Straight line: subdivide by length for a consistent v coordinate density.
            let a = lift(controlPoints[0])
            let b = lift(controlPoints[1])
            let segs = spanSegmentCount((b - a).length(), segmentsPerMeter)
            var out: [Vector3] = []
            out.reserveCapacity(segs + 1)
            for s in 0...segs {
                let t = Float(s) / Float(segs)
                out.append(a + (b - a) * t)
            }
            return out
        }

        var out: [Vector3] = []
        for span in 0..<(count - 1) {
            let p1 = lift(controlPoints[span])
            let p2 = lift(controlPoints[span + 1])
            // Reflect phantom endpoints so the spline passes through the first/last control point.
            let p0 = span > 0 ? lift(controlPoints[span - 1]) : p1 + (p1 - p2)
            let p3 = span < count - 2 ? lift(controlPoints[span + 2]) : p2 + (p2 - p1)

            let segs = spanSegmentCount((p2 - p1).length(), segmentsPerMeter)
            // Append the span start once (avoid duplicating the shared knot between spans).
            if span == 0 { out.append(p1) }
            for s in 1...segs {
                let t = Float(s) / Float(segs)
                out.append(catmullRomCentripetal(p0, p1, p2, p3, t))
            }
        }
        return out
    }

    /// Segment count for one span of chord length `len` at `segmentsPerMeter`, clamped to `[1, 64]`.
    private static func spanSegmentCount(_ len: Float, _ segmentsPerMeter: Float) -> Int {
        let raw = Int((len * segmentsPerMeter).rounded(.up))
        return Swift.min(Swift.max(raw, 1), 64)
    }

    /// One centripetal (α = 0.5) Catmull-Rom sample on the span `[p1, p2]` at local `t ∈ [0, 1]`, with
    /// neighbours `p0`/`p3`. Uses the Barry–Goldman knot construction so cusps/self-loops are avoided.
    private static func catmullRomCentripetal(
        _ p0: Vector3, _ p1: Vector3, _ p2: Vector3, _ p3: Vector3, _ t: Float
    ) -> Vector3 {
        // Centripetal knot spacing: t_{i+1} = t_i + |p_{i+1} - p_i|^{0.5}.
        func knot(_ ti: Float, _ a: Vector3, _ b: Vector3) -> Float {
            let d = (b - a).length()
            // Guard coincident points (would collapse a knot interval → division by zero).
            return ti + Swift.max(d.squareRoot(), 1e-4)
        }
        let t0: Float = 0
        let t1 = knot(t0, p0, p1)
        let t2 = knot(t1, p1, p2)
        let t3 = knot(t2, p2, p3)
        // Map local t ∈ [0,1] onto the [t1, t2] knot interval.
        let tt = t1 + (t2 - t1) * t

        let a1 = p0 * ((t1 - tt) / (t1 - t0)) + p1 * ((tt - t0) / (t1 - t0))
        let a2 = p1 * ((t2 - tt) / (t2 - t1)) + p2 * ((tt - t1) / (t2 - t1))
        let a3 = p2 * ((t3 - tt) / (t3 - t2)) + p3 * ((tt - t2) / (t3 - t2))
        let b1 = a1 * ((t2 - tt) / (t2 - t0)) + a2 * ((tt - t0) / (t2 - t0))
        let b2 = a2 * ((t3 - tt) / (t3 - t1)) + a3 * ((tt - t1) / (t3 - t1))
        return b1 * ((t2 - tt) / (t2 - t1)) + b2 * ((tt - t1) / (t2 - t1))
    }
}
