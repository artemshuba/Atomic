import Foundation

/// Part builders for the parametric-part palette.
///
/// These are ordinary generic geometry functions — the palette, its schemas and its presets live in
/// `Assets/ProceduralPart*.swift` and call into here. Every builder in this file follows the same
/// contract as the rest of ``Primitives``:
///
/// - **Winding** is counter-clockwise front-facing, matching the renderer's
///   `setFrontFacing(.counterClockwise)`; normals point outward and agree with it.
/// - **Origin** is the bounds centre unless a builder documents otherwise, so a part dropped into a
///   scene behaves like the existing primitives (and the editor's rests-on-ground placement, which
///   works off mesh bounds, needs no per-part knowledge).
/// - **UVs** are filled in `0...1` per surface, and `uv1` mirrors `uv0` so parts are
///   lightmap-compatible like ``Primitives/extrude(profile:depth:color:)``.
/// - **Determinism**: identical parameters produce an identical vertex/index buffer — a recipe's
///   contract depends on it.
public extension Primitives {
    /// Default part colour: the same neutral used by ``Primitives/extrude(profile:depth:color:)``, so
    /// a part looks like the rest of the palette before a material is assigned.
    static var partColor: Vector3 { Vector3(0.72, 0.78, 0.86) }

    /// A rectangular box centred on the origin.
    ///
    /// The general form of ``Primitives/cube(size:)``, with one flat colour instead of that function's
    /// per-face debug colours — a beam, a plank and a panel are all this part with different
    /// proportions.
    ///
    /// - Parameters:
    ///   - width: Size along X (`> 0`).
    ///   - height: Size along Y (`> 0`).
    ///   - depth: Size along Z (`> 0`).
    ///   - color: Per-vertex colour.
    static func box(
        width: Float = 1,
        height: Float = 1,
        depth: Float = 1,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        let hx = max(width, .leastNormalMagnitude) * 0.5
        let hy = max(height, .leastNormalMagnitude) * 0.5
        let hz = max(depth, .leastNormalMagnitude) * 0.5

        // Per-face quads (4 verts each) so every face keeps a hard edge and its own UV square.
        let faces: [(normal: Vector3, corners: [Vector3])] = [
            (Vector3(0, 0, 1), [Vector3(-hx, -hy, hz), Vector3(hx, -hy, hz), Vector3(hx, hy, hz), Vector3(-hx, hy, hz)]),
            (Vector3(1, 0, 0), [Vector3(hx, -hy, hz), Vector3(hx, -hy, -hz), Vector3(hx, hy, -hz), Vector3(hx, hy, hz)]),
            (Vector3(0, 0, -1), [Vector3(hx, -hy, -hz), Vector3(-hx, -hy, -hz), Vector3(-hx, hy, -hz), Vector3(hx, hy, -hz)]),
            (Vector3(-1, 0, 0), [Vector3(-hx, -hy, -hz), Vector3(-hx, -hy, hz), Vector3(-hx, hy, hz), Vector3(-hx, hy, -hz)]),
            (Vector3(0, 1, 0), [Vector3(-hx, hy, hz), Vector3(hx, hy, hz), Vector3(hx, hy, -hz), Vector3(-hx, hy, -hz)]),
            (Vector3(0, -1, 0), [Vector3(-hx, -hy, -hz), Vector3(hx, -hy, -hz), Vector3(hx, -hy, hz), Vector3(-hx, -hy, hz)])
        ]

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(faces.count * 4)
        indices.reserveCapacity(faces.count * 6)

        let uvs = [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]
        for face in faces {
            let base = UInt32(vertices.count)
            for (index, corner) in face.corners.enumerated() {
                vertices.append(Vertex(
                    position: corner,
                    color: color,
                    normal: face.normal,
                    uv: uvs[index],
                    uv1: uvs[index]
                ))
            }
            // Corners are listed counter-clockwise seen from outside, so the fan is too.
            indices += [base, base + 1, base + 2, base, base + 2, base + 3]
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A cylinder around the Y axis, centred on the origin.
    ///
    /// - Parameters:
    ///   - radius: Cross-section radius (`> 0`).
    ///   - height: Length along Y (`> 0`).
    ///   - segments: Radial subdivisions (clamped to `3...256`).
    ///   - capped: Whether the ends are closed. An open cylinder is a tube and renders one-sided.
    ///   - color: Per-vertex colour.
    static func cylinder(
        radius: Float = 0.5,
        height: Float = 1,
        segments: Int = 24,
        capped: Bool = true,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        cone(
            bottomRadius: radius,
            topRadius: radius,
            height: height,
            segments: segments,
            capped: capped,
            color: color
        )
    }

    /// A one-sided disk in the XZ plane, centred on the origin with its normal along +Y.
    /// Radius must be positive; subdivisions clamp to 3...256. Rim samples match `cylinder`.
    /// UV0 and UV1 map the circle into the unit square; winding is counter-clockwise from +Y.
    static func disk(radius: Float = 0.5, segments: Int = 24,
                     color: Vector3 = Primitives.partColor) -> Mesh {
        let radius = max(radius, .leastNormalMagnitude)
        let segments = max(3, min(256, segments))
        var vertices = [Vertex(position: .zero, color: color, normal: Vector3(0, 1, 0),
                               uv: Vector2(0.5, 0.5), uv1: Vector2(0.5, 0.5))]
        var indices: [UInt32] = []
        for index in 0..<segments {
            let angle = Float(index) / Float(segments) * 2 * .pi
            let x = cos(angle), z = sin(angle)
            let uv = Vector2(0.5 + x * 0.5, 0.5 + z * 0.5)
            vertices.append(Vertex(position: Vector3(radius * x, 0, radius * z), color: color,
                                   normal: Vector3(0, 1, 0), uv: uv, uv1: uv))
            indices += [0, UInt32((index + 1) % segments + 1), UInt32(index + 1)]
        }
        return Mesh(vertices: vertices, indices: indices)
    }

    /// A cone or truncated cone (frustum) around the Y axis, centred on the origin.
    ///
    /// A zero `topRadius` gives a plain cone; equal radii give a cylinder — which is exactly how
    /// ``Primitives/cylinder(radius:height:segments:capped:color:)`` is implemented.
    ///
    /// - Parameters:
    ///   - bottomRadius: Radius at `-Y` (`>= 0`).
    ///   - topRadius: Radius at `+Y` (`>= 0`). Both may not be zero.
    ///   - height: Length along Y (`> 0`).
    ///   - segments: Radial subdivisions (clamped to `3...256`).
    ///   - capped: Whether the non-degenerate ends are closed.
    ///   - color: Per-vertex colour.
    static func cone(
        bottomRadius: Float = 0.5,
        topRadius: Float = 0,
        height: Float = 1,
        segments: Int = 24,
        capped: Bool = true,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        let bottom = max(bottomRadius, 0)
        let top = max(topRadius, 0)
        let halfHeight = max(height, .leastNormalMagnitude) * 0.5

        var profile: [Vector2] = []
        // The profile is walked bottom-to-top with the solid on its left, which is what makes the
        // revolved normals point outward (see `revolve(profile:...)`).
        if capped && bottom > 0 { profile.append(Vector2(0, -halfHeight)) }
        profile.append(Vector2(bottom, -halfHeight))
        profile.append(Vector2(top, halfHeight))
        if capped && top > 0 { profile.append(Vector2(0, halfHeight)) }

        return revolve(profile: profile, segments: segments, color: color)
    }

    /// A triangular prism (ramp): a `width × depth` base rising to a ridge along its `-Z` edge.
    ///
    /// Centred on its bounds, so it behaves like every other part when placed. Rotate it to get a
    /// roof pitch, a buttress or a wedge-shaped brace.
    ///
    /// - Parameters:
    ///   - width: Size along X — the ridge direction (`> 0`).
    ///   - height: Size along Y at the tall edge (`> 0`).
    ///   - depth: Size along Z, from the tall edge to the thin edge (`> 0`).
    ///   - color: Per-vertex colour.
    static func wedge(
        width: Float = 1,
        height: Float = 1,
        depth: Float = 1,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        let hx = max(width, .leastNormalMagnitude) * 0.5
        let hy = max(height, .leastNormalMagnitude) * 0.5
        let hz = max(depth, .leastNormalMagnitude) * 0.5

        // Cross-section in ZY: tall at -Z, zero at +Z.
        let a = Vector3(-hx, -hy, -hz)  // bottom back left
        let b = Vector3(hx, -hy, -hz)   // bottom back right
        let c = Vector3(hx, -hy, hz)    // bottom front right
        let d = Vector3(-hx, -hy, hz)   // bottom front left
        let e = Vector3(-hx, hy, -hz)   // top back left
        let f = Vector3(hx, hy, -hz)    // top back right

        let slopeNormal = Vector3(0, hz * 2, hy * 2).normalized()

        var vertices: [Vertex] = []
        var indices: [UInt32] = []

        func addQuad(_ p0: Vector3, _ p1: Vector3, _ p2: Vector3, _ p3: Vector3, normal: Vector3) {
            let base = UInt32(vertices.count)
            let uvs = [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]
            for (index, position) in [p0, p1, p2, p3].enumerated() {
                vertices.append(Vertex(position: position, color: color, normal: normal, uv: uvs[index], uv1: uvs[index]))
            }
            indices += [base, base + 1, base + 2, base, base + 2, base + 3]
        }

        func addTriangle(_ p0: Vector3, _ p1: Vector3, _ p2: Vector3, normal: Vector3) {
            let base = UInt32(vertices.count)
            let uvs = [Vector2(0, 0), Vector2(1, 0), Vector2(0.5, 1)]
            for (index, position) in [p0, p1, p2].enumerated() {
                vertices.append(Vertex(position: position, color: color, normal: normal, uv: uvs[index], uv1: uvs[index]))
            }
            indices += [base, base + 1, base + 2]
        }

        // Each face lists its corners counter-clockwise *seen from outside*, which is what makes the
        // emitted triangles front-facing under the renderer's CCW convention.
        addQuad(a, b, c, d, normal: Vector3(0, -1, 0))          // base
        addQuad(a, e, f, b, normal: Vector3(0, 0, -1))          // tall back face
        addQuad(d, c, f, e, normal: slopeNormal)                // slope
        addTriangle(a, d, e, normal: Vector3(-1, 0, 0))         // left side
        addTriangle(b, f, c, normal: Vector3(1, 0, 0))          // right side

        return Mesh(vertices: vertices, indices: indices)
    }

    /// An arc of a torus swept around the Y axis, starting at `+X` and turning toward `+Z`.
    ///
    /// A full turn (`angle` = 2π) is a closed ring; a partial arc is capped flat at both ends, so it
    /// reads as a solid piece rather than an open tube. This is the round-arch / hoop / handle part.
    ///
    /// - Parameters:
    ///   - majorRadius: Distance from the Y axis to the tube centre (`> 0`).
    ///   - minorRadius: Tube radius (`> 0`, and less than `majorRadius` for a non-self-intersecting
    ///     ring).
    ///   - angle: Swept angle in radians (clamped to `(0, 2π]`).
    ///   - majorSegments: Subdivisions along the arc for a full turn (clamped to `3...512`; a partial
    ///     arc uses a proportional share, at least 2).
    ///   - minorSegments: Subdivisions around the tube (clamped to `3...256`).
    ///   - color: Per-vertex colour.
    static func torusArc(
        majorRadius: Float = 0.5,
        minorRadius: Float = 0.125,
        angle: Float = .pi,
        majorSegments: Int = 32,
        minorSegments: Int = 12,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        let major = max(majorRadius, .leastNormalMagnitude)
        let minor = max(minorRadius, .leastNormalMagnitude)
        let sweep = min(max(angle, 1e-4), 2 * .pi)
        let isClosed = sweep >= 2 * .pi - 1e-5
        let ringSegments = min(max(minorSegments, 3), 256)
        let fullTurnSegments = min(max(majorSegments, 3), 512)
        let arcSegments = isClosed
            ? fullTurnSegments
            : max(2, Int((Float(fullTurnSegments) * sweep / (2 * .pi)).rounded()))

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity((arcSegments + 1) * (ringSegments + 1))
        indices.reserveCapacity(arcSegments * ringSegments * 6)

        for ring in 0...ringSegments {
            let v = Float(ring) / Float(ringSegments)
            let phi = v * 2 * .pi
            let cosPhi = cos(phi)
            let sinPhi = sin(phi)
            for step in 0...arcSegments {
                let u = Float(step) / Float(arcSegments)
                let theta = u * sweep
                let cosTheta = cos(theta)
                let sinTheta = sin(theta)
                let normal = Vector3(cosPhi * cosTheta, sinPhi, cosPhi * sinTheta)
                let radius = major + minor * cosPhi
                vertices.append(Vertex(
                    position: Vector3(radius * cosTheta, minor * sinPhi, radius * sinTheta),
                    color: color,
                    normal: normal,
                    uv: Vector2(u, v),
                    uv1: Vector2(u, v)
                ))
            }
        }

        let stride = arcSegments + 1
        for ring in 0..<ringSegments {
            for step in 0..<arcSegments {
                let a = UInt32(ring * stride + step)
                let b = UInt32(ring * stride + step + 1)
                let c = UInt32((ring + 1) * stride + step)
                let d = UInt32((ring + 1) * stride + step + 1)
                indices += [a, c, b, b, c, d]
            }
        }

        if !isClosed {
            appendArcCap(
                into: &vertices,
                indices: &indices,
                theta: 0,
                major: major,
                minor: minor,
                ringSegments: ringSegments,
                facingForward: false,
                color: color
            )
            appendArcCap(
                into: &vertices,
                indices: &indices,
                theta: sweep,
                major: major,
                minor: minor,
                ringSegments: ringSegments,
                facingForward: true,
                color: color
            )
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A surface of revolution: `profile` (x = radius from the Y axis, y = height) turned around Y.
    ///
    /// The general part behind cylinders, cones, columns, bowls and balusters — the profile is what
    /// the author edits. Unlike the other builders this one keeps the profile's own coordinates
    /// (**no recentring**), because the profile *is* the shape's description: a profile authored from
    /// `y = 0` upward stands on the origin, which is what makes a column sit on the floor.
    ///
    /// Normals are smoothed along the profile where consecutive segments meet at a shallow angle and
    /// left hard where they meet at a sharp one, so a curved profile shades round while a corner
    /// stays a corner.
    ///
    /// - Parameters:
    ///   - profile: Points as `(radius, height)`, ordered bottom to top, `>= 2` points, radius `>= 0`.
    ///     Order matters: walking the profile in order must keep the solid on the left, which the
    ///     bottom-to-top convention does.
    ///   - segments: Radial subdivisions (clamped to `3...256`).
    ///   - color: Per-vertex colour.
    /// - Returns: An empty mesh when fewer than two usable points remain after deduplication —
    ///   a degenerate profile is not an error a generator should throw over.
    static func lathe(
        profile: [Vector2],
        segments: Int = 24,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        revolve(profile: profile, segments: segments, color: color)
    }

    /// A rectangular sheet sagging under its own weight between its `±X` edges — a catenary in
    /// section, extruded along Z.
    ///
    /// Pure math, no simulation: awnings, hammocks, draped cloth and slack cables read as *hanging*
    /// rather than *modelled*, which is the point. The edges stay at `y = 0` and the centre drops by
    /// `sag`; the mesh is not recentred vertically, so the part hangs from the plane it is placed on.
    ///
    /// - Parameters:
    ///   - width: Span along X between the two supported edges (`> 0`).
    ///   - depth: Size along Z (`> 0`).
    ///   - sag: How far the centre drops below the edges (`>= 0`).
    ///   - tension: Curve shape (clamped to `0.05...8`). Low values are a shallow parabola-like
    ///     droop; high values pull the curve into a taut V.
    ///   - segments: Subdivisions across the span (clamped to `1...256`). The Z direction needs no
    ///     subdivision — the surface is straight along it.
    ///   - color: Per-vertex colour.
    static func catenarySheet(
        width: Float = 1,
        depth: Float = 1,
        sag: Float = 0.25,
        tension: Float = 2,
        segments: Int = 24,
        color: Vector3 = Primitives.partColor
    ) -> Mesh {
        let halfWidth = max(width, .leastNormalMagnitude) * 0.5
        let halfDepth = max(depth, .leastNormalMagnitude) * 0.5
        let drop = max(sag, 0)
        let shape = min(max(tension, 0.05), 8)
        let columns = min(max(segments, 1), 256)
        // cosh(shape) - 1 is the curve's own range, so `sag` stays the literal centre drop whatever
        // the tension is — the dial means the same thing at every setting.
        let range = cosh(shape) - 1

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity((columns + 1) * 2)
        indices.reserveCapacity(columns * 6)

        for column in 0...columns {
            let u = Float(column) / Float(columns)
            let t = u * 2 - 1                                  // -1 … 1 across the span
            let x = t * halfWidth
            let y = range > 0 ? -drop * (cosh(shape) - cosh(shape * t)) / range : 0
            // dy/dx of the curve above, which is the exact surface slope at this column.
            let slope = range > 0
                ? -drop * shape * sinh(shape * t) / (range * halfWidth)
                : 0
            let normal = Vector3(-slope, 1, 0).normalized()
            for row in 0..<2 {
                let z = row == 0 ? -halfDepth : halfDepth
                let uv = Vector2(u, Float(row))
                vertices.append(Vertex(
                    position: Vector3(x, y, z),
                    color: color,
                    normal: normal,
                    uv: uv,
                    uv1: uv
                ))
            }
        }

        for column in 0..<columns {
            let a = UInt32(column * 2)
            let b = UInt32(column * 2 + 1)
            let c = UInt32((column + 1) * 2)
            let d = UInt32((column + 1) * 2 + 1)
            // Wound so the +Y side is front-facing, like `plane(width:depth:segmentsX:segmentsZ:)`.
            indices += [a, b, c, b, d, c]
        }

        return Mesh(vertices: vertices, indices: indices)
    }
}

private extension Primitives {
    /// Shared surface-of-revolution builder behind `lathe`, `cylinder` and `cone`.
    ///
    /// Walks the profile once, turning each segment into a ring band. A profile point whose two
    /// adjacent segments meet at less than ``smoothingAngleCosine`` gets one shared ring (smooth
    /// shading); a sharper corner gets two rings with their own normals (hard edge). Rings run
    /// bottom-to-top and the angle runs from `+X` toward `+Z`, which — with the profile's
    /// solid-on-the-left ordering — makes the emitted triangles outward-facing under CCW winding.
    static func revolve(profile: [Vector2], segments: Int, color: Vector3) -> Mesh {
        let points = latheProfilePoints(profile)
        guard points.count >= 2 else { return Mesh(vertices: [], indices: []) }
        let radialSegments = min(max(segments, 3), 256)

        // Per-segment normal in the (radius, height) plane: 90° clockwise from the walk direction,
        // which points away from the solid for a bottom-to-top profile.
        var segmentNormals: [Vector2] = []
        segmentNormals.reserveCapacity(points.count - 1)
        var arclengths: [Float] = [0]
        arclengths.reserveCapacity(points.count)
        for index in 0..<(points.count - 1) {
            let direction = points[index + 1] - points[index]
            segmentNormals.append(Vector2(direction.y, -direction.x).normalized())
            arclengths.append(arclengths[index] + direction.length())
        }
        let totalLength = max(arclengths[arclengths.count - 1], 1e-6)

        // One entry per profile point: the normal used by the band below it and the band above it.
        // They differ exactly at a hard corner, where the point contributes two rings.
        struct RingPlan {
            var position: Vector2
            var incomingNormal: Vector2
            var outgoingNormal: Vector2
            var isSplit: Bool
            var v: Float
        }

        var plans: [RingPlan] = []
        plans.reserveCapacity(points.count)
        for index in points.indices {
            let incoming = index > 0 ? segmentNormals[index - 1] : segmentNormals[0]
            let outgoing = index < segmentNormals.count ? segmentNormals[index] : segmentNormals[segmentNormals.count - 1]
            let isInterior = index > 0 && index < points.count - 1
            let isSmooth = isInterior && Vector2.dot(incoming, outgoing) >= smoothingAngleCosine
            // A smoothed joint shares one averaged normal; a corner keeps each side's own.
            let shared = isSmooth ? (incoming + outgoing).normalized() : nil
            plans.append(RingPlan(
                position: points[index],
                incomingNormal: shared ?? incoming,
                outgoingNormal: shared ?? outgoing,
                isSplit: isInterior && !isSmooth,
                v: arclengths[index] / totalLength
            ))
        }

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        let ringStride = radialSegments + 1

        // Ring index of the band below / above each profile point.
        var incomingRing: [Int] = Array(repeating: 0, count: plans.count)
        var outgoingRing: [Int] = Array(repeating: 0, count: plans.count)
        var ringCount = 0

        func appendRing(position: Vector2, normal: Vector2, v: Float) -> Int {
            let index = ringCount
            ringCount += 1
            for step in 0...radialSegments {
                let u = Float(step) / Float(radialSegments)
                let theta = u * 2 * .pi
                let cosTheta = cos(theta)
                let sinTheta = sin(theta)
                vertices.append(Vertex(
                    position: Vector3(position.x * cosTheta, position.y, position.x * sinTheta),
                    color: color,
                    normal: Vector3(normal.x * cosTheta, normal.y, normal.x * sinTheta).normalized(),
                    uv: Vector2(u, v),
                    uv1: Vector2(u, v)
                ))
            }
            return index
        }

        for (index, plan) in plans.enumerated() {
            if index == 0 {
                outgoingRing[index] = appendRing(position: plan.position, normal: plan.outgoingNormal, v: plan.v)
                incomingRing[index] = outgoingRing[index]
            } else if index == plans.count - 1 {
                incomingRing[index] = appendRing(position: plan.position, normal: plan.incomingNormal, v: plan.v)
                outgoingRing[index] = incomingRing[index]
            } else if plan.isSplit {
                incomingRing[index] = appendRing(position: plan.position, normal: plan.incomingNormal, v: plan.v)
                outgoingRing[index] = appendRing(position: plan.position, normal: plan.outgoingNormal, v: plan.v)
            } else {
                let ring = appendRing(position: plan.position, normal: plan.outgoingNormal, v: plan.v)
                incomingRing[index] = ring
                outgoingRing[index] = ring
            }
        }

        indices.reserveCapacity(ringCount * radialSegments * 6)
        for index in 0..<(plans.count - 1) {
            let lower = plans[index]
            let upper = plans[index + 1]
            // A band between two points that both sit on the axis has no surface at all.
            if lower.position.x <= 0 && upper.position.x <= 0 { continue }
            let lowerBase = UInt32(outgoingRing[index] * ringStride)
            let upperBase = UInt32(incomingRing[index + 1] * ringStride)
            for step in 0..<radialSegments {
                let a = lowerBase + UInt32(step)
                let b = lowerBase + UInt32(step + 1)
                let c = upperBase + UInt32(step)
                let d = upperBase + UInt32(step + 1)
                indices += [a, c, b, b, c, d]
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// Cosine of the largest angle between adjacent profile segments that still shades smooth (35°).
    /// Above it the corner is preserved, which is what keeps a cylinder's rim sharp while a curved
    /// baluster stays round.
    static var smoothingAngleCosine: Float { 0.819 }

    /// Drops consecutive duplicate profile points, which would otherwise produce zero-length segments
    /// and NaN normals.
    static func latheProfilePoints(_ profile: [Vector2]) -> [Vector2] {
        var result: [Vector2] = []
        result.reserveCapacity(profile.count)
        for point in profile {
            guard point.x.isFinite, point.y.isFinite else { continue }
            let sanitized = Vector2(max(point.x, 0), point.y)
            if let last = result.last, (sanitized - last).length() <= 1e-6 { continue }
            result.append(sanitized)
        }
        return result
    }

    /// Flat end cap for a partial ``Primitives/torusArc(majorRadius:minorRadius:angle:majorSegments:minorSegments:color:)``:
    /// a disc fan in the plane normal to the arc direction at `theta`.
    static func appendArcCap(
        into vertices: inout [Vertex],
        indices: inout [UInt32],
        theta: Float,
        major: Float,
        minor: Float,
        ringSegments: Int,
        facingForward: Bool,
        color: Vector3
    ) {
        let cosTheta = cos(theta)
        let sinTheta = sin(theta)
        // The cap faces along the sweep tangent: backward at the start, forward at the end.
        let tangent = Vector3(-sinTheta, 0, cosTheta)
        let normal = facingForward ? tangent : tangent * -1

        let centre = Vector3(major * cosTheta, 0, major * sinTheta)
        let centreIndex = UInt32(vertices.count)
        vertices.append(Vertex(
            position: centre,
            color: color,
            normal: normal,
            uv: Vector2(0.5, 0.5),
            uv1: Vector2(0.5, 0.5)
        ))

        for ring in 0...ringSegments {
            let phi = Float(ring) / Float(ringSegments) * 2 * .pi
            let cosPhi = cos(phi)
            let sinPhi = sin(phi)
            let radius = major + minor * cosPhi
            let uv = Vector2(0.5 + 0.5 * cosPhi, 0.5 + 0.5 * sinPhi)
            vertices.append(Vertex(
                position: Vector3(radius * cosTheta, minor * sinPhi, radius * sinTheta),
                color: color,
                normal: normal,
                uv: uv,
                uv1: uv
            ))
        }

        let rimBase = centreIndex + 1
        for ring in 0..<ringSegments {
            let a = rimBase + UInt32(ring)
            let b = rimBase + UInt32(ring + 1)
            // The rim runs counter-clockwise seen from +tangent, so the far cap keeps that order and
            // the near one reverses it.
            indices += facingForward ? [centreIndex, a, b] : [centreIndex, b, a]
        }
    }
}
