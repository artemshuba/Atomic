import simd
import AtomicBase

// Float collision kernels shared by `PhysicsQuery` and the reference solver's capsule and
// triangle-mesh contacts. Every function works in one caller-chosen frame; "rounded" shapes are a
// core segment (a sphere's core is a zero-length segment) swept by a radius, and polytopes are
// solid boxes/convex hulls or flat, double-sided triangles. Normals are unit length.

extension Vector3 {
    /// The vector as `SIMD3<Float>`, for the collision kernels.
    var simdVector: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}

extension SIMD3 where Scalar == Float {
    /// The vector as an `AtomicBase` ``Vector3``.
    var vector3: Vector3 { Vector3(x, y, z) }
}

/// An oriented plane `dot(normal, p) = offset` with a unit `normal`.
struct CollisionPlane: Sendable, Equatable {
    var normal: SIMD3<Float>
    var offset: Float

    func signedDistance(_ point: SIMD3<Float>) -> Float {
        simd_dot(normal, point) - offset
    }
}

/// Closest points between two features; `intersects` means they share a point (distance zero).
struct CollisionClosestPoints {
    var onFirst: SIMD3<Float>
    var onSecond: SIMD3<Float>
    var intersects: Bool
}

/// Penetration of a rounded caster into a target: move the caster by `normal * depth` to separate.
/// `point` is the deepest contact point on the target's surface.
struct CollisionPenetration {
    var depth: Float
    var normal: SIMD3<Float>
    var point: SIMD3<Float>
}

/// A ray hit at `distance` along a unit direction. `isStartInside` marks a ray that begins inside a
/// solid target; it is reported at distance zero with the normal opposing the ray.
struct CollisionRayHit {
    var distance: Float
    var normal: SIMD3<Float>
    var isStartInside: Bool
}

/// Result of sweeping a rounded caster against one convex target.
enum CollisionCastOutcome {
    case miss
    /// The caster already penetrates the target at fraction zero; callers compute the depth and
    /// separation normal with the penetration kernels.
    case startPenetrating
    /// First contact at `fraction` of the translation. `normal` points from the target toward the
    /// caster and `point` lies on the target's surface.
    case hit(fraction: Float, normal: SIMD3<Float>, point: SIMD3<Float>)
}

/// A convex polytope in one local frame.
///
/// Solid boxes and convex hulls carry their outward face planes, a fan triangulation of their faces
/// for distance queries, and their unique edge directions for separating-axis tests. A flat triangle
/// is the same structure with only its face plane, one surface triangle, and `isSolid == false`: it
/// has no inside, so only its surface counts as contact.
struct CollisionPolytope: Sendable {
    struct TriangleIndices: Sendable {
        var a: Int
        var b: Int
        var c: Int
    }

    let vertices: [SIMD3<Float>]
    let planes: [CollisionPlane]
    let surfaceTriangles: [TriangleIndices]
    let edgeDirections: [SIMD3<Float>]
    let isSolid: Bool

    /// Whether `point` is inside or on a solid polytope. Always `false` for a flat triangle.
    func contains(_ point: SIMD3<Float>) -> Bool {
        guard isSolid else { return false }
        for plane in planes where plane.signedDistance(point) > 0 {
            return false
        }
        return true
    }

    /// Whether `point` lies within `tolerance` of a solid polytope's every face plane, or within
    /// `tolerance` of a flat triangle.
    func isOnSurface(_ point: SIMD3<Float>, tolerance: Float) -> Bool {
        guard isSolid else {
            let closest = CollisionGeometry.closestPointOnTriangle(point, vertices[0], vertices[1], vertices[2])
            return simd_distance_squared(closest, point) <= tolerance * tolerance
        }
        for plane in planes where plane.signedDistance(point) > tolerance {
            return false
        }
        return true
    }

    /// The projection interval of the vertices onto `axis`.
    func projection(onto axis: SIMD3<Float>) -> (minimum: Float, maximum: Float) {
        var lower = Float.greatestFiniteMagnitude
        var upper = -Float.greatestFiniteMagnitude
        for vertex in vertices {
            let value = simd_dot(axis, vertex)
            lower = min(lower, value)
            upper = max(upper, value)
        }
        return (lower, upper)
    }

    /// The axis-aligned bounds of the vertices.
    var bounds: (minimum: SIMD3<Float>, maximum: SIMD3<Float>) {
        guard var lower = vertices.first else { return (.zero, .zero) }
        var upper = lower
        for vertex in vertices.dropFirst() {
            lower = simd_min(lower, vertex)
            upper = simd_max(upper, vertex)
        }
        return (lower, upper)
    }

    /// A solid box centered on the origin.
    static func box(halfExtents: SIMD3<Float>) -> CollisionPolytope {
        let half = simd_abs(halfExtents)
        // Vertex index bits: 1 = +x, 2 = +y, 4 = +z.
        let vertices = (0..<8).map { index in
            SIMD3<Float>(
                index & 1 != 0 ? half.x : -half.x,
                index & 2 != 0 ? half.y : -half.y,
                index & 4 != 0 ? half.z : -half.z
            )
        }
        let planes = [
            CollisionPlane(normal: SIMD3(1, 0, 0), offset: half.x),
            CollisionPlane(normal: SIMD3(-1, 0, 0), offset: half.x),
            CollisionPlane(normal: SIMD3(0, 1, 0), offset: half.y),
            CollisionPlane(normal: SIMD3(0, -1, 0), offset: half.y),
            CollisionPlane(normal: SIMD3(0, 0, 1), offset: half.z),
            CollisionPlane(normal: SIMD3(0, 0, -1), offset: half.z)
        ]
        let faceLoops = [[1, 3, 7, 5], [0, 2, 6, 4], [2, 3, 7, 6], [0, 1, 5, 4], [4, 5, 7, 6], [0, 1, 3, 2]]
        return CollisionPolytope(
            vertices: vertices,
            planes: planes,
            surfaceTriangles: faceLoops.flatMap(fanTriangles),
            edgeDirections: [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)],
            isSolid: true
        )
    }

    /// A solid convex hull, or `nil` when the hull has no usable face. Faces with fewer than three
    /// in-range indices or a zero normal are skipped. Each face plane passes through the face vertex
    /// farthest along its normal, so a slightly non-planar face is enclosed.
    static func hull(_ hull: ConvexHull) -> CollisionPolytope? {
        let vertices = hull.vertices.map(\.simdVector)
        var planes: [CollisionPlane] = []
        var triangles: [TriangleIndices] = []
        var edges: [SIMD3<Float>] = []
        for face in hull.faces {
            let normalLength = simd_length(face.normal.simdVector)
            guard normalLength > 1e-12, face.indices.count >= 3,
                  face.indices.allSatisfy({ vertices.indices.contains($0) }) else { continue }
            let normal = face.normal.simdVector / normalLength
            let offset = face.indices.map { simd_dot(normal, vertices[$0]) }.max() ?? 0
            planes.append(CollisionPlane(normal: normal, offset: offset))
            triangles.append(contentsOf: fanTriangles(face.indices))
            for index in face.indices.indices {
                let edge = vertices[face.indices[(index + 1) % face.indices.count]] - vertices[face.indices[index]]
                appendUniqueDirection(edge, to: &edges)
            }
        }
        guard !planes.isEmpty else { return nil }
        return CollisionPolytope(
            vertices: vertices,
            planes: planes,
            surfaceTriangles: triangles,
            edgeDirections: edges,
            isSolid: true
        )
    }

    /// A flat, double-sided triangle, or `nil` when it has no area.
    static func triangle(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> CollisionPolytope? {
        guard let normal = CollisionGeometry.triangleNormal(a, b, c) else { return nil }
        var edges: [SIMD3<Float>] = []
        appendUniqueDirection(b - a, to: &edges)
        appendUniqueDirection(c - b, to: &edges)
        appendUniqueDirection(a - c, to: &edges)
        return CollisionPolytope(
            vertices: [a, b, c],
            planes: [CollisionPlane(normal: normal, offset: simd_dot(normal, a))],
            surfaceTriangles: [TriangleIndices(a: 0, b: 1, c: 2)],
            edgeDirections: edges,
            isSolid: false
        )
    }

    private static func fanTriangles(_ loop: [Int]) -> [TriangleIndices] {
        guard loop.count >= 3 else { return [] }
        return (1..<(loop.count - 1)).map { TriangleIndices(a: loop[0], b: loop[$0], c: loop[$0 + 1]) }
    }

    private static func appendUniqueDirection(_ direction: SIMD3<Float>, to directions: inout [SIMD3<Float>]) {
        let length = simd_length(direction)
        guard length > 1e-6 else { return }
        let unit = direction / length
        if !directions.contains(where: { simd_length(simd_cross($0, unit)) < 1e-4 }) {
            directions.append(unit)
        }
    }
}

enum CollisionGeometry {
    /// Squared lengths at or below this are degenerate (a point segment, a zero-area triangle).
    static let degenerateLengthSquared: Float = 1e-12
    /// Below this distance two closest points are treated as touching cores; the separation
    /// direction then comes from the separating-axis test instead of the point difference.
    static let coreContactDistance: Float = 1e-6
    /// Iteration cap for conservative advancement. Convex separation under translation converges
    /// monotonically from below, so the cap only bounds tangential approaches.
    static let maximumAdvancementIterations = 64

    // MARK: - Closest points

    static func closestPointOnSegment(
        _ point: SIMD3<Float>,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>
    ) -> SIMD3<Float> {
        let ab = b - a
        let lengthSquared = simd_length_squared(ab)
        guard lengthSquared > degenerateLengthSquared else { return a }
        let t = simd_clamp(simd_dot(point - a, ab) / lengthSquared, 0, 1)
        return a + ab * t
    }

    /// Closest points between segments `p1–q1` and `p2–q2` (Ericson, Real-Time Collision Detection
    /// §5.1.9). Parallel segments resolve to the first segment's start clamp, deterministically.
    static func closestPointsBetweenSegments(
        _ p1: SIMD3<Float>,
        _ q1: SIMD3<Float>,
        _ p2: SIMD3<Float>,
        _ q2: SIMD3<Float>
    ) -> (first: SIMD3<Float>, second: SIMD3<Float>) {
        let d1 = q1 - p1
        let d2 = q2 - p2
        let r = p1 - p2
        let a = simd_dot(d1, d1)
        let e = simd_dot(d2, d2)
        let f = simd_dot(d2, r)
        var s: Float = 0
        var t: Float = 0
        if a <= degenerateLengthSquared, e <= degenerateLengthSquared {
            return (p1, p2)
        }
        if a <= degenerateLengthSquared {
            t = simd_clamp(f / e, 0, 1)
        } else {
            let c = simd_dot(d1, r)
            if e <= degenerateLengthSquared {
                s = simd_clamp(-c / a, 0, 1)
            } else {
                let b = simd_dot(d1, d2)
                // `a·e − b²` and `b·f − c·e` via the Lagrange identity: the cross-product forms keep
                // their precision for nearly parallel segments instead of cancelling.
                let common = simd_cross(d1, d2)
                let denominator = simd_length_squared(common)
                s = denominator > degenerateLengthSquared * a * e
                    ? simd_clamp(simd_dot(common, simd_cross(d2, r)) / denominator, 0, 1)
                    : 0
                t = (b * s + f) / e
                if t < 0 {
                    t = 0
                    s = simd_clamp(-c / a, 0, 1)
                } else if t > 1 {
                    t = 1
                    s = simd_clamp((b - c) / a, 0, 1)
                }
            }
        }
        return (p1 + d1 * s, p2 + d2 * t)
    }

    /// Closest point to `p` on triangle `abc` (Ericson §5.1.5). A zero-area triangle falls back to
    /// its closest edge, so coincident vertices never divide by zero.
    static func closestPointOnTriangle(
        _ p: SIMD3<Float>,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> SIMD3<Float> {
        let ab = b - a
        let ac = c - a
        guard triangleNormal(a, b, c) != nil else {
            let candidates = [
                closestPointOnSegment(p, a, b),
                closestPointOnSegment(p, b, c),
                closestPointOnSegment(p, c, a)
            ]
            return candidates.min { simd_distance_squared($0, p) < simd_distance_squared($1, p) } ?? a
        }
        let ap = p - a
        let d1 = simd_dot(ab, ap)
        let d2 = simd_dot(ac, ap)
        if d1 <= 0, d2 <= 0 { return a }

        let bp = p - b
        let d3 = simd_dot(ab, bp)
        let d4 = simd_dot(ac, bp)
        if d3 >= 0, d4 <= d3 { return b }

        let vc = d1 * d4 - d3 * d2
        if vc <= 0, d1 >= 0, d3 <= 0 {
            return a + ab * (d1 / (d1 - d3))
        }

        let cp = p - c
        let d5 = simd_dot(ab, cp)
        let d6 = simd_dot(ac, cp)
        if d6 >= 0, d5 <= d6 { return c }

        let vb = d5 * d2 - d1 * d6
        if vb <= 0, d2 >= 0, d6 <= 0 {
            return a + ac * (d2 / (d2 - d6))
        }

        let va = d3 * d6 - d5 * d4
        if va <= 0, d4 - d3 >= 0, d5 - d6 >= 0 {
            return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        }

        let sum = va + vb + vc
        return a + ab * (vb / sum) + ac * (vc / sum)
    }

    /// The unit normal `(b - a) × (c - a)` of triangle `abc`, or `nil` when it has no area.
    static func triangleNormal(
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> SIMD3<Float>? {
        let normal = simd_cross(b - a, c - a)
        let length = simd_length(normal)
        guard length > 0, length * length > degenerateLengthSquared * simd_length_squared(b - a) * simd_length_squared(c - a) else {
            return nil
        }
        return normal / length
    }

    /// The point where segment `p–q` crosses triangle `abc` (either side), or `nil`.
    static func segmentTriangleIntersection(
        _ p: SIMD3<Float>,
        _ q: SIMD3<Float>,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> SIMD3<Float>? {
        let direction = q - p
        let edge1 = b - a
        let edge2 = c - a
        let h = simd_cross(direction, edge2)
        let determinant = simd_dot(edge1, h)
        let scale = simd_length(direction) * simd_length(edge1) * simd_length(edge2)
        guard abs(determinant) > 1e-7 * scale, scale > 0 else { return nil }
        let inverse = 1 / determinant
        let s = p - a
        let u = inverse * simd_dot(s, h)
        guard u >= 0, u <= 1 else { return nil }
        let qv = simd_cross(s, edge1)
        let v = inverse * simd_dot(direction, qv)
        guard v >= 0, u + v <= 1 else { return nil }
        let t = inverse * simd_dot(edge2, qv)
        guard t >= 0, t <= 1 else { return nil }
        return p + direction * t
    }

    /// Closest points between segment `p–q` and triangle `abc`.
    ///
    /// When the segment does not cross the triangle, the minimum is attained at a segment endpoint
    /// against the triangle or between the segment and a triangle edge, so those five candidates
    /// cover every case; exact ties keep the earlier candidate.
    static func closestPointsSegmentTriangle(
        _ p: SIMD3<Float>,
        _ q: SIMD3<Float>,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> CollisionClosestPoints {
        if let crossing = segmentTriangleIntersection(p, q, a, b, c) {
            return CollisionClosestPoints(onFirst: crossing, onSecond: crossing, intersects: true)
        }
        var best = CollisionClosestPoints(onFirst: p, onSecond: closestPointOnTriangle(p, a, b, c), intersects: false)
        var bestDistance = simd_distance_squared(best.onFirst, best.onSecond)

        func consider(_ first: SIMD3<Float>, _ second: SIMD3<Float>) {
            let distance = simd_distance_squared(first, second)
            if distance < bestDistance {
                bestDistance = distance
                best = CollisionClosestPoints(onFirst: first, onSecond: second, intersects: false)
            }
        }

        consider(q, closestPointOnTriangle(q, a, b, c))
        let edges = [(a, b), (b, c), (c, a)]
        for (start, end) in edges {
            let pair = closestPointsBetweenSegments(p, q, start, end)
            consider(pair.first, pair.second)
        }
        return best
    }

    /// Closest points between segment `p–q` and a polytope. A segment endpoint inside a solid
    /// polytope, or a segment crossing its surface, intersects.
    static func closestPointsSegmentPolytope(
        _ p: SIMD3<Float>,
        _ q: SIMD3<Float>,
        _ polytope: CollisionPolytope
    ) -> CollisionClosestPoints {
        if polytope.contains(p) { return CollisionClosestPoints(onFirst: p, onSecond: p, intersects: true) }
        if polytope.contains(q) { return CollisionClosestPoints(onFirst: q, onSecond: q, intersects: true) }
        var best = CollisionClosestPoints(onFirst: p, onSecond: p, intersects: false)
        var bestDistance = Float.greatestFiniteMagnitude
        let vertices = polytope.vertices
        for triangle in polytope.surfaceTriangles {
            let candidate = closestPointsSegmentTriangle(
                p, q, vertices[triangle.a], vertices[triangle.b], vertices[triangle.c]
            )
            if candidate.intersects { return candidate }
            let distance = simd_distance_squared(candidate.onFirst, candidate.onSecond)
            if distance < bestDistance {
                bestDistance = distance
                best = candidate
            }
        }
        return best
    }

    // MARK: - Penetration

    /// Penetration of the rounded caster `p–q` (radius `radius`) into a polytope, or `nil` when they
    /// do not overlap. A separated core uses the exact closest-point direction; a core touching or
    /// inside the polytope uses the minimum-push separating axis (face normals first, then segment ×
    /// edge axes), which is exact for the rounded Minkowski difference of a convex polytope.
    static func penetration(
        segmentFrom p: SIMD3<Float>,
        to q: SIMD3<Float>,
        radius: Float,
        polytope: CollisionPolytope
    ) -> CollisionPenetration? {
        let closest = closestPointsSegmentPolytope(p, q, polytope)
        if !closest.intersects {
            let difference = closest.onFirst - closest.onSecond
            let distance = simd_length(difference)
            guard distance < radius else { return nil }
            if distance > coreContactDistance {
                return CollisionPenetration(
                    depth: radius - distance,
                    normal: difference / distance,
                    point: closest.onSecond
                )
            }
        }
        return separatingAxisPenetration(segmentFrom: p, to: q, radius: radius, polytope: polytope)
    }

    static func separatingAxisPenetration(
        segmentFrom p: SIMD3<Float>,
        to q: SIMD3<Float>,
        radius: Float,
        polytope: CollisionPolytope
    ) -> CollisionPenetration? {
        var axes = polytope.planes.map(\.normal)
        let segment = q - p
        if simd_length_squared(segment) > degenerateLengthSquared {
            let direction = simd_normalize(segment)
            for edge in polytope.edgeDirections {
                let axis = simd_cross(direction, edge)
                let length = simd_length(axis)
                if length > 1e-4 { axes.append(axis / length) }
            }
        }

        var bestDepth = Float.greatestFiniteMagnitude
        var bestNormal = SIMD3<Float>(0, 1, 0)
        for axis in axes {
            let target = polytope.projection(onto: axis)
            let first = simd_dot(axis, p)
            let second = simd_dot(axis, q)
            let pushAlong = target.maximum - min(first, second) + radius
            let pushAgainst = max(first, second) + radius - target.minimum
            if pushAlong <= 0 || pushAgainst <= 0 { return nil }
            if pushAlong < bestDepth {
                bestDepth = pushAlong
                bestNormal = axis
            }
            if pushAgainst < bestDepth {
                bestDepth = pushAgainst
                bestNormal = -axis
            }
        }
        guard bestDepth < Float.greatestFiniteMagnitude else { return nil }
        let deepest = simd_dot(bestNormal, p) <= simd_dot(bestNormal, q) ? p : q
        return CollisionPenetration(
            depth: bestDepth,
            normal: bestNormal,
            point: deepest - bestNormal * radius + bestNormal * bestDepth
        )
    }

    /// Penetration of the rounded caster `p–q` into the rounded target `a–b` (radius
    /// `targetRadius`), or `nil`. Crossing cores separate along the cores' common perpendicular.
    static func penetration(
        segmentFrom p: SIMD3<Float>,
        to q: SIMD3<Float>,
        radius: Float,
        roundedFrom a: SIMD3<Float>,
        to b: SIMD3<Float>,
        targetRadius: Float
    ) -> CollisionPenetration? {
        let closest = closestPointsBetweenSegments(p, q, a, b)
        let difference = closest.first - closest.second
        let distance = simd_length(difference)
        let depth = radius + targetRadius - distance
        guard depth > 0 else { return nil }
        let normal = distance > coreContactDistance
            ? difference / distance
            : fallbackSeparation(first: q - p, second: b - a)
        return CollisionPenetration(depth: depth, normal: normal, point: closest.second + normal * targetRadius)
    }

    /// Penetration of the rounded caster `p–q` below a half-space boundary, or `nil`.
    static func penetration(
        segmentFrom p: SIMD3<Float>,
        to q: SIMD3<Float>,
        radius: Float,
        halfSpace plane: CollisionPlane
    ) -> CollisionPenetration? {
        let deepest = plane.signedDistance(p) <= plane.signedDistance(q) ? p : q
        let separation = plane.signedDistance(deepest) - radius
        guard separation < 0 else { return nil }
        return CollisionPenetration(
            depth: -separation,
            normal: plane.normal,
            point: deepest - plane.normal * plane.signedDistance(deepest)
        )
    }

    /// A deterministic unit direction perpendicular to both segments when their cores cross.
    private static func fallbackSeparation(first: SIMD3<Float>, second: SIMD3<Float>) -> SIMD3<Float> {
        let common = simd_cross(first, second)
        if simd_length_squared(common) > degenerateLengthSquared {
            return simd_normalize(common)
        }
        let axis = simd_length_squared(second) > degenerateLengthSquared ? second : first
        guard simd_length_squared(axis) > degenerateLengthSquared else { return SIMD3(0, 1, 0) }
        let reference: SIMD3<Float> = abs(simd_normalize(axis).y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
        return simd_normalize(simd_cross(simd_cross(axis, reference), axis))
    }

    // MARK: - Rays

    /// Ray against a rounded target (`a == b` is a sphere). `direction` is unit length.
    static func rayCast(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        maximumDistance: Float,
        roundedFrom a: SIMD3<Float>,
        to b: SIMD3<Float>,
        radius: Float
    ) -> CollisionRayHit? {
        let radiusSquared = radius * radius
        if simd_distance_squared(origin, closestPointOnSegment(origin, a, b)) <= radiusSquared {
            return CollisionRayHit(distance: 0, normal: -direction, isStartInside: true)
        }

        var best: CollisionRayHit?
        func consider(_ distance: Float, _ normal: SIMD3<Float>) {
            guard distance >= 0, distance <= maximumDistance else { return }
            if best == nil || distance < best!.distance {
                best = CollisionRayHit(distance: distance, normal: normal, isStartInside: false)
            }
        }

        let axis = b - a
        let axisLengthSquared = simd_dot(axis, axis)
        if axisLengthSquared > degenerateLengthSquared {
            // Infinite cylinder around the axis, accepted only between the end caps.
            let offset = origin - a
            let axisDirection = simd_dot(axis, direction)
            let axisOffset = simd_dot(axis, offset)
            let quadraticA = axisLengthSquared - axisDirection * axisDirection
            let quadraticB = axisLengthSquared * simd_dot(offset, direction) - axisOffset * axisDirection
            let quadraticC = axisLengthSquared * simd_dot(offset, offset) - axisOffset * axisOffset
                - radiusSquared * axisLengthSquared
            let discriminant = quadraticB * quadraticB - quadraticA * quadraticC
            if quadraticA > degenerateLengthSquared * axisLengthSquared, discriminant >= 0 {
                let distance = (-quadraticB - discriminant.squareRoot()) / quadraticA
                let along = axisOffset + distance * axisDirection
                if along > 0, along < axisLengthSquared {
                    let hitPoint = origin + direction * distance
                    let axisPoint = a + axis * (along / axisLengthSquared)
                    consider(distance, simd_normalize(hitPoint - axisPoint))
                }
            }
        }
        for center in axisLengthSquared > degenerateLengthSquared ? [a, b] : [a] {
            let offset = origin - center
            let halfB = simd_dot(offset, direction)
            let c = simd_dot(offset, offset) - radiusSquared
            let discriminant = halfB * halfB - c
            guard discriminant >= 0 else { continue }
            let distance = -halfB - discriminant.squareRoot()
            consider(distance, simd_normalize(origin + direction * distance - center))
        }
        return best
    }

    /// Ray against a polytope: a solid polytope by face-plane clipping, a flat triangle two-sided.
    static func rayCast(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        maximumDistance: Float,
        polytope: CollisionPolytope
    ) -> CollisionRayHit? {
        guard polytope.isSolid else {
            let vertices = polytope.vertices
            return rayCastTriangle(
                origin: origin, direction: direction, maximumDistance: maximumDistance,
                vertices[0], vertices[1], vertices[2]
            )
        }
        var enter = -Float.greatestFiniteMagnitude
        var exit = maximumDistance
        var enterNormal: SIMD3<Float>?
        var isInside = true
        for plane in polytope.planes {
            let distance = plane.signedDistance(origin)
            let rate = simd_dot(plane.normal, direction)
            if distance > 0 { isInside = false }
            if abs(rate) < 1e-12 {
                if distance > 0 { return nil }
                continue
            }
            let crossing = -distance / rate
            if rate < 0 {
                // Strictly greater: an exact edge or corner hit keeps the earlier face's normal.
                if crossing > enter {
                    enter = crossing
                    enterNormal = plane.normal
                }
            } else {
                exit = min(exit, crossing)
            }
        }
        if isInside {
            return CollisionRayHit(distance: 0, normal: -direction, isStartInside: true)
        }
        guard let normal = enterNormal, enter >= 0, enter <= exit, enter <= maximumDistance else { return nil }
        return CollisionRayHit(distance: enter, normal: normal, isStartInside: false)
    }

    /// Two-sided ray/triangle test; the normal faces the ray origin.
    static func rayCastTriangle(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        maximumDistance: Float,
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        _ c: SIMD3<Float>
    ) -> CollisionRayHit? {
        guard let normal = triangleNormal(a, b, c) else { return nil }
        let edge1 = b - a
        let edge2 = c - a
        let h = simd_cross(direction, edge2)
        let determinant = simd_dot(edge1, h)
        guard abs(determinant) > 1e-12 * simd_length(edge1) * simd_length(edge2) else { return nil }
        let inverse = 1 / determinant
        let s = origin - a
        let u = inverse * simd_dot(s, h)
        guard u >= 0, u <= 1 else { return nil }
        let qv = simd_cross(s, edge1)
        let v = inverse * simd_dot(direction, qv)
        guard v >= 0, u + v <= 1 else { return nil }
        let distance = inverse * simd_dot(edge2, qv)
        guard distance >= 0, distance <= maximumDistance else { return nil }
        return CollisionRayHit(
            distance: distance,
            normal: simd_dot(normal, direction) <= 0 ? normal : -normal,
            isStartInside: false
        )
    }

    /// Ray against a solid half-space `dot(normal, p) <= offset`.
    static func rayCast(
        origin: SIMD3<Float>,
        direction: SIMD3<Float>,
        maximumDistance: Float,
        halfSpace plane: CollisionPlane
    ) -> CollisionRayHit? {
        let distance = plane.signedDistance(origin)
        if distance <= 0 {
            return CollisionRayHit(distance: 0, normal: -direction, isStartInside: true)
        }
        let rate = simd_dot(plane.normal, direction)
        guard rate < 0 else { return nil }
        let crossing = -distance / rate
        guard crossing <= maximumDistance else { return nil }
        return CollisionRayHit(distance: crossing, normal: plane.normal, isStartInside: false)
    }

    // MARK: - Sweeps

    /// Sweeps a rounded caster against one convex target by conservative advancement.
    ///
    /// `closestPoints(fraction)` returns the closest points between the caster core translated by
    /// `translation * fraction` and the target core. The separation of two convex sets under a
    /// translation is convex in the fraction, so each Newton step `separation / approachSpeed` stays
    /// at or before the first contact: the reported fraction never passes the surface by more than
    /// `tolerance`. Separation within `±tolerance` at the start is touching: it reports a hit at zero
    /// only while the caster approaches the target, and a miss while it slides along or leaves it.
    static func conservativeAdvancement(
        translation: SIMD3<Float>,
        combinedRadius: Float,
        targetRadius: Float,
        limit: Float,
        tolerance: Float,
        closestPoints: (Float) -> CollisionClosestPoints
    ) -> CollisionCastOutcome {
        var fraction: Float = 0
        var previousNormal = simd_length_squared(translation) > 0 ? -simd_normalize(translation) : SIMD3<Float>(0, 1, 0)
        for _ in 0..<maximumAdvancementIterations {
            let closest = closestPoints(fraction)
            let difference = closest.onFirst - closest.onSecond
            let distance = simd_length(difference)
            if closest.intersects || distance <= coreContactDistance {
                if fraction == 0 { return .startPenetrating }
                return .hit(fraction: fraction, normal: previousNormal, point: closest.onSecond + previousNormal * targetRadius)
            }
            let normal = difference / distance
            let separation = distance - combinedRadius
            if fraction == 0, separation < -tolerance { return .startPenetrating }
            let approach = -simd_dot(translation, normal)
            if separation <= tolerance {
                guard fraction > 0 || approach > 0 else { return .miss }
                return .hit(fraction: fraction, normal: normal, point: closest.onSecond + normal * targetRadius)
            }
            guard approach > 0 else { return .miss }
            fraction += separation / approach
            guard fraction <= limit else { return .miss }
            previousNormal = normal
        }
        let closest = closestPoints(fraction)
        return .hit(fraction: fraction, normal: previousNormal, point: closest.onSecond + previousNormal * targetRadius)
    }

    /// Sweeps the rounded caster `p–q` (radius `radius`) against a solid half-space. A start
    /// penetration deeper than `tolerance` reports `.startPenetrating`.
    static func sweep(
        segmentFrom p: SIMD3<Float>,
        to q: SIMD3<Float>,
        radius: Float,
        translation: SIMD3<Float>,
        limit: Float,
        tolerance: Float,
        halfSpace plane: CollisionPlane
    ) -> CollisionCastOutcome {
        let deepest = plane.signedDistance(p) <= plane.signedDistance(q) ? p : q
        let separation = plane.signedDistance(deepest) - radius
        if separation < -tolerance { return .startPenetrating }
        let approach = -simd_dot(plane.normal, translation)
        guard approach > 0 else { return .miss }
        let fraction = max(0, separation) / approach
        guard fraction <= limit else { return .miss }
        let moved = deepest + translation * fraction
        return .hit(
            fraction: fraction,
            normal: plane.normal,
            point: moved - plane.normal * plane.signedDistance(moved)
        )
    }
}
