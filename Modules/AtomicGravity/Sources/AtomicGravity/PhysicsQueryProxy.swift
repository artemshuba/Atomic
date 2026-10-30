import simd
import AtomicBase
import AtomicCollision

/// One collider in a ``PhysicsQuery`` snapshot: its shape in the collider frame, that frame's world
/// pose, and its world-space bounds for culling.
struct PhysicsQueryProxy: Sendable {
    let node: Node
    /// Position in the snapshot (scene depth-first order); the deterministic tie-break.
    let order: Int
    let bodyType: RigidBodyType
    let isTrigger: Bool
    /// Collider-local shape; a plane is stored as its world-space equation with an identity frame.
    let shape: CollisionShape
    /// World position of the collider frame origin (node world position plus the rotated center).
    let origin: SIMD3<Float>
    /// Collider frame to world rotation.
    let rotation: simd_float3x3
    let boundsMinimum: SIMD3<Float>
    let boundsMaximum: SIMD3<Float>
    /// Planes have no bounds and are always tested.
    let isUnbounded: Bool

    /// Snapshots `collider`, or returns `nil` for a shape with no testable geometry (a zero plane
    /// normal, an empty hull or mesh, a compound without supported children, nonfinite values).
    @MainActor
    init?(
        node: Node,
        order: Int,
        bodyType: RigidBodyType,
        collider: ColliderComponent,
        worldPosition: SIMD3<Float>,
        worldRotation: simd_quatf
    ) {
        let rotation = simd_float3x3(worldRotation)
        let center = collider.center.simdVector
        self.node = node
        self.order = order
        self.bodyType = bodyType
        isTrigger = collider.isTrigger

        if case let .plane(normal, offset) = collider.shape {
            let localNormal = normal.simdVector
            let length = simd_length(localNormal)
            guard length > 0, length.isFinite, offset.isFinite, worldPosition.isFinite else { return nil }
            let unitNormal = localNormal / length
            let worldNormal = simd_normalize(rotation * unitNormal)
            let worldPoint = worldPosition + rotation * (center + unitNormal * offset)
            shape = .plane(normal: worldNormal.vector3, offset: simd_dot(worldNormal, worldPoint))
            origin = .zero
            self.rotation = matrix_identity_float3x3
            boundsMinimum = SIMD3(repeating: -.greatestFiniteMagnitude)
            boundsMaximum = SIMD3(repeating: .greatestFiniteMagnitude)
            isUnbounded = true
            return
        }

        guard let local = Self.localBounds(of: collider.shape) else { return nil }
        let frameOrigin = worldPosition + rotation * center
        let localCenter = (local.minimum + local.maximum) * 0.5
        let localExtent = (local.maximum - local.minimum) * 0.5
        let absoluteRotation = simd_float3x3(
            simd_abs(rotation.columns.0),
            simd_abs(rotation.columns.1),
            simd_abs(rotation.columns.2)
        )
        let worldCenter = rotation * localCenter + frameOrigin
        let worldExtent = absoluteRotation * localExtent
        guard worldCenter.isFinite, worldExtent.isFinite else { return nil }
        shape = collider.shape
        origin = frameOrigin
        self.rotation = rotation
        boundsMinimum = worldCenter - worldExtent
        boundsMaximum = worldCenter + worldExtent
        isUnbounded = false
    }

    // MARK: - Frames and culling

    func pointToLocal(_ point: SIMD3<Float>) -> SIMD3<Float> { rotation.transpose * (point - origin) }
    func directionToLocal(_ direction: SIMD3<Float>) -> SIMD3<Float> { rotation.transpose * direction }
    func pointToWorld(_ point: SIMD3<Float>) -> SIMD3<Float> { rotation * point + origin }
    func directionToWorld(_ direction: SIMD3<Float>) -> SIMD3<Float> { rotation * direction }

    func boundsOverlap(_ lower: SIMD3<Float>, _ upper: SIMD3<Float>) -> Bool {
        if isUnbounded { return true }
        return boundsMinimum.x <= upper.x && lower.x <= boundsMaximum.x
            && boundsMinimum.y <= upper.y && lower.y <= boundsMaximum.y
            && boundsMinimum.z <= upper.z && lower.z <= boundsMaximum.z
    }

    /// The first fraction in `0...limit` at which a box of `halfExtents` moving from `center` by
    /// `translation` meets the collider's world bounds, or `nil`.
    func sweepEntry(
        from center: SIMD3<Float>,
        translation: SIMD3<Float>,
        halfExtents: SIMD3<Float>,
        limit: Float
    ) -> Float? {
        if isUnbounded { return 0 }
        let lower = boundsMinimum - halfExtents
        let upper = boundsMaximum + halfExtents
        var enter: Float = 0
        var exit = limit
        for axis in 0..<3 {
            let start = center[axis]
            let delta = translation[axis]
            if delta == 0 {
                if start < lower[axis] || start > upper[axis] { return nil }
                continue
            }
            let first = (lower[axis] - start) / delta
            let second = (upper[axis] - start) / delta
            enter = max(enter, min(first, second))
            exit = min(exit, max(first, second))
            if enter > exit { return nil }
        }
        return enter
    }

    // MARK: - Queries in the collider frame

    func rayCast(_ ray: PhysicsQuery.RayInput) -> LocalQueryHit? {
        guard let target = LocalTarget(shape) else { return nil }
        return target.rayCast(
            origin: pointToLocal(ray.origin),
            direction: directionToLocal(ray.direction),
            maximumDistance: ray.maximumDistance
        )
    }

    func capsuleCast(_ sweep: PhysicsQuery.CapsuleSweep, limit: Float) -> LocalQueryHit? {
        guard let target = LocalTarget(shape) else { return nil }
        return target.capsuleCast(
            pointToLocal(sweep.pointA),
            pointToLocal(sweep.pointB),
            radius: sweep.radius,
            translation: directionToLocal(sweep.translation),
            limit: limit,
            tolerance: sweep.tolerance
        )
    }

    func overlap(_ a: SIMD3<Float>, _ b: SIMD3<Float>, radius: Float) -> LocalQueryOverlap? {
        guard let target = LocalTarget(shape) else { return nil }
        return target.overlap(pointToLocal(a), pointToLocal(b), radius: radius)
    }

    // MARK: - Bounds

    private static func localBounds(of shape: CollisionShape) -> (minimum: SIMD3<Float>, maximum: SIMD3<Float>)? {
        let bounds: (minimum: SIMD3<Float>, maximum: SIMD3<Float>)?
        switch shape {
        case .sphere, .capsule:
            guard let core = shape.roundedCore else { return nil }
            let radius = SIMD3<Float>(repeating: core.radius)
            bounds = (simd_min(core.start, core.end) - radius, simd_max(core.start, core.end) + radius)
        case let .box(size):
            let half = simd_abs(size.simdVector) * 0.5
            bounds = (-half, half)
        case let .convexHull(hull):
            guard let first = hull.vertices.first?.simdVector else { return nil }
            var lower = first
            var upper = first
            for vertex in hull.vertices {
                lower = simd_min(lower, vertex.simdVector)
                upper = simd_max(upper, vertex.simdVector)
            }
            bounds = (lower, upper)
        case let .compound(children):
            var union: (minimum: SIMD3<Float>, maximum: SIMD3<Float>)?
            for child in children where LocalTarget.isSupportedCompoundChild(child.shape) {
                guard let childBounds = localBounds(of: child.shape) else { continue }
                let offset = child.center.simdVector
                let moved = (childBounds.minimum + offset, childBounds.maximum + offset)
                union = union.map { (simd_min($0.minimum, moved.0), simd_max($0.maximum, moved.1)) } ?? moved
            }
            bounds = union
        case let .triangleMesh(mesh):
            bounds = mesh.triangleCount > 0 ? mesh.localBounds : nil
        case .plane:
            bounds = nil
        }
        guard let bounds, bounds.minimum.isFinite, bounds.maximum.isFinite else { return nil }
        return bounds
    }
}

/// A collider shape prepared for the collision kernels, in the collider frame.
indirect enum LocalTarget {
    struct Part {
        var index: Int
        var center: SIMD3<Float>
        var target: LocalTarget
    }

    case rounded(start: SIMD3<Float>, end: SIMD3<Float>, radius: Float)
    case polytope(CollisionPolytope)
    case halfSpace(CollisionPlane)
    case compound([Part])
    case mesh(TriangleMeshShape)

    static func isSupportedCompoundChild(_ shape: CollisionShape) -> Bool {
        switch shape {
        case .sphere, .box, .convexHull: return true
        case .plane, .compound, .capsule, .triangleMesh: return false
        }
    }

    init?(_ shape: CollisionShape) {
        switch shape {
        case .sphere, .capsule:
            guard let core = shape.roundedCore else { return nil }
            self = .rounded(start: core.start, end: core.end, radius: core.radius)
        case let .box(size):
            self = .polytope(.box(halfExtents: simd_abs(size.simdVector) * 0.5))
        case let .convexHull(hull):
            guard let polytope = CollisionPolytope.hull(hull) else { return nil }
            self = .polytope(polytope)
        case let .plane(normal, offset):
            let length = simd_length(normal.simdVector)
            guard length > 0 else { return nil }
            self = .halfSpace(CollisionPlane(normal: normal.simdVector / length, offset: offset))
        case let .compound(children):
            var parts: [Part] = []
            for (index, child) in children.enumerated() where Self.isSupportedCompoundChild(child.shape) {
                guard let target = LocalTarget(child.shape) else { continue }
                parts.append(Part(index: index, center: child.center.simdVector, target: target))
            }
            guard !parts.isEmpty else { return nil }
            self = .compound(parts)
        case let .triangleMesh(mesh):
            self = .mesh(mesh)
        }
    }

    // MARK: Ray

    func rayCast(origin: SIMD3<Float>, direction: SIMD3<Float>, maximumDistance: Float) -> LocalQueryHit? {
        func local(_ hit: CollisionRayHit?) -> LocalQueryHit? {
            hit.map {
                LocalQueryHit(
                    fraction: $0.distance / maximumDistance,
                    normal: $0.normal,
                    point: origin + direction * $0.distance,
                    isStartPenetrating: $0.isStartInside,
                    depth: 0
                )
            }
        }

        switch self {
        case let .rounded(start, end, radius):
            return local(CollisionGeometry.rayCast(
                origin: origin, direction: direction, maximumDistance: maximumDistance,
                roundedFrom: start, to: end, radius: radius
            ))
        case let .polytope(polytope):
            return local(CollisionGeometry.rayCast(
                origin: origin, direction: direction, maximumDistance: maximumDistance, polytope: polytope
            ))
        case let .halfSpace(plane):
            return local(CollisionGeometry.rayCast(
                origin: origin, direction: direction, maximumDistance: maximumDistance, halfSpace: plane
            ))
        case let .compound(parts):
            var best: LocalQueryHit?
            for part in parts {
                guard var hit = part.target.rayCast(
                    origin: origin - part.center, direction: direction, maximumDistance: maximumDistance
                ) else { continue }
                hit.point += part.center
                hit.childIndex = part.index
                if best.map({ hit.precedes($0) }) ?? true { best = hit }
            }
            return best
        case let .mesh(mesh):
            var best: LocalQueryHit?
            mesh.spatialIndex.sweepTriangles(from: origin, translation: direction * maximumDistance) { ordinal, limit in
                let (a, b, c) = mesh.triangle(ordinal)
                guard var hit = local(CollisionGeometry.rayCastTriangle(
                    origin: origin, direction: direction, maximumDistance: maximumDistance, a, b, c
                )), hit.fraction <= limit else { return limit }
                hit.triangleIndex = ordinal
                if best.map({ hit.precedes($0) }) ?? true { best = hit }
                return min(limit, best?.fraction ?? limit)
            }
            return best
        }
    }

    // MARK: Capsule cast

    func capsuleCast(
        _ a: SIMD3<Float>,
        _ b: SIMD3<Float>,
        radius: Float,
        translation: SIMD3<Float>,
        limit: Float,
        tolerance: Float
    ) -> LocalQueryHit? {
        switch self {
        case let .rounded(start, end, targetRadius):
            let outcome = CollisionGeometry.conservativeAdvancement(
                translation: translation,
                combinedRadius: radius + targetRadius,
                targetRadius: targetRadius,
                limit: limit,
                tolerance: tolerance
            ) { fraction in
                let shift = translation * fraction
                let pair = CollisionGeometry.closestPointsBetweenSegments(a + shift, b + shift, start, end)
                return CollisionClosestPoints(onFirst: pair.first, onSecond: pair.second, intersects: false)
            }
            return Self.resolve(outcome, caster: a, translation: translation) {
                CollisionGeometry.penetration(
                    segmentFrom: a, to: b, radius: radius,
                    roundedFrom: start, to: end, targetRadius: targetRadius
                )
            }
        case let .polytope(polytope):
            let outcome = CollisionGeometry.conservativeAdvancement(
                translation: translation,
                combinedRadius: radius,
                targetRadius: 0,
                limit: limit,
                tolerance: tolerance
            ) { fraction in
                let shift = translation * fraction
                return CollisionGeometry.closestPointsSegmentPolytope(a + shift, b + shift, polytope)
            }
            return Self.resolve(outcome, caster: a, translation: translation) {
                CollisionGeometry.penetration(segmentFrom: a, to: b, radius: radius, polytope: polytope)
            }
        case let .halfSpace(plane):
            let outcome = CollisionGeometry.sweep(
                segmentFrom: a, to: b, radius: radius, translation: translation,
                limit: limit, tolerance: tolerance, halfSpace: plane
            )
            return Self.resolve(outcome, caster: a, translation: translation) {
                CollisionGeometry.penetration(segmentFrom: a, to: b, radius: radius, halfSpace: plane)
            }
        case let .compound(parts):
            var best: LocalQueryHit?
            for part in parts {
                guard var hit = part.target.capsuleCast(
                    a - part.center, b - part.center, radius: radius, translation: translation,
                    limit: best?.fraction ?? limit, tolerance: tolerance
                ) else { continue }
                hit.point += part.center
                hit.childIndex = part.index
                if best.map({ hit.precedes($0) }) ?? true { best = hit }
            }
            return best
        case let .mesh(mesh):
            var best: LocalQueryHit?
            let center = (a + b) * 0.5
            let halfExtents = simd_abs(b - a) * 0.5 + SIMD3(repeating: radius)
            mesh.spatialIndex.sweepTriangles(
                from: center, translation: translation, halfExtents: halfExtents, limit: limit
            ) { ordinal, currentLimit in
                let (t0, t1, t2) = mesh.triangle(ordinal)
                guard CollisionGeometry.triangleNormal(t0, t1, t2) != nil else { return currentLimit }
                let outcome = CollisionGeometry.conservativeAdvancement(
                    translation: translation,
                    combinedRadius: radius,
                    targetRadius: 0,
                    limit: currentLimit,
                    tolerance: tolerance
                ) { fraction in
                    let shift = translation * fraction
                    return CollisionGeometry.closestPointsSegmentTriangle(a + shift, b + shift, t0, t1, t2)
                }
                guard var hit = Self.resolve(outcome, caster: a, translation: translation, penetration: {
                    CollisionPolytope.triangle(t0, t1, t2).flatMap {
                        CollisionGeometry.penetration(segmentFrom: a, to: b, radius: radius, polytope: $0)
                    }
                }) else { return currentLimit }
                hit.triangleIndex = ordinal
                if best.map({ hit.precedes($0) }) ?? true { best = hit }
                return min(currentLimit, best?.fraction ?? currentLimit)
            }
            return best
        }
    }

    /// Turns a sweep outcome into a hit, computing the separation of a start penetration.
    private static func resolve(
        _ outcome: CollisionCastOutcome,
        caster: SIMD3<Float>,
        translation: SIMD3<Float>,
        penetration: () -> CollisionPenetration?
    ) -> LocalQueryHit? {
        switch outcome {
        case .miss:
            return nil
        case let .hit(fraction, normal, point):
            return LocalQueryHit(
                fraction: fraction, normal: normal, point: point, isStartPenetrating: false, depth: 0
            )
        case .startPenetrating:
            if let overlap = penetration() {
                return LocalQueryHit(
                    fraction: 0, normal: overlap.normal, point: overlap.point,
                    isStartPenetrating: true, depth: overlap.depth
                )
            }
            // The advancement and penetration kernels disagree only at exact touching; report a
            // zero-depth start overlap that opposes the motion.
            let normal = simd_length_squared(translation) > 0 ? -simd_normalize(translation) : SIMD3<Float>(0, 1, 0)
            return LocalQueryHit(fraction: 0, normal: normal, point: caster, isStartPenetrating: true, depth: 0)
        }
    }

    // MARK: Overlap

    func overlap(_ a: SIMD3<Float>, _ b: SIMD3<Float>, radius: Float) -> LocalQueryOverlap? {
        func local(_ penetration: CollisionPenetration?) -> LocalQueryOverlap? {
            penetration.map { LocalQueryOverlap(depth: $0.depth, normal: $0.normal, point: $0.point) }
        }

        switch self {
        case let .rounded(start, end, targetRadius):
            return local(CollisionGeometry.penetration(
                segmentFrom: a, to: b, radius: radius, roundedFrom: start, to: end, targetRadius: targetRadius
            ))
        case let .polytope(polytope):
            return local(CollisionGeometry.penetration(segmentFrom: a, to: b, radius: radius, polytope: polytope))
        case let .halfSpace(plane):
            return local(CollisionGeometry.penetration(segmentFrom: a, to: b, radius: radius, halfSpace: plane))
        case let .compound(parts):
            var deepest: LocalQueryOverlap?
            for part in parts {
                guard var overlap = part.target.overlap(a - part.center, b - part.center, radius: radius) else {
                    continue
                }
                overlap.point += part.center
                overlap.childIndex = part.index
                if overlap.depth > deepest?.depth ?? 0 { deepest = overlap }
            }
            return deepest
        case let .mesh(mesh):
            let extent = SIMD3<Float>(repeating: radius)
            var deepest: LocalQueryOverlap?
            for ordinal in mesh.spatialIndex.triangleOrdinals(
                overlappingMinimum: simd_min(a, b) - extent,
                maximum: simd_max(a, b) + extent
            ) {
                let (t0, t1, t2) = mesh.triangle(ordinal)
                guard let triangle = CollisionPolytope.triangle(t0, t1, t2),
                      var overlap = local(CollisionGeometry.penetration(
                          segmentFrom: a, to: b, radius: radius, polytope: triangle
                      )) else { continue }
                overlap.triangleIndex = ordinal
                if overlap.depth > deepest?.depth ?? 0 { deepest = overlap }
            }
            return deepest
        }
    }
}
