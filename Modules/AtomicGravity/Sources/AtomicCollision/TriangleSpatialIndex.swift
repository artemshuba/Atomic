/// Immutable bounds-level spatial index over one indexed triangle surface, for scene queries.
///
/// The index reuses the deterministic ``IndexedTriangleSurface`` hierarchy (longest centroid
/// extent, x/y/z then ordinal tie-breaks) and only enumerates candidates whose outward Float AABB
/// may meet a query box or swept box. It never classifies geometry: callers run their own
/// narrowphase on the returned ordinals, so a candidate is not a hit.
///
/// - Performance: Build once per surface and share it; construction sorts centroids per level
///   (`O(n log² n)`). Queries are output-sensitive tree walks and allocate only their result array.
public struct TriangleSpatialIndex: Sendable, Equatable {
    /// The validated surface, unchanged.
    public let surface: IndexedTriangleSurface

    private let hierarchy: TriangleAABBHierarchy

    public init(surface: IndexedTriangleSurface) {
        self.surface = surface
        hierarchy = TriangleAABBHierarchy(surface: surface)
    }

    /// Outward Float bounds of the whole surface, or `nil` when the surface has no triangles.
    public var bounds: TriangleAABB? { hierarchy.rootBounds }

    /// Returns the ordinals of triangles whose outward AABB overlaps the closed box
    /// `minimum...maximum`, in ascending ordinal order. A nonfinite or inverted box returns none.
    public func triangleOrdinals(
        overlappingMinimum minimum: SIMD3<Float>,
        maximum: SIMD3<Float>
    ) -> [Int] {
        guard Self.isFinite(minimum), Self.isFinite(maximum),
              minimum.x <= maximum.x, minimum.y <= maximum.y, minimum.z <= maximum.z else {
            return []
        }
        return hierarchy.ordinals(overlappingMinimum: minimum, maximum: maximum)
    }

    /// Visits every triangle whose outward AABB, grown by `halfExtents` on each axis, is met by the
    /// segment `origin + fraction * translation` for some `fraction` in `0...limit`.
    ///
    /// Subtrees are visited nearest entry first (an exact tie keeps the hierarchy's left child
    /// first). `visit` receives the triangle ordinal and the current limit and returns the limit to
    /// continue with: return the received value to keep enumerating, or a smaller fraction (such as
    /// a hit found so far) to skip subtrees and triangles that the grown segment enters later. A
    /// triangle whose entry equals the limit is still visited, so a caller that breaks ties by
    /// ordinal sees every tied candidate. A zero `translation` enumerates the boxes containing
    /// `origin`; `halfExtents` turns the segment into a swept box, for example a capsule's local AABB.
    /// Nonfinite input, a negative limit, or negative half-extents visit nothing.
    public func sweepTriangles(
        from origin: SIMD3<Float>,
        translation: SIMD3<Float>,
        halfExtents: SIMD3<Float> = .zero,
        limit: Float = 1,
        _ visit: (_ ordinal: Int, _ limit: Float) -> Float
    ) {
        guard Self.isFinite(origin), Self.isFinite(translation), Self.isFinite(halfExtents),
              halfExtents.x >= 0, halfExtents.y >= 0, halfExtents.z >= 0,
              limit.isFinite, limit >= 0 else {
            return
        }
        hierarchy.sweep(
            origin: origin,
            translation: translation,
            halfExtents: halfExtents,
            limit: limit,
            visit: visit
        )
    }

    private static func isFinite(_ value: SIMD3<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite
    }
}

/// A segment swept as a box: the slab test behind ``TriangleSpatialIndex/sweepTriangles``.
struct SweepRay {
    let origin: SIMD3<Float>
    let translation: SIMD3<Float>
    let halfExtents: SIMD3<Float>

    /// The smallest fraction in `0...limit` at which the swept box meets `bounds`, or `nil`.
    func entryFraction(_ bounds: TriangleAABB, limit: Float) -> Float? {
        let lower = bounds.minimum - halfExtents
        let upper = bounds.maximum + halfExtents
        var enter: Float = 0
        var exit = limit
        for axis in 0..<3 {
            let start = origin[axis]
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
}
