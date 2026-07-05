import Foundation
import simd

/// Projects world-space points and axis-aligned bounds into Hi-Z mip-0 pixel space: it yields the
/// screen rect an object covers plus its nearest depth in Atomic's Metal NDC convention (`0` near …
/// `1` far, pixel-space y growing downward). Depth and visibility candidates must be projected through
/// the same view/projection and viewport size so their pixel coordinates and depths are comparable.
public struct ScreenSpaceProjector {
    /// View-projection (clip) transform, captured as SIMD once — applied per corner on the hot path.
    private let clip: simd_float4x4
    private let width: Float
    private let height: Float
    /// A corner whose clip-space w is at or below this is at/behind the near plane, where a
    /// perspective divide flips sign and can't be trusted.
    private let nearPlaneEpsilon: Float

    /// Creates a projector for a given view-projection and pixel viewport.
    ///
    /// - Parameters:
    ///   - viewProjectionMatrix: the combined `projection * view` (clip) transform to project through.
    ///   - width: viewport width in pixels (clamped to at least 1).
    ///   - height: viewport height in pixels (clamped to at least 1).
    ///   - nearPlaneEpsilon: clip-space `w` at or below which a point is treated as at/behind the near
    ///     plane and rejected.
    public init(viewProjectionMatrix: Matrix4x4, width: Int, height: Int, nearPlaneEpsilon: Float = 1e-4) {
        self.clip = viewProjectionMatrix.simdMatrix
        self.width = Float(Swift.max(1, width))
        self.height = Float(Swift.max(1, height))
        self.nearPlaneEpsilon = nearPlaneEpsilon
    }

    /// A world point in pixel space as `(x, y, depth)` with depth the NDC z (`0…1`), or `nil` if the
    /// point is at or behind the near plane (clip w ≤ epsilon).
    public func project(_ p: Vector3) -> SIMD3<Float>? {
        let c = clip * SIMD4<Float>(p.x, p.y, p.z, 1)
        guard c.w > nearPlaneEpsilon else { return nil }
        let inv = 1 / c.w
        let px = ((c.x * inv) * 0.5 + 0.5) * width
        let py = (1 - ((c.y * inv) * 0.5 + 0.5)) * height
        return SIMD3<Float>(px, py, c.z * inv)
    }

    /// The pixel-space screen rect a world AABB covers plus its nearest (closest-to-camera) depth.
    public struct ProjectedBounds: Equatable {
        /// Left edge of the covered rect, in pixels.
        public var minX: Float
        /// Top edge of the covered rect, in pixels.
        public var minY: Float
        /// Right edge of the covered rect, in pixels.
        public var maxX: Float
        /// Bottom edge of the covered rect, in pixels.
        public var maxY: Float
        /// Closest-to-camera depth over the AABB (NDC/clip depth), for front-to-back ordering.
        public var nearestDepth: Float

        /// Creates a projected-bounds rectangle in pixel space.
        public init(minX: Float, minY: Float, maxX: Float, maxY: Float, nearestDepth: Float) {
            self.minX = minX
            self.minY = minY
            self.maxX = maxX
            self.maxY = maxY
            self.nearestDepth = nearestDepth
        }
    }

    /// Projects a world AABB to a screen rect + nearest depth. Returns `nil` when any corner is at or
    /// behind the near plane (the box wraps the camera and can't be conservatively bounded on screen)
    /// — callers treat `nil` as "keep" (don't occlude it; don't use it as an occluder). Off-screen
    /// boxes are *not* rejected here (the rect simply falls outside the buffer); the occlusion query
    /// handles those. Corners are expanded inline (no per-call allocation) like ``Frustum``.
    public func projectBounds(_ box: AxisAlignedBoundingBox) -> ProjectedBounds? {
        let lo = box.min, hi = box.max
        var minX = Float.greatestFiniteMagnitude, minY = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
        var nearest = Float.greatestFiniteMagnitude
        var crossesNear = false

        func add(_ x: Float, _ y: Float, _ z: Float) {
            guard !crossesNear else { return }
            let c = clip * SIMD4<Float>(x, y, z, 1)
            guard c.w > nearPlaneEpsilon else { crossesNear = true; return }
            let inv = 1 / c.w
            let px = ((c.x * inv) * 0.5 + 0.5) * width
            let py = (1 - ((c.y * inv) * 0.5 + 0.5)) * height
            minX = Swift.min(minX, px); maxX = Swift.max(maxX, px)
            minY = Swift.min(minY, py); maxY = Swift.max(maxY, py)
            nearest = Swift.min(nearest, c.z * inv)
        }

        add(lo.x, lo.y, lo.z); add(hi.x, lo.y, lo.z); add(lo.x, hi.y, lo.z); add(hi.x, hi.y, lo.z)
        add(lo.x, lo.y, hi.z); add(hi.x, lo.y, hi.z); add(lo.x, hi.y, hi.z); add(hi.x, hi.y, hi.z)
        guard !crossesNear else { return nil }
        return ProjectedBounds(minX: minX, minY: minY, maxX: maxX, maxY: maxY, nearestDepth: nearest)
    }
}
