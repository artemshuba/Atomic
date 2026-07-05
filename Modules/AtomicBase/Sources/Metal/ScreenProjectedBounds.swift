import CoreGraphics
import Metal
import simd

/// Pure, device-free helpers that project world-space axis-aligned bounds to a screen-space pixel
/// rect, for restricting a full-screen pass to the region it can actually affect.
///
/// Models the near-plane guard used by ``MetalForwardLightTiling`` for light-tile bounds: any point
/// with clip `w <= epsilon` (at or behind the near plane) makes the projected rect meaningless, so
/// the caller must fall back to the full attachment.
///
/// - Note: `viewProjection` follows the renderer's row-major convention consumed as
///   `simd_float4x4` (`Matrix4x4.metalSIMD`), matching ``MetalForwardLightTiling``'s `projectToPixel`.
enum ScreenProjectedBounds {
    /// The near-plane epsilon: a clip-space `w` at or below this is treated as at/behind the near
    /// plane. Matches ``MetalForwardLightTiling``'s `projectToPixel` guard so both paths agree on
    /// which bounds are unprojectable.
    static let nearPlaneEpsilon: Float = 0.0001

    /// A screen-space pixel rect in floating point, before inflation/clamping.
    struct PixelRect: Equatable {
        var minX: Float
        var maxX: Float
        var minY: Float
        var maxY: Float
    }

    /// Projects one world-space point to a screen pixel, or `nil` when it is at/behind the near plane
    /// or otherwise unprojectable. Mirrors ``MetalForwardLightTiling``'s `projectToPixel`.
    static func projectToPixel(
        _ point: Vector3,
        viewProjection: simd_float4x4,
        width: Float,
        height: Float
    ) -> SIMD2<Float>? {
        let clip = viewProjection * SIMD4<Float>(point.x, point.y, point.z, 1)
        guard clip.w.isFinite, clip.w > nearPlaneEpsilon else { return nil }

        let ndc = SIMD2<Float>(clip.x / clip.w, clip.y / clip.w)
        guard ndc.x.isFinite, ndc.y.isFinite else { return nil }
        return SIMD2<Float>(
            (ndc.x * 0.5 + 0.5) * width,
            (0.5 - ndc.y * 0.5) * height
        )
    }

    /// The screen-space pixel bounding rect of a world-space AABB's eight corners, or `nil` when any
    /// corner is at/behind the near plane (the projected rect would not conservatively contain the
    /// rasterized geometry).
    ///
    /// A perspective projection maps the AABB's triangles inside the convex hull of its projected
    /// corners **only while every corner is in front of the near plane**; if any corner straddles it,
    /// the projected 2D hull no longer bounds the rasterized pixels, so callers must fall back to the
    /// full attachment.
    static func pixelRect(
        ofAABB aabb: AxisAlignedBoundingBox,
        viewProjection: simd_float4x4,
        width: Float,
        height: Float
    ) -> PixelRect? {
        var minX = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude

        for corner in aabb.corners {
            guard let pixel = projectToPixel(
                corner,
                viewProjection: viewProjection,
                width: width,
                height: height
            ) else {
                return nil
            }
            minX = Swift.min(minX, pixel.x)
            maxX = Swift.max(maxX, pixel.x)
            minY = Swift.min(minY, pixel.y)
            maxY = Swift.max(maxY, pixel.y)
        }

        return PixelRect(minX: minX, maxX: maxX, minY: minY, maxY: maxY)
    }

    /// The screen-space pixel rect covering the union of `aabbs`, or `nil` when the set is empty, any
    /// element is missing (`nil`), or any element straddles the near plane. A `nil` result means the
    /// caller must fall back to the full attachment.
    static func unionPixelRect(
        ofAABBs aabbs: [AxisAlignedBoundingBox?],
        viewProjection: simd_float4x4,
        width: Float,
        height: Float
    ) -> PixelRect? {
        guard !aabbs.isEmpty else { return nil }

        var union: PixelRect?
        for aabb in aabbs {
            guard let aabb,
                  let rect = pixelRect(
                      ofAABB: aabb,
                      viewProjection: viewProjection,
                      width: width,
                      height: height
                  ) else {
                return nil
            }
            if var current = union {
                current.minX = Swift.min(current.minX, rect.minX)
                current.maxX = Swift.max(current.maxX, rect.maxX)
                current.minY = Swift.min(current.minY, rect.minY)
                current.maxY = Swift.max(current.maxY, rect.maxY)
                union = current
            } else {
                union = rect
            }
        }
        return union
    }

    /// Inflates `rect` by `inflatePixels` on every side, clamps it to `[0, width] × [0, height]`, and
    /// snaps to an integer ``MTLScissorRect``. Returns `nil` when the clamped rect has zero area (its
    /// intersection with the attachment is empty) — the caller then falls back to full-screen, which
    /// stays byte-identical because the skipped region produces no outline anyway.
    ///
    /// - Parameter inflatePixels: extra margin per side so the dilated outline edge is fully covered
    ///   (use `ceil(thicknessInPixels) + 1`).
    static func scissorRect(
        from rect: PixelRect,
        inflatePixels: Float,
        width: Int,
        height: Int
    ) -> MTLScissorRect? {
        guard rect.minX.isFinite, rect.maxX.isFinite, rect.minY.isFinite, rect.maxY.isFinite,
              rect.maxX >= rect.minX, rect.maxY >= rect.minY else {
            return nil
        }

        let widthF = Float(width)
        let heightF = Float(height)

        // Inflate outward, then clamp to the attachment. `floor` the min and `ceil` the max so the
        // integer rect fully contains the (inflated) floating-point rect — never shrinking coverage.
        let minXClamped = Swift.max(0, Swift.min(widthF, floor(rect.minX - inflatePixels)))
        let maxXClamped = Swift.max(0, Swift.min(widthF, ceil(rect.maxX + inflatePixels)))
        let minYClamped = Swift.max(0, Swift.min(heightF, floor(rect.minY - inflatePixels)))
        let maxYClamped = Swift.max(0, Swift.min(heightF, ceil(rect.maxY + inflatePixels)))

        let originX = Int(minXClamped)
        let originY = Int(minYClamped)
        let rectWidth = Int(maxXClamped) - originX
        let rectHeight = Int(maxYClamped) - originY
        guard rectWidth > 0, rectHeight > 0 else { return nil }

        // Defensive clamp so the rect always lies within the attachment (integer rounding can never
        // push it out given the clamps above, but Metal validation is unforgiving).
        let clampedWidth = Swift.min(rectWidth, width - originX)
        let clampedHeight = Swift.min(rectHeight, height - originY)
        guard clampedWidth > 0, clampedHeight > 0 else { return nil }

        return MTLScissorRect(x: originX, y: originY, width: clampedWidth, height: clampedHeight)
    }

    /// The inflated, clamped scissor rect covering the union of `aabbs`, or `nil` when the pass must
    /// fall back to full-screen (empty/missing bounds, near-plane straddle, or an empty intersection
    /// with the attachment). Convenience over ``unionPixelRect`` + ``scissorRect``.
    static func selectionScissorRect(
        forAABBs aabbs: [AxisAlignedBoundingBox?],
        viewProjection: simd_float4x4,
        inflatePixels: Float,
        width: Int,
        height: Int
    ) -> MTLScissorRect? {
        guard width > 0, height > 0,
              let union = unionPixelRect(
                  ofAABBs: aabbs,
                  viewProjection: viewProjection,
                  width: Float(width),
                  height: Float(height)
              ) else {
            return nil
        }
        return scissorRect(from: union, inflatePixels: inflatePixels, width: width, height: height)
    }
}
