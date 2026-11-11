//
//  DirectionalShadowFitting.swift
//  AtomicBase
//

import Foundation

/// Backend-neutral math for fitting a directional light's orthographic shadow frustum to a
/// region of the world. Extracted from `MetalShadowPass` so it can be unit-tested directly and
/// reused per-cascade once cascaded shadow maps land: each cascade fits the same way, to a slice
/// of the camera frustum instead of to the whole scene.
enum DirectionalShadowFitting {

    // MARK: - Cascaded shadow maps

    /// The 8 world-space corners of a camera frustum given the inverse of its view-projection.
    /// Order: 4 near-plane corners (NDC z = 0) then 4 far-plane corners (NDC z = 1), each going
    /// (-,-), (+,-), (+,+), (-,+) in NDC xy — so corner `i` and corner `i+4` share a frustum edge.
    static func frustumCornersWorld(inverseViewProjection: Matrix4x4) -> [Vector3] {
        let ndc: [(Float, Float, Float)] = [
            (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
            (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)
        ]
        return ndc.map { corner in
            let p = inverseViewProjection * Vector4(corner.0, corner.1, corner.2, 1)
            let w = abs(p.w) > 1e-6 ? p.w : 1
            return Vector3(p.x / w, p.y / w, p.z / w)
        }
    }

    /// Far view-space distances of each cascade across `[near, far]`, blending logarithmic and
    /// uniform splits by `lambda` (0 = uniform spacing, 1 = logarithmic). Returns `count`
    /// increasing distances; the last equals `far`. Logarithmic spacing packs resolution near the
    /// camera, which is what keeps zoomed-in shadows crisp.
    static func cascadeSplitDistances(near: Float, far: Float, count: Int, lambda: Float) -> [Float] {
        guard count > 0, far > near else { return [max(far, near)] }
        let n = max(near, 0.0001)
        let blend = max(0, min(1, lambda))
        return (1...count).map { i in
            let p = Float(i) / Float(count)
            let logSplit = n * powf(far / n, p)
            let uniformSplit = n + (far - n) * p
            return blend * logSplit + (1 - blend) * uniformSplit
        }
    }

    /// Corners of the frustum sub-slice between view-space distances `[sliceNear, sliceFar]`,
    /// found by interpolating along the frustum's near→far edges (a point at view depth `d` sits a
    /// linear fraction `(d - near)/(far - near)` along each edge). Returns 8 corners like
    /// `frustumCornersWorld` — 4 at the slice near, 4 at the slice far.
    static func frustumSliceCorners(frustumCorners: [Vector3], near: Float, far: Float,
                                    sliceNear: Float, sliceFar: Float) -> [Vector3] {
        guard frustumCorners.count == 8, far > near else { return frustumCorners }
        let tNear = (sliceNear - near) / (far - near)
        let tFar = (sliceFar - near) / (far - near)
        var corners: [Vector3] = []
        corners.reserveCapacity(8)
        for t in [tNear, tFar] {
            for i in 0..<4 {
                let nearCorner = frustumCorners[i]
                let farCorner = frustumCorners[i + 4]
                corners.append(nearCorner + (farCorner - nearCorner) * t)
            }
        }
        return corners
    }

    /// Fits a stabilized directional shadow ortho around a camera frustum slice. Uses the slice's
    /// bounding sphere (rotation-invariant, so the map doesn't resize as the camera yaws) and keeps
    /// the map's texel grid anchored to the world (a world point stays on the same sub-texel position
    /// as the camera pans or turns, so edges don't crawl) — together these kill shadow-edge shimmer.
    /// The window spans the sphere's diameter plus one texel per side. The near plane is pulled back
    /// toward the light to `casterBounds` so casters outside the slice still render into the map.
    /// A fitted cascade: its light view-projection plus the world size one shadow-map texel covers,
    /// which the shader uses to keep the penumbra constant across cascades and to size normal bias.
    struct CascadeFit {
        var viewProjection: Matrix4x4
        var worldUnitsPerTexel: Float
    }

    static func fitStableCascade(sliceCorners: [Vector3],
                                 casterBounds: AxisAlignedBoundingBox,
                                 lightDirection: Vector3,
                                 mapSize: Int) -> CascadeFit? {
        guard !sliceCorners.isEmpty, mapSize > 0 else { return nil }
        let direction = sanitizedDirection(lightDirection)

        var center = Vector3(0, 0, 0)
        for corner in sliceCorners { center = center + corner }
        center = center * (1 / Float(sliceCorners.count))
        var radius: Float = 0.01
        for corner in sliceCorners { radius = max(radius, (corner - center).length()) }
        // Quantize the radius so tiny per-frame changes don't resize the map (also reduces shimmer).
        radius = ceilf(radius * 16) / 16

        let up = abs(Vector3.dot(direction, Vector3(0, 1, 0))) > 0.92
            ? Vector3(0, 0, 1)
            : Vector3(0, 1, 0)
        let eye = center - direction * (radius * 2 + 1)
        let view = Matrix4x4.lookAt(eye: eye, target: center, up: up)

        // The map's texel grid must stay fixed in the world while the slice moves. The view is built
        // around the slice centre, so the centre itself is always at light-space (0, 0) and snapping
        // it does nothing — the grid must instead be anchored to a fixed world point. The view's
        // rotation depends only on the light direction, so the world origin's light-space position
        // moves exactly with the eye; the projection window's edge is placed a whole number of
        // texels from it.
        //
        // The window is one texel wider than the slice on each side (`mapSize - 2` texels span the
        // slice diameter), so the at-most-half-texel shift the rounding introduces never pushes the
        // slice out of the map.
        let centerLS4 = view * Vector4(center.x, center.y, center.z, 1)
        let centerLS = Vector3(centerLS4.x, centerLS4.y, centerLS4.z)
        let gridTexels = Float(max(mapSize - 2, 1))
        let unitsPerTexel = (2 * radius) / gridTexels
        let halfWidth = unitsPerTexel * Float(mapSize) / 2
        let originLS4 = view * Vector4(0, 0, 0, 1)
        func snappedMinimum(center: Float, origin: Float) -> Float {
            origin - ((origin - (center - halfWidth)) / unitsPerTexel).rounded() * unitsPerTexel
        }
        let left = snappedMinimum(center: centerLS.x, origin: originLS4.x)
        let bottom = snappedMinimum(center: centerLS.y, origin: originLS4.y)

        // Far tight to the slice; near pulled back to the casters toward the light. The near plane
        // may go negative: the eye sits only `radius * 2 + 1` from the slice, so a caster higher
        // above the slice than that (a roof slab over a near cascade) lies behind the eye — for an
        // orthographic projection that's fine, and clamping here would clip it out of the map and
        // silently drop its shadow.
        let casterLS = casterBounds.transformed(by: view)
        let pad = max(radius * 0.05, 0.1)
        let near = -casterLS.max.z - pad
        let far = max(near + 0.5, -centerLS.z + radius + pad)

        let projection = orthographic(left: left, right: left + 2 * halfWidth,
                                      bottom: bottom, top: bottom + 2 * halfWidth,
                                      near: near, far: far)
        return CascadeFit(viewProjection: projection * view, worldUnitsPerTexel: unitsPerTexel)
    }

    /// Normalizes a light direction, falling back to straight down for a degenerate vector.
    static func sanitizedDirection(_ direction: Vector3) -> Vector3 {
        let normalized = direction.normalized()
        return normalized.length() > 0.0001 ? normalized : Vector3(0, -1, 0)
    }

    /// Row-major orthographic projection mapping `[near, far]` into Metal's `z ∈ [0, 1]` clip range.
    static func orthographic(
        left: Float, right: Float,
        bottom: Float, top: Float,
        near: Float, far: Float
    ) -> Matrix4x4 {
        let width = max(right - left, 0.001)
        let height = max(top - bottom, 0.001)
        let depth = max(far - near, 0.001)
        return Matrix4x4([
            2 / width, 0, 0, -(right + left) / width,
            0, 2 / height, 0, -(top + bottom) / height,
            0, 0, -1 / depth, -near / depth,
            0, 0, 0, 1
        ])
    }
}
