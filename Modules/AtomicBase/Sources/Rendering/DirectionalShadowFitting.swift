//
//  DirectionalShadowFitting.swift
//  AtomicBase
//

import Foundation
import simd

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

    /// The farthest camera depth (distance along `cameraForward` from `cameraPosition`) the cascades
    /// must cover so that every shadow of `casterBounds` that can land on `receiverBounds` is mapped.
    ///
    /// A caster's shadow reaches past the caster itself: a standing figure lit from the front throws
    /// its shadow on the floor behind it. The reach is therefore the caster box swept along the light
    /// until each corner's ray passes the receiver box's first far face (beyond it no shadow can land
    /// on a receiver, whether or not that particular ray hits one), clipped to the receiver box and
    /// unioned with the caster box. Clipping keeps the reach tight: a shadow cannot fall beyond the
    /// receivers. Without receivers (or with the light leading away from them) the caster box alone
    /// decides, as before.
    ///
    /// - Parameter lightDirection: The direction the light travels.
    static func shadowReach(casterBounds: AxisAlignedBoundingBox,
                            receiverBounds: AxisAlignedBoundingBox?,
                            lightDirection: Vector3,
                            cameraPosition: Vector3,
                            cameraForward: Vector3) -> Float {
        func depth(_ point: Vector3) -> Float { Vector3.dot(point - cameraPosition, cameraForward) }
        var reach = casterBounds.corners.map(depth).max() ?? 0
        guard let receivers = receiverBounds else { return reach }
        let direction = sanitizedDirection(lightDirection)
        var swept = casterBounds
        var reachesReceivers = false
        for corner in casterBounds.corners {
            guard let exit = Self.exitDistance(from: corner, along: direction, through: receivers) else { continue }
            let landing = corner + direction * exit
            swept = swept.union(AxisAlignedBoundingBox(min: landing, max: landing))
            reachesReceivers = true
        }
        guard reachesReceivers else { return reach }
        let low = Vector3(max(swept.min.x, receivers.min.x), max(swept.min.y, receivers.min.y),
                          max(swept.min.z, receivers.min.z))
        let high = Vector3(min(swept.max.x, receivers.max.x), min(swept.max.y, receivers.max.y),
                           min(swept.max.z, receivers.max.z))
        guard low.x <= high.x, low.y <= high.y, low.z <= high.z else { return reach }
        for corner in AxisAlignedBoundingBox(min: low, max: high).corners {
            reach = max(reach, depth(corner))
        }
        return reach
    }

    /// The nearest and farthest camera depth (distance along `cameraForward` from `cameraPosition`) of
    /// the part of `bounds` inside the camera's frustum, or `nil` when they do not meet.
    ///
    /// Every pixel that samples the shadows shows a receiver, so the cascades need to reach no
    /// farther than the farthest visible receiver point. The receivers' box alone over-reaches by far
    /// whenever the camera looks down at a large scene: a town a few kilometres across seen from 60 m
    /// up has receivers out to its far edge, while the view ends where its lowest rays meet the ground
    /// a couple of hundred metres away. The box clipped to the frustum ends there too. The depth is
    /// linear, so its extremes over that convex intersection lie at its vertices: the corners of either
    /// shape inside the other and the crossings of either shape's edges with the other's faces.
    static func visibleDepthRange(frustumCorners: [Vector3], cameraPosition: Vector3, cameraForward: Vector3,
                                  bounds: AxisAlignedBoundingBox) -> ClosedRange<Float>? {
        guard frustumCorners.count == 8 else { return nil }
        let frustum = frustumCorners.map { SIMD3<Float>($0.x, $0.y, $0.z) }
        let low = SIMD3<Float>(bounds.min.x, bounds.min.y, bounds.min.z)
        let high = SIMD3<Float>(bounds.max.x, bounds.max.y, bounds.max.z)
        let box = bounds.corners.map { SIMD3<Float>($0.x, $0.y, $0.z) }
        // Faces of the frustum (corner order: see `frustumCornersWorld`), each as an outward plane.
        let centroid = frustum.reduce(SIMD3<Float>.zero, +) / 8
        let faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 3, 7, 4], [1, 2, 6, 5], [0, 1, 5, 4], [3, 2, 6, 7]]
        var planes = [(normal: SIMD3<Float>, offset: Float)]()
        for face in faces {
            let a = frustum[face[0]], b = frustum[face[1]], c = frustum[face[2]], d = frustum[face[3]]
            // The larger of two diagonals' cross products: a face can be degenerate on one side.
            var normal = simd_cross(c - a, d - b)
            guard simd_length(normal) > 1e-12 else { continue }
            normal = simd_normalize(normal)
            var offset = simd_dot(normal, a)
            if simd_dot(normal, centroid) > offset { normal = -normal; offset = -offset }
            planes.append((normal, offset))
        }
        let scale = max(simd_reduce_max(simd_abs(frustum.reduce(SIMD3<Float>.zero) { simd_max($0, simd_abs($1)) })), 1)
        let tolerance = scale * 1e-5
        func inFrustum(_ p: SIMD3<Float>) -> Bool { planes.allSatisfy { simd_dot($0.normal, p) - $0.offset <= tolerance } }
        func inBox(_ p: SIMD3<Float>) -> Bool {
            all(p .>= low - SIMD3(repeating: tolerance)) && all(p .<= high + SIMD3(repeating: tolerance))
        }
        var points = frustum.filter(inBox) + box.filter(inFrustum)
        // Frustum edges against the box's six planes.
        let frustumEdges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for (i, j) in frustumEdges {
            let a = frustum[i], b = frustum[j]
            for axis in 0..<3 {
                for value in [low[axis], high[axis]] {
                    let span = b[axis] - a[axis]
                    guard abs(span) > 1e-12 else { continue }
                    let t = (value - a[axis]) / span
                    guard t >= 0, t <= 1 else { continue }
                    let p = a + (b - a) * t
                    if inBox(p) { points.append(p) }
                }
            }
        }
        // Box edges against the frustum's planes.
        let boxEdges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        for (i, j) in boxEdges {
            let a = box[i], b = box[j]
            for plane in planes {
                let da = simd_dot(plane.normal, a) - plane.offset, db = simd_dot(plane.normal, b) - plane.offset
                guard (da < 0) != (db < 0) else { continue }
                let p = a + (b - a) * (da / (da - db))
                if inFrustum(p) { points.append(p) }
            }
        }
        guard !points.isEmpty else { return nil }
        let eye = SIMD3<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z)
        let forward = SIMD3<Float>(cameraForward.x, cameraForward.y, cameraForward.z)
        let depths = points.map { simd_dot($0 - eye, forward) }
        return depths.min()!...depths.max()!
    }

    /// Distance along `direction` from `origin` to the first far face of `box` the ray crosses: past
    /// it the ray cannot be inside the box, whether or not it ever entered. `nil` when that face lies
    /// behind the origin, or the ray runs parallel to a slab it is outside of.
    static func exitDistance(from origin: Vector3, along direction: Vector3,
                             through box: AxisAlignedBoundingBox) -> Float? {
        var exit = Float.greatestFiniteMagnitude
        let o = [origin.x, origin.y, origin.z], d = [direction.x, direction.y, direction.z]
        let lo = [box.min.x, box.min.y, box.min.z], hi = [box.max.x, box.max.y, box.max.z]
        for axis in 0..<3 {
            if abs(d[axis]) < 1e-8 {
                if o[axis] < lo[axis] || o[axis] > hi[axis] { return nil }
                continue
            }
            exit = min(exit, ((d[axis] > 0 ? hi[axis] : lo[axis]) - o[axis]) / d[axis])
        }
        return exit >= 0 && exit < .greatestFiniteMagnitude ? exit : nil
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
        var window: DirectionalShadowWindow

        var viewProjection: Matrix4x4 { window.viewProjection }
        var worldUnitsPerTexel: Float { window.unitsPerTexel }
    }

    ///
    /// `radius`, when given and at least the slice's own bounding radius, sets the window's size
    /// instead: a caller keeps a cascade's texel size from frame to frame with it (see
    /// ``fitCascades(inverseViewProjection:cameraNear:cameraFar:reach:casterBounds:lightDirection:mapSize:count:lambda:history:)``).
    /// `depthRange`, the one used on the previous frame, is kept the same way while it still holds
    /// the slice and the casters (``stableDepthRange(_:previous:)``).
    static func fitStableCascade(sliceCorners: [Vector3],
                                 casterBounds: AxisAlignedBoundingBox,
                                 lightDirection: Vector3,
                                 mapSize: Int,
                                 radius fixedRadius: Float? = nil,
                                 depthRange keptDepthRange: ClosedRange<Float>? = nil) -> CascadeFit? {
        guard !sliceCorners.isEmpty, mapSize > 0 else { return nil }
        let direction = sanitizedDirection(lightDirection)

        var center = Vector3(0, 0, 0)
        for corner in sliceCorners { center = center + corner }
        center = center * (1 / Float(sliceCorners.count))
        var radius: Float = 0.01
        for corner in sliceCorners { radius = max(radius, (corner - center).length()) }
        // Quantize the radius so tiny per-frame changes don't resize the map (also reduces shimmer).
        radius = max(ceilf(radius * 16) / 16, fixedRadius ?? 0)

        // The light frame is fixed in the world (it looks along the light at the world origin) and the
        // window's edges sit on whole texels of it, so the map's texel grid stays fixed in the world
        // while the slice moves: shadow edges do not crawl, and texels drawn on an earlier frame keep
        // their meaning (`DirectionalShadowWindow`).
        //
        // The window is one texel wider than the slice on each side (`mapSize - 2` texels span the
        // slice diameter), so the at-most-half-texel shift the rounding introduces never pushes the
        // slice out of the map.
        let view = DirectionalShadowWindow.view(lightDirection: direction)
        let centerLS = view * Vector4(center.x, center.y, center.z, 1)
        let gridTexels = Float(max(mapSize - 2, 1))
        let unitsPerTexel = (2 * radius) / gridTexels
        let halfTexels = Float(mapSize) / 2
        let origin = SIMD2<Int>(Int((centerLS.x / unitsPerTexel - halfTexels).rounded()),
                                Int((centerLS.y / unitsPerTexel - halfTexels).rounded()))

        // Far past the slice; near pulled back to the casters toward the light. Depth is measured
        // from the light frame's eye, a metre from the world origin, so either end may be negative:
        // an orthographic projection does not mind, and clamping would clip casters out of the map.
        let casterLS = casterBounds.transformed(by: view)
        let pad = max(radius * 0.05, 0.1)
        let near = -casterLS.max.z - pad
        let far = max(near + 0.5, -centerLS.z + radius + pad)
        let depthRange = stableDepthRange(near...far, previous: keptDepthRange)

        return CascadeFit(window: DirectionalShadowWindow(
            lightDirection: direction, unitsPerTexel: unitsPerTexel, mapSize: mapSize, origin: origin,
            depthRange: depthRange))
    }

    /// Room a re-fitted depth range leaves at each end, as a fraction of the needed range.
    static let depthRangeHeadroom: Float = 0.25
    /// How many times the needed range a kept one may span before it re-fits smaller.
    static let depthRangeShrinkLimit: Float = 4

    /// The depth range to use for a needed one, given the one used on the previous frame: the kept
    /// one while the needed one fits in it and it spans less than ``depthRangeShrinkLimit`` times as
    /// much; otherwise the needed one widened by ``depthRangeHeadroom`` at each end. A cascade's
    /// depths stay valid from frame to frame only while its range does
    /// (``DirectionalShadowWindow/sharesGrid(with:)``), and the slice's far end moves with the camera.
    static func stableDepthRange(_ needed: ClosedRange<Float>,
                                 previous: ClosedRange<Float>?) -> ClosedRange<Float> {
        let length = needed.upperBound - needed.lowerBound
        if let previous, previous.lowerBound <= needed.lowerBound, previous.upperBound >= needed.upperBound,
           previous.upperBound - previous.lowerBound <= length * depthRangeShrinkLimit {
            return previous
        }
        let room = length * depthRangeHeadroom
        return (needed.lowerBound - room)...(needed.upperBound + room)
    }

    // MARK: - Cascades that keep their size

    /// What one view's cascades keep from frame to frame, so that they keep their size while the
    /// camera moves (see ``stableExtent(_:previous:)``). Empty for the first frame.
    struct CascadeHistory: Equatable, Sendable {
        /// The distance the cascades last covered along the view.
        var shadowFar: Float?
        /// Each cascade's last radius.
        var radii: [Float] = []
        /// Each cascade's last window, whose depth range and storage anchor the next frame keeps
        /// while they still fit.
        var windows: [DirectionalShadowWindow] = []
    }

    /// The directional cascades of one frame.
    struct CascadeLayout {
        var windows: [DirectionalShadowWindow] = []
        var viewProjections: [Matrix4x4] = []
        /// Far view depth of each cascade, for the shader's cascade choice.
        var splitDepths: [Float] = []
        var texelWorldSizes: [Float] = []
    }

    /// Fits `count` cascades over the camera's frustum, from its near plane out to `reach` (the
    /// farthest shadow along the view, see ``shadowReach(casterBounds:receiverBounds:lightDirection:cameraPosition:cameraForward:)``)
    /// or the far plane, split by `lambda` (see ``cascadeSplitDistances(near:far:count:lambda:)``).
    ///
    /// The reach changes a little whenever the camera moves or turns, and with it every split and
    /// every cascade's size. A cascade's texel grid stays fixed in the world only while its texels keep
    /// their world size: when the size changes, the grid slides under the scene by up to a texel or
    /// more, every shadow edge moves, and the shadows of thin casters come and go — the flicker of a
    /// moving camera. So the covered distance and each cascade's radius keep their last value while it
    /// still fits (``stableExtent(_:previous:)``), in `history`, and change only in rare discrete steps.
    static func fitCascades(inverseViewProjection: Matrix4x4,
                            cameraNear: Float,
                            cameraFar: Float,
                            reach: Float,
                            casterBounds: AxisAlignedBoundingBox,
                            lightDirection: Vector3,
                            mapSize: Int,
                            count: Int,
                            lambda: Float,
                            wraps: Bool = false,
                            history: inout CascadeHistory) -> CascadeLayout {
        let near = max(cameraNear, 0.001)
        let far = max(cameraFar, near + 1)
        let neededFar = max(reach + 0.5, near + 1)
        let coveredFar = stableExtent(neededFar, previous: history.shadowFar)
        history.shadowFar = coveredFar
        let shadowFar = min(far, coveredFar)
        let splits = cascadeSplitDistances(near: near, far: shadowFar, count: count, lambda: lambda)
        let frustumCorners = frustumCornersWorld(inverseViewProjection: inverseViewProjection)
        if history.radii.count != count { history.radii = Array(repeating: 0, count: count) }

        var layout = CascadeLayout()
        var sliceNear = near
        for index in 0..<count {
            let sliceFar = splits[index]
            let sliceCorners = frustumSliceCorners(frustumCorners: frustumCorners, near: near, far: far,
                                                   sliceNear: sliceNear, sliceFar: sliceFar)
            let previous = history.radii[index] > 0 ? history.radii[index] : nil
            let radius = stableExtent(boundingRadius(of: sliceCorners), previous: previous)
            history.radii[index] = radius
            let kept = index < history.windows.count ? history.windows[index] : nil
            let fit = fitStableCascade(sliceCorners: sliceCorners, casterBounds: casterBounds,
                                       lightDirection: lightDirection, mapSize: mapSize, radius: radius,
                                       depthRange: kept?.depthRange)
            if var window = fit?.window {
                // A wrapping map keeps storing its grid around the same texel for as long as the grid
                // lasts, so a moving window finds the texels it already drew where they were.
                if wraps, let kept, kept.sharesGrid(with: window) {
                    window.anchor = kept.anchor
                }
                layout.windows.append(window)
            }
            layout.viewProjections.append(fit?.viewProjection ?? .identity())
            layout.texelWorldSizes.append(fit?.worldUnitsPerTexel ?? 1)
            layout.splitDepths.append(sliceFar)
            sliceNear = sliceFar
        }
        history.windows = layout.windows
        return layout
    }

    /// Steps per doubling on the ladder a kept extent is rounded up to.
    static let extentLadderSteps: Float = 8
    /// Room a re-fitted extent leaves to grow before it must re-fit again.
    static let extentHeadroom: Float = 1.08
    /// How far a needed extent may shrink below the kept one before the kept one re-fits smaller.
    static let extentShrinkLimit: Float = 0.7

    /// The extent to use for a needed extent `value`, given the one used on the previous frame: the
    /// previous one while `value` still fits in it and has not shrunk below ``extentShrinkLimit`` of
    /// it; otherwise the next step of a fixed geometric ladder (``extentLadderSteps`` per doubling) at
    /// least ``extentHeadroom`` above `value`. Never less than `value`.
    static func stableExtent(_ value: Float, previous: Float?) -> Float {
        if let previous, value <= previous, value >= previous * extentShrinkLimit {
            return previous
        }
        let rung = ceilf(log2f(max(value, 0.001) * extentHeadroom) * extentLadderSteps)
        return max(powf(2, rung / extentLadderSteps), value)
    }

    /// The radius of the sphere around a slice's corners that ``fitStableCascade(sliceCorners:casterBounds:lightDirection:mapSize:radius:)`` fits.
    static func boundingRadius(of corners: [Vector3]) -> Float {
        guard !corners.isEmpty else { return 0.01 }
        var center = Vector3(0, 0, 0)
        for corner in corners { center = center + corner }
        center = center * (1 / Float(corners.count))
        return corners.reduce(Float(0.01)) { max($0, ($1 - center).length()) }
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
