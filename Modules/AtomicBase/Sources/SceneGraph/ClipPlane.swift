// atomic-feature: editor.clip_planes sweep

//
//  ClipPlane.swift
//  AtomicBase
//
//  Created by Artem Shuba on 03/07/2026.
//

import Foundation

/// An abstract world-space half-space that removes geometry on one side of a plane during raster
/// rendering (a "section cut"). The engine attaches no domain meaning — a host maps it to whatever
/// concept it needs (a horizontal architectural cut, an analytical slice, a reveal effect, …).
///
/// The plane is stored as the equation `dot(normal, p) - distance = 0`. A world point `p` is *kept*
/// when its ``signedDistance(to:)`` is `>= 0` (the side the ``normal`` points toward) and *culled*
/// (removed / cut away) when it is `< 0`. Geometry straddling the plane is cut at the plane and,
/// for closed meshes, filled with ``Scene/clipCapMaterial`` so the cut reads as a solid face rather
/// than a hollow shell.
///
/// - Note: `ClipPlane` is a pure value type with no renderer dependency; a host can construct and
///   compare it freely. Set it live on ``Scene/clipPlane`` — editing it needs no scene rebuild, and
///   under `.onDemand` rendering a ``requestRender()``-equivalent repaint applies the new cut.
public struct ClipPlane: Sendable, Equatable {
    /// A second plane that limits how far a ``ClipPlane`` cuts. With a bound, geometry is removed only
    /// where it lies on the culled side of both planes, so the cut takes away a wedge — for example
    /// only what is above a height *and* in front of a vertical plane — instead of everything beyond
    /// one plane. Its ``normal`` points toward the side it keeps whole.
    public struct Bound: Sendable, Equatable {
        /// Unit-length world-space normal, pointing toward the side the bound keeps whole.
        public var normal: Vector3
        /// Signed offset of the bound's plane along ``normal``, in world units.
        public var distance: Float

        /// Creates a bound from its equation coefficients; `normal` is normalized as for
        /// ``ClipPlane/init(normal:distance:)``.
        public init(normal: Vector3, distance: Float) {
            let length = normal.length()
            self.normal = length > 0 ? normal / length : normal
            self.distance = length > 0 ? distance / length : distance
        }

        /// Creates a bound from a point on its plane and a normal pointing toward the side it keeps
        /// whole.
        public init(point: Vector3, normal: Vector3) {
            let unit = normal.normalized()
            self.init(normal: unit, distance: Vector3.dot(unit, point))
        }

        /// Signed world-space distance from `point` to the bound's plane: `>= 0` on the side it keeps
        /// whole.
        public func signedDistance(to point: Vector3) -> Float {
            Vector3.dot(normal, point) - distance
        }

        /// The bound's equation packed as `(normal.x, normal.y, normal.z, -distance)`.
        public var equation: SIMD4<Float> {
            SIMD4<Float>(normal.x, normal.y, normal.z, -distance)
        }
    }

    /// Unit-length world-space plane normal. Points toward the *kept* half-space: geometry on the
    /// normal's side (``signedDistance(to:)`` `>= 0`) survives; the opposite side is cut away.
    public var normal: Vector3
    /// Signed plane offset along ``normal`` in world units: the plane is the set of points `p` with
    /// `dot(normal, p) == distance`. Equivalently the plane passes through `normal * distance` when
    /// `normal` is unit length.
    public var distance: Float
    /// Limits the cut to where geometry is also on the culled side of this second plane; `nil`
    /// (default) cuts everything on the culled side of this plane. Editing it is live, like the plane.
    public var bound: Bound?

    /// Creates a clip plane directly from its equation coefficients.
    ///
    /// The `normal` is normalized on construction so ``signedDistance(to:)`` returns a true world-space
    /// distance; a zero-length `normal` is left unchanged (the plane then keeps everything, matching a
    /// disabled cut).
    ///
    /// - Parameters:
    ///   - normal: World-space plane normal pointing toward the kept half-space.
    ///   - distance: Signed offset of the plane along `normal`, in world units.
    public init(normal: Vector3, distance: Float) {
        let length = normal.length()
        if length > 0 {
            self.normal = normal / length
            self.distance = distance / length
        } else {
            self.normal = normal
            self.distance = distance
        }
    }

    /// Creates a clip plane from a point on the plane and a normal pointing toward the kept side.
    ///
    /// - Parameters:
    ///   - point: Any world-space point lying on the plane.
    ///   - normal: World-space plane normal pointing toward the kept half-space (normalized on
    ///     construction).
    public init(point: Vector3, normal: Vector3) {
        let unit = normal.normalized()
        self.init(normal: unit, distance: Vector3.dot(unit, point))
    }

    /// Signed world-space distance from `point` to the plane: `>= 0` on the kept side (toward
    /// ``normal``), `< 0` on the culled side. Magnitude is the true distance when ``normal`` is unit
    /// length (guaranteed by the initializers).
    public func signedDistance(to point: Vector3) -> Float {
        Vector3.dot(normal, point) - distance
    }

    /// The signed distance of `point` from the cut: `>= 0` where it survives, `< 0` where it is cut
    /// away. Without a ``bound`` this is ``signedDistance(to:)``; with one, the larger of the two
    /// planes' distances, so a point survives on the kept side of either.
    public func cutDistance(to point: Vector3) -> Float {
        let main = signedDistance(to: point)
        return bound.map { max(main, $0.signedDistance(to: point)) } ?? main
    }

    /// Whether `point` survives the cut: it is on the kept side of the plane, or of its ``bound``.
    public func keeps(_ point: Vector3) -> Bool {
        cutDistance(to: point) >= 0
    }

    /// The plane equation packed as `(normal.x, normal.y, normal.z, -distance)`, so a fragment's
    /// keep test is `dot(equation, float4(worldPos, 1)) >= 0`. Used to upload the plane to the GPU.
    public var equation: SIMD4<Float> {
        SIMD4<Float>(normal.x, normal.y, normal.z, -distance)
    }

    /// The ``bound``'s equation for the GPU, `.zero` without a bound. Shaders keep a fragment when
    /// `max(dot(equation, p), dot(boundEquation, p)) >= 0`, reading a zero bound as none.
    public var boundEquation: SIMD4<Float> {
        bound?.equation ?? .zero
    }
}

/// The flat fill drawn over the exposed cut face of a closed mesh sliced by a ``ClipPlane``. A matte
/// solid color is intentionally the whole model for v1 — the cut reads as filled plaster/plastic
/// rather than a hollow shell, without a full ``Material``. One scene-level cap
/// (``Scene/clipCapMaterial``) covers every clipped mesh; per-mesh cap overrides are not modeled.
public struct ClipCapMaterial: Sendable, Equatable {
    /// Cap fill color in the encoding given by ``colorEncoding``.
    public var color: Vector3
    /// How ``color`` is interpreted. `.sRGB` (default) matches authored material colors; `.linear`
    /// passes the value straight to the shader.
    public var colorEncoding: ColorEncoding

    /// A neutral matte cap suitable as a default section-cut fill.
    public static let `default` = ClipCapMaterial(color: Vector3(0.78, 0.76, 0.72))

    /// Creates a cap material from a solid fill color.
    ///
    /// - Parameters:
    ///   - color: Cap fill color.
    ///   - colorEncoding: Interpretation of `color` (default `.sRGB`).
    public init(color: Vector3, colorEncoding: ColorEncoding = .sRGB) {
        self.color = color
        self.colorEncoding = colorEncoding
    }

    /// The cap color in linear space, ready to hand to the shader.
    public var linearColor: Vector3 {
        colorEncoding.decodeToLinear(color)
    }
}
