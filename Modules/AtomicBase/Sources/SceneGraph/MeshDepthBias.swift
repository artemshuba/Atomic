// atomic-feature: renderer.mesh_depth_bias

import Foundation

/// A rasterizer depth offset for one mesh, so a flat surface lying on or just above another — a
/// decal, a rug, a road marking — wins the depth test instead of fighting the surface under it.
///
/// Positive values pull the mesh's depth **toward the camera**; negative values push it away. The
/// offset is applied by the rasterizer (`MTLRenderCommandEncoder.setDepthBias`), so it moves only
/// the depth the mesh tests and writes, never its position, shading or silhouette. The value an
/// encoder receives is
///
///     offset = constant × r + slopeScale × maxSlope
///
/// where `r` is the depth buffer's smallest resolvable step at the primitive's depth and `maxSlope`
/// is the primitive's largest screen-space depth gradient (`max(|∂z/∂x|, |∂z/∂y|)`, normalized depth
/// per pixel). With the default 32-bit float depth buffer, `r` is `2⁻²⁴` (about `6e-8` of normalized
/// depth) for everything farther than twice the near plane.
///
/// The offset applies wherever the renderer writes or tests the mesh's camera depth: the forward
/// colour pass, its depth prepass, the section-cut cap fill and the motion-vector pass. Shadow maps
/// ignore it — their acne control is ``RendererShadowSettings`` — and ray tracing and the path
/// tracer, which have no depth buffer, ignore it too.
///
/// Choosing a value: the constant term resolves coplanar surfaces seen head-on, where the slope
/// term is near zero; the slope term resolves them at grazing angles, where the depth gradient is
/// large. ``decal`` is a starting point for coplanar or near-coplanar overlays. A real gap between
/// the surfaces needs proportionally more: in normalized depth, a gap of `g` world units at camera
/// distance `d` is about `g × near / d²` for a standard projection, so a fixed offset that bridges a
/// millimetre gap up close also reaches through thicker gaps farther away. Clamp it with ``clamp``
/// when a large slope term would carry the surface through real geometry at grazing angles.
public struct MeshDepthBias: Sendable, Hashable {
    /// No offset: the mesh draws at its true depth. The default for every mesh.
    public static let none = MeshDepthBias(constant: 0, slopeScale: 0)

    /// A starting point for coplanar overlays (decals, rugs, markings): one unit of slope plus a
    /// small constant for head-on views.
    public static let decal = MeshDepthBias(constant: decalConstant, slopeScale: decalSlopeScale)

    /// ``decal``'s constant term, in depth-buffer steps: enough for coplanar float depth head-on.
    private static let decalConstant: Float = 16

    /// ``decal``'s slope term, in multiples of the primitive's depth gradient per pixel.
    private static let decalSlopeScale: Float = 1

    /// Constant offset toward the camera, in steps of the depth buffer's resolution (`r` above).
    /// Non-finite values are stored as `0`.
    public var constant: Float {
        didSet { constant = Self.finite(constant) }
    }

    /// Slope-scaled offset toward the camera, in multiples of the primitive's depth gradient per
    /// pixel. Non-finite values are stored as `0`.
    public var slopeScale: Float {
        didSet { slopeScale = Self.finite(slopeScale) }
    }

    /// The largest offset magnitude, in normalized depth, or `0` for no limit. Bounds the slope term
    /// at grazing angles. Stored as a non-negative finite value.
    public var clamp: Float {
        didSet { clamp = Self.magnitude(clamp) }
    }

    /// Whether this bias leaves depth untouched.
    public var isNone: Bool { constant == 0 && slopeScale == 0 }

    /// Creates a bias. Positive `constant` and `slopeScale` pull the mesh toward the camera.
    ///
    /// - Parameters:
    ///   - constant: Constant term, in depth-buffer steps.
    ///   - slopeScale: Slope term, in multiples of the primitive's depth gradient per pixel.
    ///   - clamp: Largest offset magnitude in normalized depth; `0` (default) leaves it unbounded.
    public init(constant: Float, slopeScale: Float, clamp: Float = 0) {
        self.constant = Self.finite(constant)
        self.slopeScale = Self.finite(slopeScale)
        self.clamp = Self.magnitude(clamp)
    }

    private static func finite(_ value: Float) -> Float {
        value.isFinite ? value : 0
    }

    private static func magnitude(_ value: Float) -> Float {
        value.isFinite ? abs(value) : 0
    }
}
