import simd

/// Renderer-level light-source visual: a depth-tested screen-space disc drawn
/// at the primary directional light's true angular size, plus an HDR radial glare/halo that the
/// existing mip-chain bloom feathers naturally (no dedicated blur pass).
///
/// This is a renderer-level setting keyed to the *primary* (first) directional light collected for the
/// frame — per-``LightComponent`` attachment is intentionally out of scope for this first slice. The
/// visual is generic for any star or strong light; nothing here is Sun-specific.
///
/// Default disabled, so existing scenes are byte-for-byte unchanged. Mirrors the other
/// `Renderer*Settings` structs.
public struct RendererLightVisualSettings: Equatable, Sendable {
    /// Whether the light-source visual is drawn. When `false`, the frame's output is identical to the
    /// no-visual path (the pass is skipped entirely).
    public var isEnabled: Bool
    /// Full angular diameter of the disc, in **radians**, as seen from the camera. Independent of
    /// distance (the light is treated as being at infinity along its direction). The Sun and Moon are
    /// both ≈0.53° ≈ 0.00925 rad. Clamped to `0.00001...3.14159` (a hair above zero up to a hemisphere).
    public var angularDiameter: Float
    /// Linear-RGB HDR color of the disc body. Values above one are expected — the disc is drawn into
    /// HDR scene color before tone mapping so bloom can pick it up. Clamped to be non-negative.
    public var discColor: Vector3
    /// Multiplier for the surrounding glare/halo. The glare color is `discColor * glareIntensity`, so
    /// its HDR energy drives bloom. `0` disables the halo (bare disc only). Clamped to `0...64`.
    public var glareIntensity: Float
    /// Radial falloff exponent of the glare outside the disc: larger values make a tighter halo, smaller
    /// values a broader one. Clamped to `0.25...16`.
    public var glareFalloff: Float

    /// Creates sanitized light-visual settings (default disabled).
    public init(
        isEnabled: Bool = false,
        angularDiameter: Float = 0.00925,
        discColor: Vector3 = Vector3(1, 1, 1),
        glareIntensity: Float = 4,
        glareFalloff: Float = 3
    ) {
        self.isEnabled = isEnabled
        self.angularDiameter = max(0.00001, min(Float.pi, angularDiameter))
        self.discColor = Vector3(max(0, discColor.x), max(0, discColor.y), max(0, discColor.z))
        self.glareIntensity = max(0, min(64, glareIntensity))
        self.glareFalloff = max(0.25, min(16, glareFalloff))
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererLightVisualSettings {
        RendererLightVisualSettings(
            isEnabled: isEnabled,
            angularDiameter: angularDiameter,
            discColor: discColor,
            glareIntensity: glareIntensity,
            glareFalloff: glareFalloff
        )
    }
}

extension RendererLightVisualSettings {
    /// Half the angular diameter (the angular radius, radians) — the cosine of this is the disc edge.
    var angularRadius: Float { angularDiameter * 0.5 }
}
