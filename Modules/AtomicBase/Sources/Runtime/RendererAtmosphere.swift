// atomic-feature: environment.atmosphere

//
//  RendererAtmosphere.swift
//  AtomicBase
//
// Planetary atmospheric scattering — additive data model.
//
//

/// Physically-based planetary atmosphere parameters for Rayleigh/Mie single scattering.
///
/// Describes a spherical atmosphere shell (Rayleigh molecules + Mie aerosols + an ozone-like
/// absorption layer) around a planet centre. It is camera-agnostic: the renderer evaluates limb glow,
/// the day/night terminator, and aerial perspective from this profile plus the scene's directional
/// (sun) light. Distances are world-space scene units; colours/coefficients are linear and expressed
/// per world unit.
///
/// Defaults approximate an Earth-like atmosphere scaled so 1 world unit ≈ 1 km (ground 6360, top 6420),
/// but the values are unit-agnostic — scale `bottomRadius`/`topRadius`/scale heights to your scene.
///
/// - Note: This is the additive, default-off data model. Rendering is staged (see the engine contract);
///   until a host enables ``RendererAtmosphereSettings`` there is no visual change.
public struct AtmosphereProfile: Equatable, Sendable {
    /// Planet centre in world space. The atmosphere shell is spherical about this point.
    public var planetCenter: Vector3
    /// Ground radius (bottom of the atmosphere), world units. Clamped `> 0` and below ``topRadius``.
    public var bottomRadius: Float
    /// Top-of-atmosphere radius, world units. Clamped above ``bottomRadius``.
    public var topRadius: Float
    /// Rayleigh scattering coefficient (linear RGB, per world unit). Wavelength-dependent; the
    /// blue-biased default yields a blue daytime sky and reddened sunsets. Clamped non-negative.
    public var rayleighScattering: Vector3
    /// Rayleigh density scale height (world units): density decays as `exp(-altitude / scaleHeight)`.
    /// Clamped `> 0`.
    public var rayleighScaleHeight: Float
    /// Mie scattering coefficient (grey, per world unit) — the bright forward-scattered sun halo.
    /// Clamped non-negative.
    public var mieScattering: Float
    /// Mie absorption coefficient (per world unit); with scattering this forms Mie extinction.
    /// Clamped non-negative.
    public var mieAbsorption: Float
    /// Mie density scale height (world units). Clamped `> 0`.
    public var mieScaleHeight: Float
    /// Henyey-Greenstein anisotropy for Mie in `(-1, 1)`; positive favours forward scatter (sun halo).
    /// Clamped to `[-0.999, 0.999]`.
    public var mieAnisotropy: Float
    /// Ozone-like upper-layer absorption (linear RGB, per world unit). Deepens twilight blues. Clamped
    /// non-negative.
    public var ozoneAbsorption: Vector3
    /// Planet ground albedo used when accounting for light bounced off the surface. Clamped `0...1`.
    public var groundAlbedo: Vector3
    /// Overall scattered-radiance multiplier (atmosphere exposure compensation). Clamped `>= 0`.
    public var intensity: Float

    /// Creates a sanitized atmosphere profile.
    public init(
        planetCenter: Vector3 = Vector3(0, 0, 0),
        bottomRadius: Float = 6_360,
        topRadius: Float = 6_420,
        rayleighScattering: Vector3 = Vector3(0.0058, 0.0135, 0.0331),
        rayleighScaleHeight: Float = 8,
        mieScattering: Float = 0.004,
        mieAbsorption: Float = 0.0044,
        mieScaleHeight: Float = 1.2,
        mieAnisotropy: Float = 0.8,
        ozoneAbsorption: Vector3 = Vector3(0.00065, 0.00188, 0.00009),
        groundAlbedo: Vector3 = Vector3(0.1, 0.1, 0.1),
        intensity: Float = 1
    ) {
        let bottom = max(0.0001, bottomRadius)
        self.planetCenter = planetCenter
        self.bottomRadius = bottom
        // Float32 loses sub-unit precision at planetary radii (ULP near 6360 ≈ 5e-4), so a fixed
        // absolute epsilon can vanish; use a magnitude-relative floor to keep top strictly above bottom.
        self.topRadius = max(bottom + max(0.0001, bottom * 1e-4), topRadius)
        self.rayleighScattering = AtmosphereProfile.clampNonNegative(rayleighScattering)
        self.rayleighScaleHeight = max(0.0001, rayleighScaleHeight)
        self.mieScattering = max(0, mieScattering)
        self.mieAbsorption = max(0, mieAbsorption)
        self.mieScaleHeight = max(0.0001, mieScaleHeight)
        self.mieAnisotropy = max(-0.999, min(0.999, mieAnisotropy))
        self.ozoneAbsorption = AtmosphereProfile.clampNonNegative(ozoneAbsorption)
        self.groundAlbedo = AtmosphereProfile.clamp01(groundAlbedo)
        self.intensity = max(0, intensity)
    }

    /// Returns a re-clamped copy (public `var` fields can be mutated past their valid ranges).
    public func sanitized() -> AtmosphereProfile {
        AtmosphereProfile(
            planetCenter: planetCenter,
            bottomRadius: bottomRadius,
            topRadius: topRadius,
            rayleighScattering: rayleighScattering,
            rayleighScaleHeight: rayleighScaleHeight,
            mieScattering: mieScattering,
            mieAbsorption: mieAbsorption,
            mieScaleHeight: mieScaleHeight,
            mieAnisotropy: mieAnisotropy,
            ozoneAbsorption: ozoneAbsorption,
            groundAlbedo: groundAlbedo,
            intensity: intensity)
    }

    private static func clampNonNegative(_ v: Vector3) -> Vector3 {
        Vector3(max(0, v.x), max(0, v.y), max(0, v.z))
    }

    private static func clamp01(_ v: Vector3) -> Vector3 {
        Vector3(max(0, min(1, v.x)), max(0, min(1, v.y)), max(0, min(1, v.z)))
    }
}

/// Cache identity for atmosphere precomputation. World placement and exposure are deliberately absent:
/// translating a planet or changing light intensity does not alter its optical transport.
struct AtmosphereOpticalIdentity: Equatable, Sendable {
    var bottomRadius: Float
    var topRadius: Float
    var rayleighScattering: Vector3
    var rayleighScaleHeight: Float
    var mieScattering: Float
    var mieAbsorption: Float
    var mieScaleHeight: Float
    var mieAnisotropy: Float
    var ozoneAbsorption: Vector3
    var groundAlbedo: Vector3

    init(profile: AtmosphereProfile) {
        let profile = profile.sanitized()
        bottomRadius = profile.bottomRadius
        topRadius = profile.topRadius
        rayleighScattering = profile.rayleighScattering
        rayleighScaleHeight = profile.rayleighScaleHeight
        mieScattering = profile.mieScattering
        mieAbsorption = profile.mieAbsorption
        mieScaleHeight = profile.mieScaleHeight
        mieAnisotropy = profile.mieAnisotropy
        ozoneAbsorption = profile.ozoneAbsorption
        groundAlbedo = profile.groundAlbedo
    }
}

/// Renderer-level toggle + profile for planetary atmospheric scattering. Default disabled, so existing
/// scenes are unchanged. Mirrors the other `Renderer*Settings` structs.
public struct RendererAtmosphereSettings: Equatable, Sendable {
    /// Whether the atmosphere is evaluated. When `false`, output matches the no-atmosphere path exactly.
    public var isEnabled: Bool
    /// The atmosphere shell parameters.
    public var profile: AtmosphereProfile

    /// Creates atmosphere settings (default disabled).
    public init(isEnabled: Bool = false, profile: AtmosphereProfile = AtmosphereProfile()) {
        self.isEnabled = isEnabled
        self.profile = profile
    }

    /// Returns a sanitized copy (re-clamps the profile).
    public func sanitized() -> RendererAtmosphereSettings {
        RendererAtmosphereSettings(isEnabled: isEnabled, profile: profile.sanitized())
    }
}

extension RendererAtmosphereSettings {
    /// `FrameUniforms.atmosphereEnabledRadii` / `SkyUniforms`: x=enabled, y=bottom, z=top, w=intensity.
    var gpuEnabledRadii: SIMD4<Float> {
        SIMD4<Float>(isEnabled ? 1 : 0, profile.bottomRadius, profile.topRadius, profile.intensity)
    }
    /// rgb = Rayleigh scattering, w = Rayleigh scale height.
    var gpuRayleigh: SIMD4<Float> {
        SIMD4<Float>(profile.rayleighScattering.x, profile.rayleighScattering.y,
                     profile.rayleighScattering.z, profile.rayleighScaleHeight)
    }
    /// x = Mie scattering, y = Mie scale height, z = anisotropy, w = Mie extinction (scattering + absorption).
    var gpuMie: SIMD4<Float> {
        SIMD4<Float>(profile.mieScattering, profile.mieScaleHeight, profile.mieAnisotropy,
                     profile.mieScattering + profile.mieAbsorption)
    }
    /// rgb = ozone-like absorption, w = atmosphere shell thickness.
    var gpuOzone: SIMD4<Float> {
        SIMD4<Float>(profile.ozoneAbsorption.x, profile.ozoneAbsorption.y,
                     profile.ozoneAbsorption.z, profile.topRadius - profile.bottomRadius)
    }
    /// xyz = planet center (world), w unused.
    var gpuPlanetCenter: SIMD4<Float> {
        SIMD4<Float>(profile.planetCenter.x, profile.planetCenter.y, profile.planetCenter.z, 0)
    }
}
