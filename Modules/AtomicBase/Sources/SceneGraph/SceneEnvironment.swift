import Foundation

/// A gradient sky drawn behind the scene: `zenith` overhead, `horizon` at eye level,
/// `ground` below, plus a soft sun glow toward `sunDirection`. Colours are authored in
/// `colorEncoding` and decoded to linear by the renderer. Cheap, asset-free, and the
/// default background; a loaded HDR environment can replace it later.
public struct ProceduralSky: Sendable, Equatable {
    /// Color sampled near the top of the sky dome.
    public var zenithColor: Vector3
    /// Color sampled near the horizon.
    public var horizonColor: Vector3
    /// Color sampled below the horizon.
    public var groundColor: Vector3
    /// Encoding used by authored sky colors.
    public var colorEncoding: ColorEncoding
    /// Direction *toward* the sun (need not be normalized).
    public var sunDirection: Vector3
    /// Linear RGB sun glow color.
    public var sunColor: Vector3
    /// Non-negative sun glow intensity.
    public var sunIntensity: Float
    /// Glow tightness — higher is a smaller, sharper sun disc.
    public var sunGlowExponent: Float

    /// Creates a procedural sky descriptor.
    public init(
        zenithColor: Vector3 = Vector3(0.28, 0.48, 0.80),
        horizonColor: Vector3 = Vector3(0.80, 0.86, 0.92),
        groundColor: Vector3 = Vector3(0.58, 0.56, 0.52),
        colorEncoding: ColorEncoding = .sRGB,
        sunDirection: Vector3 = Vector3(-0.5, 1.0, -0.35),
        sunColor: Vector3 = Vector3(1.0, 0.95, 0.85),
        sunIntensity: Float = 0.4,
        sunGlowExponent: Float = 600
    ) {
        self.zenithColor = zenithColor
        self.horizonColor = horizonColor
        self.groundColor = groundColor
        self.colorEncoding = colorEncoding
        self.sunDirection = sunDirection
        self.sunColor = sunColor
        self.sunIntensity = max(0, sunIntensity)
        self.sunGlowExponent = max(1, sunGlowExponent)
    }
}

/// Background source rendered behind scene geometry.
public enum SceneBackground: Sendable, Equatable {
    case rendererDefault
    case color(Vector3, colorEncoding: ColorEncoding = .sRGB)
    case proceduralSky(ProceduralSky)
}

/// A simple constant-color indirect lighting term used when no image-based lighting is present.
public struct SceneEnvironmentLighting: Sendable, Equatable {
    /// Authored indirect-light RGB color.
    public var color: Vector3
    /// Encoding used by ``color``.
    public var colorEncoding: ColorEncoding
    /// Non-negative scale of the indirect contribution.
    public var intensity: Float

    /// Creates constant-color scene lighting.
    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        intensity: Float = 0
    ) {
        self.color = color
        self.colorEncoding = colorEncoding
        self.intensity = max(0, intensity)
    }
}

/// Image-based lighting parameters: separate diffuse (irradiance) and specular (reflection) tints
/// and intensities. When present, the renderer uses this in place of ``SceneEnvironmentLighting``.
public struct SceneImageBasedLighting: Sendable, Equatable {
    /// Diffuse irradiance tint.
    public var diffuseColor: Vector3
    /// Specular reflection tint.
    public var specularColor: Vector3
    /// Encoding used by ``diffuseColor`` and ``specularColor``.
    public var colorEncoding: ColorEncoding
    /// Non-negative diffuse IBL intensity.
    public var diffuseIntensity: Float
    /// Non-negative specular IBL intensity.
    public var specularIntensity: Float

    /// Creates image-based lighting settings.
    public init(
        diffuseColor: Vector3 = Vector3(1, 1, 1),
        specularColor: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        diffuseIntensity: Float = 0,
        specularIntensity: Float = 0
    ) {
        self.diffuseColor = diffuseColor
        self.specularColor = specularColor
        self.colorEncoding = colorEncoding
        self.diffuseIntensity = max(0, diffuseIntensity)
        self.specularIntensity = max(0, specularIntensity)
    }
}

/// The scene's surrounding environment: what's drawn behind geometry (``background``) and the
/// indirect/ambient lighting applied to it.
public struct SceneEnvironment: Sendable, Equatable {
    /// Background source drawn behind scene geometry.
    public var background: SceneBackground
    /// Optional override for the collector's default ambient term.
    public var ambientLight: Vector3?
    /// Constant-color indirect lighting; ignored when ``imageBasedLighting`` is set.
    public var lighting: SceneEnvironmentLighting?
    /// Image-based lighting; takes precedence over ``lighting`` when present.
    public var imageBasedLighting: SceneImageBasedLighting?

    /// Creates a scene environment.
    public init(
        background: SceneBackground = .rendererDefault,
        ambientLight: Vector3? = nil,
        lighting: SceneEnvironmentLighting? = nil,
        imageBasedLighting: SceneImageBasedLighting? = nil
    ) {
        self.background = background
        self.ambientLight = ambientLight
        self.lighting = lighting
        self.imageBasedLighting = imageBasedLighting
    }
}
