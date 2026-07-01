import Foundation

/// Blend operation for a ``ProceduralSkyNoiseLayer``.
public enum ProceduralSkyNoiseLayerBlendMode: Int, Sendable, Equatable {
    /// Alpha-blend the layer color over the current sky color.
    case alpha = 0
    /// Add the layer color to the current sky color.
    case additive = 1
    /// Multiply the current sky color by the layer color, useful for dark dust/extinction masks.
    case multiply = 2
}

/// Seeded procedural haze/noise layer for ``ProceduralSky``.
///
/// This is a renderer-background primitive, not a material shader extension point. The current
/// Metal backend evaluates up to ``ProceduralSky/maxNoiseLayerCount`` layers so hosts can combine a
/// couple of soft nebula/dust bands without texture assets or app-specific renderer code.
public struct ProceduralSkyNoiseLayer: Sendable, Equatable {
    /// Whether the layer is evaluated.
    public var isEnabled: Bool
    /// Stable seed used by renderer-side hash generation.
    public var seed: UInt32
    /// Authored layer color, decoded through the owning sky's ``ProceduralSky/colorEncoding``.
    public var color: Vector3
    /// Layer opacity/intensity multiplier. Clamped to be non-negative.
    public var opacity: Float
    /// Noise frequency in equirectangular sky UV space. Clamped to `0.1...128`.
    public var scale: Float
    /// Coverage threshold in `0...1`; higher values leave less of the layer visible.
    public var coverage: Float
    /// Softness of the coverage edge. Clamped to `0.001...1`.
    public var softness: Float
    /// UV drift per second for subtle animated background motion.
    public var drift: Vector2
    /// How the layer combines with previous sky color.
    public var blendMode: ProceduralSkyNoiseLayerBlendMode

    /// Creates a sanitized procedural sky noise layer.
    public init(
        isEnabled: Bool = false,
        seed: UInt32 = 1,
        color: Vector3 = Vector3(1, 1, 1),
        opacity: Float = 0.25,
        scale: Float = 6,
        coverage: Float = 0.55,
        softness: Float = 0.25,
        drift: Vector2 = .zero,
        blendMode: ProceduralSkyNoiseLayerBlendMode = .alpha
    ) {
        self.isEnabled = isEnabled
        self.seed = seed
        self.color = color
        self.opacity = max(0, opacity)
        self.scale = max(0.1, min(scale, 128))
        self.coverage = max(0, min(coverage, 1))
        self.softness = max(0.001, min(softness, 1))
        self.drift = drift
        self.blendMode = blendMode
    }
}

/// Deterministic star layer for ``ProceduralSky``.
///
/// This is intentionally a compact background contract: it adds asset-free, seed-stable sky detail
/// without creating a host shader ABI. Rich custom material/shader behavior belongs in a later
/// explicit procedural shader extension contract.
public struct ProceduralSkyStars: Sendable, Equatable {
    /// Whether the star layer is evaluated.
    public var isEnabled: Bool
    /// Stable seed used by renderer-side hash generation.
    public var seed: UInt32
    /// Approximate probability of a star per procedural sky cell, clamped to `0...1`.
    public var density: Float
    /// Linear brightness multiplier, clamped to be non-negative.
    public var brightness: Float
    /// Soft star radius in procedural sky-cell units, clamped to `0.01...0.45`.
    public var size: Float
    /// Authored star tint, decoded through the owning sky's ``ProceduralSky/colorEncoding``.
    public var color: Vector3

    /// Creates deterministic procedural-sky star settings.
    public init(
        isEnabled: Bool = false,
        seed: UInt32 = 1,
        density: Float = 0,
        brightness: Float = 1,
        size: Float = 0.12,
        color: Vector3 = Vector3(1, 1, 1)
    ) {
        self.isEnabled = isEnabled
        self.seed = seed
        self.density = max(0, min(density, 1))
        self.brightness = max(0, brightness)
        self.size = max(0.01, min(size, 0.45))
        self.color = color
    }
}

/// A gradient sky drawn behind the scene: `zenith` overhead, `horizon` at eye level,
/// `ground` below, a soft sun glow toward `sunDirection`, optional noise layers, and an optional
/// deterministic star layer. Colours are authored in `colorEncoding` and decoded to linear by the
/// renderer. Cheap, asset-free, and the default background; a loaded HDR environment can replace it
/// later.
public struct ProceduralSky: Sendable, Equatable {
    /// Maximum procedural noise layers evaluated by the current Metal sky shader.
    public static let maxNoiseLayerCount = 2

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
    /// Optional deterministic haze/dust/noise layers evaluated before the star layer.
    public var noiseLayers: [ProceduralSkyNoiseLayer]
    /// Optional deterministic star field evaluated by the raster sky shader.
    public var stars: ProceduralSkyStars

    /// Creates a procedural sky descriptor.
    public init(
        zenithColor: Vector3 = Vector3(0.28, 0.48, 0.80),
        horizonColor: Vector3 = Vector3(0.80, 0.86, 0.92),
        groundColor: Vector3 = Vector3(0.58, 0.56, 0.52),
        colorEncoding: ColorEncoding = .sRGB,
        sunDirection: Vector3 = Vector3(-0.5, 1.0, -0.35),
        sunColor: Vector3 = Vector3(1.0, 0.95, 0.85),
        sunIntensity: Float = 0.4,
        sunGlowExponent: Float = 600,
        noiseLayers: [ProceduralSkyNoiseLayer] = [],
        stars: ProceduralSkyStars = ProceduralSkyStars()
    ) {
        self.zenithColor = zenithColor
        self.horizonColor = horizonColor
        self.groundColor = groundColor
        self.colorEncoding = colorEncoding
        self.sunDirection = sunDirection
        self.sunColor = sunColor
        self.sunIntensity = max(0, sunIntensity)
        self.sunGlowExponent = max(1, sunGlowExponent)
        self.noiseLayers = Array(noiseLayers.prefix(Self.maxNoiseLayerCount))
        self.stars = stars
    }
}

/// Background source rendered behind scene geometry.
public enum SceneBackground: Sendable, Equatable {
    case rendererDefault
    case color(Vector3, colorEncoding: ColorEncoding = .sRGB)
    case proceduralSky(ProceduralSky)
    /// A native Metal cubemap loaded from `url` (a cube container or a 1:6 vertical strip — see
    /// ``TextureLoader/loadCubemap(from:colorEncoding:)``). The renderer loads it and uses it as the
    /// environment cubemap (skybox background + image-based lighting), so a scene can author a fixed
    /// cubemap backdrop without imperatively calling ``MetalRenderer/setEnvironmentCubemap(_:sourceURL:)``.
    case cubemap(url: URL, colorEncoding: ColorEncoding = .sRGB)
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

/// How a scene's ambient (indirect fill) term is chosen. Made explicit so "no ambient" is
/// distinguishable from "let the renderer pick a fill": physically lit scenes (e.g. space) want
/// ``none`` so only the sun / IBL / atmosphere light surfaces, while quick scenes can keep the
/// renderer's convenience fill.
public enum SceneAmbientLight: Sendable, Equatable {
    /// Use the renderer's default preview fill (a small neutral grey). Convenient, not physical.
    case rendererDefault
    /// No ambient term — physically correct zero fill.
    case none
    /// A specific linear-RGB ambient colour.
    case color(Vector3)

    /// Resolves to the concrete linear-RGB ambient the renderer applies.
    public func resolved(rendererDefault: Vector3) -> Vector3 {
        switch self {
        case .rendererDefault: return rendererDefault
        case .none: return Vector3(0, 0, 0)
        case .color(let color): return color
        }
    }
}

/// The scene's surrounding environment: what's drawn behind geometry (``background``) and the
/// indirect/ambient lighting applied to it.
public struct SceneEnvironment: Sendable, Equatable {
    /// Background source drawn behind scene geometry.
    public var background: SceneBackground
    /// How the ambient (indirect fill) term is chosen. Default ``SceneAmbientLight/rendererDefault``
    /// keeps the renderer's preview fill; use ``SceneAmbientLight/none`` for a physically zero ambient.
    public var ambientLight: SceneAmbientLight
    /// Constant-color indirect lighting; ignored when ``imageBasedLighting`` is set.
    public var lighting: SceneEnvironmentLighting?
    /// Image-based lighting; takes precedence over ``lighting`` when present.
    public var imageBasedLighting: SceneImageBasedLighting?

    /// Creates a scene environment.
    public init(
        background: SceneBackground = .rendererDefault,
        ambientLight: SceneAmbientLight = .rendererDefault,
        lighting: SceneEnvironmentLighting? = nil,
        imageBasedLighting: SceneImageBasedLighting? = nil
    ) {
        self.background = background
        self.ambientLight = ambientLight
        self.lighting = lighting
        self.imageBasedLighting = imageBasedLighting
    }
}
