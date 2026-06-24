//
//  Renderer.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Metal
import MetalKit
import Foundation

/// Diagnostic output channels exposed by renderers for editor and host debugging.
///
/// These values are part of the renderer UI contract: keep them stable unless a host-facing
/// migration is provided. Shaded output is the normal lit path; every other case should avoid
/// tone-mapping surprises and visualize one material/lighting term directly.
public enum RendererDebugViewMode: Int, CaseIterable, Sendable, Equatable {
    case shaded = 0
    case albedo = 1
    case normals = 2
    case uv = 3
    case lightingOnly = 4
    case shadows = 5
    case roughness = 6
    case metallic = 7
    case specular = 8
    case ambientOcclusion = 9
}

/// Tone-mapping operator applied when converting the linear HDR result to display output.
public enum RendererToneMappingMode: Int, CaseIterable, Sendable, Equatable {
    /// No tone mapping (clamp).
    case none = 0
    /// Reinhard operator.
    case reinhard = 1
    /// Approximate ACES filmic curve.
    case acesApproximation = 2
}

/// Atmospheric distance fog for the realtime raster path. Blends shaded radiance toward ``color`` by
/// world-space camera distance, so corridors and large rooms read with depth. Fog is evaluated in the
/// forward shader before tone mapping, so it also applies to raster still output (`renderImage`).
/// Values are clamped on init; the default is disabled and leaves rendering byte-identical.
public struct RendererFogSettings: Equatable, Sendable {
    /// Whether fog is applied. When `false`, output matches the no-fog path exactly.
    public var isEnabled: Bool
    /// Linear RGB in-scatter color that distant surfaces fade toward.
    public var color: Vector3
    /// Exponential density. The fog factor grows as `1 - exp(-(density * (distance - startDistance))²)`,
    /// so larger values thicken fog nearer the camera. Clamped to be non-negative.
    public var density: Float
    /// World-space distance from the camera before fog begins. Clamped to be non-negative.
    public var startDistance: Float
    /// Upper bound on fog opacity in `0...1`. Below 1 keeps distant geometry partly visible instead of
    /// fully dissolving into ``color``.
    public var maxOpacity: Float

    public init(
        isEnabled: Bool = false,
        color: Vector3 = Vector3(0.6, 0.62, 0.65),
        density: Float = 0.05,
        startDistance: Float = 0,
        maxOpacity: Float = 1
    ) {
        self.isEnabled = isEnabled
        self.color = color
        self.density = max(0, density)
        self.startDistance = max(0, startDistance)
        self.maxOpacity = max(0, min(1, maxOpacity))
    }

    public func sanitized() -> RendererFogSettings {
        RendererFogSettings(
            isEnabled: isEnabled,
            color: color,
            density: density,
            startDistance: startDistance,
            maxOpacity: maxOpacity
        )
    }
}

extension RendererFogSettings {
    /// `FrameUniforms.fogColorAndDensity`: rgb = linear color, w = density.
    var gpuColorAndDensity: SIMD4<Float> {
        SIMD4<Float>(color.x, color.y, color.z, max(0, density))
    }

    /// `FrameUniforms.fogParams`: x = enabled flag, y = start distance, z = max opacity, w = reserved.
    var gpuParams: SIMD4<Float> {
        SIMD4<Float>(isEnabled ? 1 : 0, max(0, startDistance), max(0, min(1, maxOpacity)), 0)
    }
}

/// Participating-media controls for volumetric haze and single-scattered light. Unlike
/// ``RendererFogSettings``, this models light traveling through a medium: radiance is attenuated by
/// extinction and participating lights can add in-scattered energy along the camera ray.
///
/// The default is disabled and preserves current output. The first implementation is a lightweight
/// single-scattering raymarch; the public contract is intentionally renderer-level so a later froxel
/// or path-traced implementation can replace the internals without changing host code.
public struct RendererVolumetricSettings: Equatable, Sendable {
    /// Whether the participating medium is evaluated.
    public var isEnabled: Bool
    /// Scattering coefficient/density. Higher values thicken shafts and haze. Clamped non-negative.
    public var scattering: Float
    /// Absorption coefficient. Together with scattering this forms extinction. Clamped non-negative.
    public var absorption: Float
    /// Henyey-Greenstein phase asymmetry in `[-0.95, 0.95]`; positive values favor forward scatter.
    public var anisotropy: Float
    /// Constant ambient in-scatter color used for sky/fill contribution when the medium is lit.
    public var ambientColor: Vector3
    /// Multiplier for ``ambientColor``.
    public var ambientIntensity: Float
    /// Maximum world-space distance through the medium. Clamped to a small positive value.
    public var maxDistance: Float
    /// Raymarch sample count. Higher values reduce banding at increased cost. Clamped to `1...32`.
    public var sampleCount: Int
    /// Optional exponential height falloff. `0` disables height shaping; positive values make density
    /// decrease above ``height``.
    public var heightFalloff: Float
    /// Reference world-space height for ``heightFalloff``.
    public var height: Float

    public init(
        isEnabled: Bool = false,
        scattering: Float = 0.03,
        absorption: Float = 0,
        anisotropy: Float = 0,
        ambientColor: Vector3 = Vector3(0.6, 0.65, 0.7),
        ambientIntensity: Float = 0.2,
        maxDistance: Float = 60,
        sampleCount: Int = 8,
        heightFalloff: Float = 0,
        height: Float = 0
    ) {
        self.isEnabled = isEnabled
        self.scattering = max(0, scattering)
        self.absorption = max(0, absorption)
        self.anisotropy = max(-0.95, min(0.95, anisotropy))
        self.ambientColor = ambientColor
        self.ambientIntensity = max(0, ambientIntensity)
        self.maxDistance = max(0.001, maxDistance)
        self.sampleCount = max(1, min(32, sampleCount))
        self.heightFalloff = max(0, heightFalloff)
        self.height = height
    }

    public func sanitized() -> RendererVolumetricSettings {
        RendererVolumetricSettings(
            isEnabled: isEnabled,
            scattering: scattering,
            absorption: absorption,
            anisotropy: anisotropy,
            ambientColor: ambientColor,
            ambientIntensity: ambientIntensity,
            maxDistance: maxDistance,
            sampleCount: sampleCount,
            heightFalloff: heightFalloff,
            height: height
        )
    }
}

extension RendererVolumetricSettings {
    /// `FrameUniforms.volumetricParams`: x=enabled, y=scattering, z=absorption, w=anisotropy.
    var gpuParams: SIMD4<Float> {
        SIMD4<Float>(isEnabled ? 1 : 0, scattering, absorption, anisotropy)
    }

    /// `FrameUniforms.volumetricAmbient`: rgb=linear ambient in-scatter, w=intensity.
    var gpuAmbient: SIMD4<Float> {
        SIMD4<Float>(ambientColor.x, ambientColor.y, ambientColor.z, ambientIntensity)
    }

    /// `FrameUniforms.volumetricOptions`: x=max distance, y=sample count, z=height falloff, w=height.
    var gpuOptions: SIMD4<Float> {
        SIMD4<Float>(maxDistance, Float(sampleCount), heightFalloff, height)
    }
}

/// Final-image color grading for the realtime raster path, applied in the post pass after the bloom
/// composite and tone mapping. Order of operations: tint multiply → contrast about mid-gray →
/// saturation → lift, then clamp to `0...1`. Like bloom, grading runs only in the live raster path,
/// not the raster still path. Values are clamped on init; the default is identity and disabled.
public struct RendererColorGradeSettings: Equatable, Sendable {
    /// Whether grading is applied. When `false`, the post pass leaves the composited image unchanged.
    public var isEnabled: Bool
    /// Per-channel multiplicative tint (white balance). `(1, 1, 1)` is neutral.
    public var tint: Vector3
    /// Saturation: `0` is grayscale, `1` is unchanged, `>1` boosts. Clamped to `0...4`.
    public var saturation: Float
    /// Contrast about mid-gray (0.5): `1` is unchanged. Clamped to `0...4`.
    public var contrast: Float
    /// Lift added to all channels after grading, raising the black floor. Clamped to `-1...1`.
    public var lift: Float

    public init(
        isEnabled: Bool = false,
        tint: Vector3 = Vector3(1, 1, 1),
        saturation: Float = 1,
        contrast: Float = 1,
        lift: Float = 0
    ) {
        self.isEnabled = isEnabled
        self.tint = tint
        self.saturation = max(0, min(4, saturation))
        self.contrast = max(0, min(4, contrast))
        self.lift = max(-1, min(1, lift))
    }

    public func sanitized() -> RendererColorGradeSettings {
        RendererColorGradeSettings(
            isEnabled: isEnabled,
            tint: tint,
            saturation: saturation,
            contrast: contrast,
            lift: lift
        )
    }
}

/// Screen-space ambient occlusion for the live realtime raster path. This is a post-process contact
/// shadow approximation that samples the resolved depth buffer after opaque raster rendering and
/// before editor/host overlays. It is intentionally conservative: the default is disabled and leaves
/// existing scenes unchanged.
public struct RendererAmbientOcclusionSettings: Equatable, Sendable {
    /// Whether screen-space AO is applied in the live raster post pass.
    public var isEnabled: Bool
    /// Multiplier for the darkening amount. Clamped to `0...2`.
    public var intensity: Float
    /// Sampling radius in output pixels. Clamped to `1...24`.
    public var radius: Float
    /// Minimum depth delta before a neighboring pixel can occlude the current pixel. Clamped to be
    /// non-negative; larger values reduce halos and false contact shadows.
    public var bias: Float

    public init(
        isEnabled: Bool = false,
        intensity: Float = 0.35,
        radius: Float = 4,
        bias: Float = 0.002
    ) {
        self.isEnabled = isEnabled
        self.intensity = max(0, min(2, intensity))
        self.radius = max(1, min(24, radius))
        self.bias = max(0, bias)
    }

    public func sanitized() -> RendererAmbientOcclusionSettings {
        RendererAmbientOcclusionSettings(
            isEnabled: isEnabled,
            intensity: intensity,
            radius: radius,
            bias: bias
        )
    }
}

extension RendererColorGradeSettings {
    /// `GPURasterPostUniforms.tintAndSaturation`: rgb = tint, w = saturation.
    var gpuTintAndSaturation: SIMD4<Float> {
        SIMD4<Float>(tint.x, tint.y, tint.z, max(0, min(4, saturation)))
    }

    /// `GPURasterPostUniforms.gradeParams`: x = enabled flag, y = contrast, z = lift, w = reserved.
    var gpuParams: SIMD4<Float> {
        SIMD4<Float>(isEnabled ? 1 : 0, max(0, min(4, contrast)), max(-1, min(1, lift)), 0)
    }
}

extension RendererAmbientOcclusionSettings {
    /// `GPURasterPostUniforms.aoParams`: x = enabled flag, y = intensity, z = radius pixels,
    /// w = depth bias.
    var gpuParams: SIMD4<Float> {
        SIMD4<Float>(
            isEnabled ? 1 : 0,
            max(0, min(2, intensity)),
            max(1, min(24, radius)),
            max(0, bias)
        )
    }
}

/// High-level renderer path requested by a host. `realisticPreview` is the public contract
/// for a future progressive path-traced mode; renderers that do not support it must fall
/// back to the realtime path without changing scene semantics.
public enum RendererMode: String, Codable, CaseIterable, Sendable, Equatable {
    case realtime
    case realisticPreview
}

/// Implementation preference for `RendererMode.realisticPreview`. This is intentionally
/// separate from the public render mode so experimental backends can be added/removed without
/// changing the product-level mode contract.
public enum RealisticPreviewBackendKind: String, Codable, CaseIterable, Sendable, Equatable {
    /// Prefer the fastest available backend on the current device.
    case automatic = "auto"
    /// CPU reference path backed by `RenderAccelerationStructure`.
    case cpuBVH
    /// Portable Metal compute path backed by renderer-owned GPU buffers.
    case gpuCompute
    /// Experimental backend built on Metal acceleration structures.
    case metalRT
}

/// Presentation scaler requested for realistic-preview output.
///
/// `.native` keeps the current fullscreen presentation path. `.spatial` asks the Metal backend
/// to spatially upscale the low-resolution progressive/RT texture when the current runtime
/// supports Atomic's preview inputs, falling back to native presentation without changing scene
/// semantics.
public enum RendererUpscalerMode: String, Codable, CaseIterable, Sendable, Equatable {
    case native
    case spatial
}

/// Quality knobs for the realistic (path-traced) preview path. Values are clamped on init.
public struct RendererRealisticPreviewSettings: Equatable, Sendable {
    public static let maximumMaterialTextureBindings = 4096

    /// Blend amount for the normal/depth-aware resolve filter. `0` disables it, `1` keeps full filtering.
    public var denoiseStrength: Float
    /// Upper bound for material textures packed into the realistic-preview atlas.
    public var materialTextureBindingLimit: Int
    /// Presentation upscaler for the realistic-preview result.
    public var upscalerMode: RendererUpscalerMode

    public init(
        denoiseStrength: Float = 1,
        materialTextureBindingLimit: Int = RendererRealisticPreviewSettings.maximumMaterialTextureBindings,
        upscalerMode: RendererUpscalerMode = .native
    ) {
        self.denoiseStrength = min(max(denoiseStrength, 0), 1)
        self.materialTextureBindingLimit = min(
            max(materialTextureBindingLimit, 1),
            RendererRealisticPreviewSettings.maximumMaterialTextureBindings
        )
        self.upscalerMode = upscalerMode
    }

    public func sanitized() -> RendererRealisticPreviewSettings {
        RendererRealisticPreviewSettings(
            denoiseStrength: denoiseStrength,
            materialTextureBindingLimit: materialTextureBindingLimit,
            upscalerMode: upscalerMode
        )
    }
}

/// A bundle of the quality-related settings selected by a ``RendererQualityPreset``.
public struct RendererQualitySettings: Equatable, Sendable {
    public var shadowSettings: RendererShadowSettings
    public var realisticPreviewSettings: RendererRealisticPreviewSettings

    public init(
        shadowSettings: RendererShadowSettings,
        realisticPreviewSettings: RendererRealisticPreviewSettings = RendererRealisticPreviewSettings()
    ) {
        self.shadowSettings = shadowSettings.sanitized()
        self.realisticPreviewSettings = realisticPreviewSettings.sanitized()
    }
}

/// Named quality tiers that map to concrete ``RendererQualitySettings`` (shadows + preview).
public enum RendererQualityPreset: String, CaseIterable, Sendable, Equatable {
    case performance
    case balanced
    case quality

    /// The concrete settings for this preset.
    public var settings: RendererQualitySettings {
        switch self {
        case .performance:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 1024,
                    bias: 0.003,
                    slopeBias: 0.0025,
                    strength: 0.85,
                    softness: 3,
                    cascadeCount: 2,
                    spotShadowMapSize: 512
                ),
                realisticPreviewSettings: RendererRealisticPreviewSettings(
                    denoiseStrength: 1,
                    materialTextureBindingLimit: 32
                )
            )
        case .balanced:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(),
                realisticPreviewSettings: RendererRealisticPreviewSettings(
                    denoiseStrength: 0.85,
                    materialTextureBindingLimit: 64
                )
            )
        case .quality:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 4096,
                    bias: 0.001,
                    slopeBias: 0.0015,
                    strength: 0.85,
                    softness: 8,
                    spotShadowMapSize: 2048
                ),
                realisticPreviewSettings: RendererRealisticPreviewSettings(
                    denoiseStrength: 0.55,
                    materialTextureBindingLimit: RendererRealisticPreviewSettings.maximumMaterialTextureBindings
                )
            )
        }
    }
}

/// Shadow-mapping configuration shared by the directional (cascaded), spot, and point shadow
/// passes. All values are clamped to safe ranges on init.
public struct RendererShadowSettings: Equatable, Sendable {
    public var isEnabled: Bool
    /// Directional cascade shadow-map resolution (per cascade slice).
    public var mapSize: Int
    public var bias: Float
    public var slopeBias: Float
    public var strength: Float
    /// PCF kernel radius in shadow-map texels — the softness of the penumbra. 0 is a hard
    /// edge; larger values spread the soft falloff. Sampled as a fixed-tap Poisson disk, so
    /// cost is constant regardless of radius.
    public var softness: Float
    /// Number of cascaded shadow maps for the directional light (1...`maxCascades`). More
    /// cascades pack texel density near the camera, keeping shadows crisp when zoomed in; each
    /// adds one depth-only pass and one slice of the shadow map array.
    public var cascadeCount: Int
    /// Offsets the shadow lookup along the surface normal by this many shadow-map texels (resolution-
    /// aware: scaled by each cascade's world texel size) to remove acne. Kept modest: because the
    /// offset moves the sample sideways along the surface, too large a value leaks light at concave
    /// corners (the thin-wall-joint artifact), so it is tuned just high enough to clear acne.
    public var normalBias: Float
    /// Resolution of each shadow-casting spot light's perspective shadow map. Separate from the
    /// directional `mapSize` so a quality preset can budget local-light shadows independently.
    public var spotShadowMapSize: Int

    /// Hard cap on cascades — must match the array size in the shader's `FrameUniforms`.
    public static let maxCascades = 4

    public init(
        isEnabled: Bool = true,
        mapSize: Int = 2048,
        bias: Float = 0.0015,
        slopeBias: Float = 0.002,
        strength: Float = 0.85,
        softness: Float = 6,
        cascadeCount: Int = 3,
        normalBias: Float = 2.0,
        spotShadowMapSize: Int = 1024
    ) {
        self.isEnabled = isEnabled
        self.mapSize = Self.clampedMapSize(mapSize)
        self.bias = max(0, min(0.05, bias))
        self.slopeBias = max(0, min(0.05, slopeBias))
        self.strength = max(0, min(1, strength))
        self.softness = max(0, min(16, softness))
        self.cascadeCount = max(1, min(Self.maxCascades, cascadeCount))
        self.normalBias = max(0, min(8, normalBias))
        self.spotShadowMapSize = Self.clampedSpotMapSize(spotShadowMapSize)
    }

    public func sanitized() -> RendererShadowSettings {
        RendererShadowSettings(
            isEnabled: isEnabled,
            mapSize: mapSize,
            bias: bias,
            slopeBias: slopeBias,
            strength: strength,
            softness: softness,
            cascadeCount: cascadeCount,
            normalBias: normalBias,
            spotShadowMapSize: spotShadowMapSize
        )
    }

    private static func clampedMapSize(_ value: Int) -> Int {
        switch value {
        case ..<1024:
            return 1024
        case 1024..<2048:
            return 1024
        case 2048..<4096:
            return 2048
        default:
            return 4096
        }
    }

    private static func clampedSpotMapSize(_ value: Int) -> Int {
        switch value {
        case ..<512:
            return 512
        case 512..<1024:
            return 512
        case 1024..<2048:
            return 1024
        default:
            return 2048
        }
    }
}

/// A read-only snapshot of the active shadow configuration, refreshed each rendered frame. Lets a
/// host surface what is actually casting shadows (type, resolution, caster count) and flag when more
/// shadow-casting local lights were requested than the renderer's budget allows.
public struct ShadowDiagnostics: Equatable, Sendable {
    public var isEnabled: Bool
    /// The directional sun has a shadow caster this frame (a directional light, shadows enabled).
    public var directionalShadowActive: Bool
    public var directionalCascadeCount: Int
    public var directionalMapSize: Int
    /// Point lights actually given a cube-map slice this frame (≤ the renderer's point budget).
    public var pointShadowActiveCount: Int
    /// Point lights that asked to cast (`castsShadows`), before clamping to the budget.
    public var pointShadowRequestedCount: Int
    public var pointShadowCubeSize: Int
    /// Spot lights actually given a map slice this frame (≤ the renderer's spot budget).
    public var spotShadowActiveCount: Int
    /// Spot lights that asked to cast (`castsShadows`), before clamping to the budget.
    public var spotShadowRequestedCount: Int
    public var spotShadowMapSize: Int
    /// Mesh items eligible to cast shadows (lit, non-emissive) submitted this frame.
    public var shadowCasterMeshCount: Int

    public init(isEnabled: Bool = false,
                directionalShadowActive: Bool = false,
                directionalCascadeCount: Int = 0,
                directionalMapSize: Int = 0,
                pointShadowActiveCount: Int = 0,
                pointShadowRequestedCount: Int = 0,
                pointShadowCubeSize: Int = 0,
                spotShadowActiveCount: Int = 0,
                spotShadowRequestedCount: Int = 0,
                spotShadowMapSize: Int = 0,
                shadowCasterMeshCount: Int = 0) {
        self.isEnabled = isEnabled
        self.directionalShadowActive = directionalShadowActive
        self.directionalCascadeCount = directionalCascadeCount
        self.directionalMapSize = directionalMapSize
        self.pointShadowActiveCount = pointShadowActiveCount
        self.pointShadowRequestedCount = pointShadowRequestedCount
        self.pointShadowCubeSize = pointShadowCubeSize
        self.spotShadowActiveCount = spotShadowActiveCount
        self.spotShadowRequestedCount = spotShadowRequestedCount
        self.spotShadowMapSize = spotShadowMapSize
        self.shadowCasterMeshCount = shadowCasterMeshCount
    }

    /// More shadow-casting point or spot lights were requested than the renderer could service.
    public var isOverLocalShadowBudget: Bool {
        pointShadowRequestedCount > pointShadowActiveCount || spotShadowRequestedCount > spotShadowActiveCount
    }
}

/// Whether the editor ground grid is visible from both sides or only from above.
public enum RendererViewportGridVisibility: Sendable, Equatable {
    /// Visible from above and below.
    case twoSided
    /// Hidden when the camera is below the grid plane.
    case topSideOnly
}

/// Appearance of the renderer's editor ground/reference grid (lines, axes, fade, line widths).
/// Values are sanitized on init. This is the renderer overlay grid, distinct from ``GridMaterial``.
public struct RendererViewportGridSettings: Equatable, Sendable {
    public var isEnabled: Bool
    public var visibility: RendererViewportGridVisibility
    /// World-space Y height of the grid plane.
    public var elevation: Float
    public var extent: Float
    public var spacing: Float
    public var majorLineEvery: Int
    public var minorColor: Vector3
    public var minorAlpha: Float
    public var majorColor: Vector3
    public var majorAlpha: Float
    public var xAxisColor: Vector3
    public var zAxisColor: Vector3
    public var axisAlpha: Float
    public var minorLineWidthPixels: Float
    public var majorLineWidthPixels: Float
    public var axisLineWidthPixels: Float
    public var fadeStartDistance: Float
    public var fadeEndDistance: Float

    public init(
        isEnabled: Bool = true,
        visibility: RendererViewportGridVisibility = .twoSided,
        elevation: Float = 0,
        extent: Float = 24,
        spacing: Float = 1,
        majorLineEvery: Int = 4,
        minorColor: Vector3 = Vector3(1, 1, 1),
        minorAlpha: Float = 0.18,
        majorColor: Vector3 = Vector3(1, 1, 1),
        majorAlpha: Float = 0.34,
        xAxisColor: Vector3 = Vector3(0.95, 0.22, 0.22),
        zAxisColor: Vector3 = Vector3(0.2, 0.42, 1.0),
        axisAlpha: Float = 0.7,
        minorLineWidthPixels: Float = 0.8,
        majorLineWidthPixels: Float = 1.25,
        axisLineWidthPixels: Float = 1.4,
        fadeStartDistance: Float = 0,
        fadeEndDistance: Float = 0
    ) {
        let sanitizedSpacing = max(spacing, 0.001)
        self.isEnabled = isEnabled
        self.visibility = visibility
        self.elevation = elevation
        self.extent = max(extent, sanitizedSpacing)
        self.spacing = sanitizedSpacing
        self.majorLineEvery = max(majorLineEvery, 1)
        self.minorColor = minorColor
        self.minorAlpha = max(0, min(minorAlpha, 1))
        self.majorColor = majorColor
        self.majorAlpha = max(0, min(majorAlpha, 1))
        self.xAxisColor = xAxisColor
        self.zAxisColor = zAxisColor
        self.axisAlpha = max(0, min(axisAlpha, 1))
        self.minorLineWidthPixels = max(0, minorLineWidthPixels)
        self.majorLineWidthPixels = max(0, majorLineWidthPixels)
        self.axisLineWidthPixels = max(0, axisLineWidthPixels)
        let sanitizedFadeStart = max(0, fadeStartDistance)
        let sanitizedFadeEnd = max(0, fadeEndDistance)
        if sanitizedFadeEnd > sanitizedFadeStart {
            self.fadeStartDistance = sanitizedFadeStart
            self.fadeEndDistance = sanitizedFadeEnd
        } else {
            self.fadeStartDistance = 0
            self.fadeEndDistance = 0
        }
    }
}

/// Immutable-at-construction renderer setup: clear color, output pixel format, initial render mode,
/// preview/quality/shadow defaults, exposure, and tone mapping. Pass one to `MetalRenderer(configuration:)`.
public struct RenderConfiguration {
    /// Background clear color, stored linear (decoded from `clearColorEncoding` on init).
    public var clearColor: MTLClearColor
    public var colorPixelFormat: MTLPixelFormat
    public var renderMode: RendererMode
    public var realisticPreviewBackend: RealisticPreviewBackendKind
    /// Longest-side cap for the interactive realistic preview. Hosts can raise it
    /// for sharper inspection without changing the final render contract.
    public var realisticPreviewMaximumDimension: Int
    public var realisticPreviewSettings: RendererRealisticPreviewSettings
    public var debugViewMode: RendererDebugViewMode
    public var qualityPreset: RendererQualityPreset?
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var shadowSettings: RendererShadowSettings
    /// Atmospheric distance fog applied in the forward pass. Default disabled.
    public var fog: RendererFogSettings
    /// Participating media / volumetric light scattering. Default disabled.
    public var volumetric: RendererVolumetricSettings
    /// Final-image color grading applied in the raster post pass. Default identity/disabled.
    public var colorGrading: RendererColorGradeSettings
    /// Live raster screen-space ambient occlusion. Default disabled.
    public var ambientOcclusion: RendererAmbientOcclusionSettings

    public init(
        clearColor: MTLClearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.09, alpha: 1),
        clearColorEncoding: ColorEncoding = .sRGB,
        colorPixelFormat: MTLPixelFormat = .bgra8Unorm_srgb,
        renderMode: RendererMode = .realtime,
        realisticPreviewBackend: RealisticPreviewBackendKind = .automatic,
        realisticPreviewMaximumDimension: Int = 720,
        realisticPreviewSettings: RendererRealisticPreviewSettings = RendererRealisticPreviewSettings(),
        debugViewMode: RendererDebugViewMode = .shaded,
        qualityPreset: RendererQualityPreset? = nil,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        shadowSettings: RendererShadowSettings = RendererShadowSettings(),
        fog: RendererFogSettings = RendererFogSettings(),
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        colorGrading: RendererColorGradeSettings = RendererColorGradeSettings(),
        ambientOcclusion: RendererAmbientOcclusionSettings = RendererAmbientOcclusionSettings()
    ) {
        self.clearColor = clearColorEncoding.decodeToLinear(clearColor)
        self.colorPixelFormat = colorPixelFormat
        self.renderMode = renderMode
        self.realisticPreviewBackend = realisticPreviewBackend
        self.realisticPreviewMaximumDimension = max(32, realisticPreviewMaximumDimension)
        self.realisticPreviewSettings = qualityPreset?.settings.realisticPreviewSettings
            ?? realisticPreviewSettings.sanitized()
        self.debugViewMode = debugViewMode
        self.qualityPreset = qualityPreset
        self.exposure = exposure
        self.toneMappingMode = toneMappingMode
        if let qualityPreset {
            let settings = qualityPreset.settings
            self.shadowSettings = settings.shadowSettings
        } else {
            self.shadowSettings = shadowSettings.sanitized()
        }
        self.fog = fog.sanitized()
        self.volumetric = volumetric.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
    }
}

public extension ColorEncoding {
    func decodeToLinear(_ color: MTLClearColor) -> MTLClearColor {
        MTLClearColor(
            red: Double(decodeToLinear(Float(color.red))),
            green: Double(decodeToLinear(Float(color.green))),
            blue: Double(decodeToLinear(Float(color.blue))),
            alpha: color.alpha
        )
    }
}

/// The outcome of the most recent render tick: rendered, idle, or skipped (with the reason).
public enum RendererFrameStatus: Equatable, Sendable {
    case idle
    case rendered
    case skippedNoActiveCamera
    case skippedDrawableUnavailable
    case skippedRendererNotReady
}

/// Per-frame transient GPU/CPU-backed renderer memory that is not part of the stable mesh or texture caches.
///
/// Hosts use this breakdown to distinguish normal temporary render-target residency from leaks in durable resource caches.
public struct RendererTransientMemoryStats: Equatable, Sendable {
    /// Shadow-map render targets retained for reuse across frames.
    public var shadowByteCount: Int
    /// Selection mask/outline intermediate targets retained for reuse across frames.
    public var selectionByteCount: Int
    /// Texture ring used to upload CPU realistic-preview frames to the drawable pass.
    public var cpuRealisticPreviewTextureByteCount: Int
    /// GPU realistic-preview output textures.
    public var realisticPreviewOutputTextureByteCount: Int
    /// GPU realistic-preview depth/normal/albedo attribute texture.
    public var realisticPreviewAttributeTextureByteCount: Int
    /// GPU realistic-preview HDR accumulation ping-pong textures.
    public var realisticPreviewAccumulationTextureByteCount: Int
    /// GPU realistic-preview linear BVH triangle/node buffers.
    public var realisticPreviewAccelerationBufferByteCount: Int
    /// Metal RT acceleration structures and their retained build buffers.
    public var realisticPreviewMetalRTAccelerationStructureByteCount: Int
    /// GPU realistic-preview light-list buffer.
    public var realisticPreviewLightBufferByteCount: Int
    /// Fallback material texture used when a sampled material map is unavailable.
    public var realisticPreviewFallbackTextureByteCount: Int

    /// Total memory owned by the GPU realistic-preview pass.
    public var realisticPreviewByteCount: Int {
        realisticPreviewOutputTextureByteCount
            + realisticPreviewAttributeTextureByteCount
            + realisticPreviewAccumulationTextureByteCount
            + realisticPreviewAccelerationBufferByteCount
            + realisticPreviewMetalRTAccelerationStructureByteCount
            + realisticPreviewLightBufferByteCount
            + realisticPreviewFallbackTextureByteCount
    }

    /// Total transient renderer memory represented by this breakdown.
    public var totalByteCount: Int {
        shadowByteCount
            + selectionByteCount
            + cpuRealisticPreviewTextureByteCount
            + realisticPreviewByteCount
    }

    public init(
        shadowByteCount: Int = 0,
        selectionByteCount: Int = 0,
        cpuRealisticPreviewTextureByteCount: Int = 0,
        realisticPreviewOutputTextureByteCount: Int = 0,
        realisticPreviewAttributeTextureByteCount: Int = 0,
        realisticPreviewAccumulationTextureByteCount: Int = 0,
        realisticPreviewAccelerationBufferByteCount: Int = 0,
        realisticPreviewMetalRTAccelerationStructureByteCount: Int = 0,
        realisticPreviewLightBufferByteCount: Int = 0,
        realisticPreviewFallbackTextureByteCount: Int = 0
    ) {
        self.shadowByteCount = shadowByteCount
        self.selectionByteCount = selectionByteCount
        self.cpuRealisticPreviewTextureByteCount = cpuRealisticPreviewTextureByteCount
        self.realisticPreviewOutputTextureByteCount = realisticPreviewOutputTextureByteCount
        self.realisticPreviewAttributeTextureByteCount = realisticPreviewAttributeTextureByteCount
        self.realisticPreviewAccumulationTextureByteCount = realisticPreviewAccumulationTextureByteCount
        self.realisticPreviewAccelerationBufferByteCount = realisticPreviewAccelerationBufferByteCount
        self.realisticPreviewMetalRTAccelerationStructureByteCount = realisticPreviewMetalRTAccelerationStructureByteCount
        self.realisticPreviewLightBufferByteCount = realisticPreviewLightBufferByteCount
        self.realisticPreviewFallbackTextureByteCount = realisticPreviewFallbackTextureByteCount
    }
}

/// Per-frame renderer diagnostics: timing (CPU/GPU), scene/draw counts, cache hit/miss/memory, and
/// realistic-preview state. Some memory fields are only populated when `collectsDetailedStats` is on.
public struct RendererStats: Equatable, Sendable {
    public var frameIndex: UInt64
    public var frameStatus: RendererFrameStatus
    public var didRenderFrame: Bool
    /// True when this frame's colour pipeline was orchestrated through the experimental render-graph
    /// backend (`Renderer.useRenderGraph`); false for the classic inline path. Diagnostics only.
    public var usedRenderGraph = false
    /// True when this frame built its forward per-tile light lists on the GPU
    /// (`Renderer.useGPULightTiling`); false for the CPU path. Diagnostics only.
    public var usedGPULightTiling = false
    public var framesPerSecond: Double
    public var cpuFrameTimeSeconds: Double
    public var cpuAverageFrameTimeSeconds: Double
    public var cpuMinimumFrameTimeSeconds: Double
    public var cpuMaximumFrameTimeSeconds: Double
    /// CPU time spent waiting for the drawable and command-buffer setup in the current frame.
    public var cpuDrawableWaitTimeSeconds: Double
    /// CPU time spent waiting for the renderer frame-in-flight semaphore in the current frame.
    public var cpuFrameThrottleTimeSeconds: Double
    /// CPU frame time excluding drawable wait and frame-throttle time.
    public var cpuEncodeTimeSeconds: Double
    /// GPU execution time of the most recently completed frame's command buffer.
    /// Reported one frame late because completion is asynchronous; `0` until the
    /// first frame completes or when the backend cannot measure GPU time.
    public var gpuFrameTimeSeconds: Double
    public var visitedNodeCount: Int
    public var drawCallCount: Int
    public var culledMeshCount: Int
    public var drawnVertexCount: Int
    public var drawnTriangleCount: Int
    public var sceneVertexCount: Int
    public var sceneTriangleCount: Int
    /// GPU Hi-Z depth-pyramid dimensions / mip count built this frame (`Renderer.buildsHiZPyramid`
    /// or `Renderer.usesHiZVisibilityCulling`); `0` when the pyramid was not built.
    public var hizPyramidWidth = 0
    public var hizPyramidHeight = 0
    public var hizPyramidMipCount = 0
    /// GPU visibility classification counts (one cycle late). `0` when the visibility pass did not run.
    public var hizVisibleCount = 0
    public var hizOccludedCount = 0
    public var hizUnknownCount = 0
    /// Previous-frame Hi-Z draws skipped this frame. `0` when the culling gate is disabled, reset, or
    /// no previous occluded set is safe to consume.
    public var hizCulledDrawCount = 0
    public var meshCacheHitCount: Int
    public var meshCacheMissCount: Int
    public var meshUploadCount: Int
    public var meshBufferCacheCount: Int
    public var meshBufferMemoryByteCount: Int
    public var textureCacheHitCount: Int
    public var textureCacheMissCount: Int
    public var textureUploadCount: Int
    public var texturePruneCount: Int
    public var textureResourceCacheCount: Int
    public var textureResourceMemoryByteCount: Int
    /// Detailed transient render memory for the current frame.
    public var transientRenderMemory: RendererTransientMemoryStats
    /// Total transient render memory for compatibility with older diagnostics UIs.
    public var transientRenderMemoryByteCount: Int
    /// Actual backend that produced the current realistic-preview frame.
    /// `.automatic` means no concrete preview backend produced a frame this tick.
    public var realisticPreviewResolvedBackend: RealisticPreviewBackendKind
    public var realisticPreviewWidth: Int
    public var realisticPreviewHeight: Int
    public var realisticPreviewSampleCount: Int
    /// Upscaler requested by the host for realistic-preview presentation.
    public var realisticPreviewRequestedUpscaler: RendererUpscalerMode
    /// Upscaler that was actually applied this frame; `.native` means no upscaling pass ran.
    public var realisticPreviewAppliedUpscaler: RendererUpscalerMode
    /// Width presented to the drawable after optional upscaling.
    public var realisticPreviewPresentationWidth: Int
    /// Height presented to the drawable after optional upscaling.
    public var realisticPreviewPresentationHeight: Int
    /// CPU time spent preparing realistic-preview acceleration data for this frame.
    public var realisticPreviewAccelerationBuildTimeSeconds: Double
    /// True when the acceleration data came from the cached geometry key instead of a rebuild.
    public var realisticPreviewAccelerationDidReuse: Bool
    /// Primitive count represented by the realistic-preview acceleration data.
    public var realisticPreviewAccelerationPrimitiveCount: Int
    /// Instance/geometry count represented by the realistic-preview acceleration data.
    public var realisticPreviewAccelerationInstanceCount: Int
    public var lightCount: Int

    public var totalResourceMemoryByteCount: Int {
        meshBufferMemoryByteCount + textureResourceMemoryByteCount + transientRenderMemoryByteCount
    }

    public init(
        frameIndex: UInt64 = 0,
        frameStatus: RendererFrameStatus = .idle,
        didRenderFrame: Bool = false,
        framesPerSecond: Double = 0,
        cpuFrameTimeSeconds: Double = 0,
        cpuAverageFrameTimeSeconds: Double = 0,
        cpuMinimumFrameTimeSeconds: Double = 0,
        cpuMaximumFrameTimeSeconds: Double = 0,
        cpuDrawableWaitTimeSeconds: Double = 0,
        cpuFrameThrottleTimeSeconds: Double = 0,
        cpuEncodeTimeSeconds: Double = 0,
        gpuFrameTimeSeconds: Double = 0,
        visitedNodeCount: Int = 0,
        drawCallCount: Int = 0,
        culledMeshCount: Int = 0,
        drawnVertexCount: Int = 0,
        drawnTriangleCount: Int = 0,
        sceneVertexCount: Int = 0,
        sceneTriangleCount: Int = 0,
        hizCulledDrawCount: Int = 0,
        meshCacheHitCount: Int = 0,
        meshCacheMissCount: Int = 0,
        meshUploadCount: Int = 0,
        meshBufferCacheCount: Int = 0,
        meshBufferMemoryByteCount: Int = 0,
        textureCacheHitCount: Int = 0,
        textureCacheMissCount: Int = 0,
        textureUploadCount: Int = 0,
        texturePruneCount: Int = 0,
        textureResourceCacheCount: Int = 0,
        textureResourceMemoryByteCount: Int = 0,
        transientRenderMemory: RendererTransientMemoryStats = RendererTransientMemoryStats(),
        transientRenderMemoryByteCount: Int = 0,
        realisticPreviewResolvedBackend: RealisticPreviewBackendKind = .automatic,
        realisticPreviewWidth: Int = 0,
        realisticPreviewHeight: Int = 0,
        realisticPreviewSampleCount: Int = 0,
        realisticPreviewRequestedUpscaler: RendererUpscalerMode = .native,
        realisticPreviewAppliedUpscaler: RendererUpscalerMode = .native,
        realisticPreviewPresentationWidth: Int = 0,
        realisticPreviewPresentationHeight: Int = 0,
        realisticPreviewAccelerationBuildTimeSeconds: Double = 0,
        realisticPreviewAccelerationDidReuse: Bool = false,
        realisticPreviewAccelerationPrimitiveCount: Int = 0,
        realisticPreviewAccelerationInstanceCount: Int = 0,
        lightCount: Int = 0
    ) {
        self.frameIndex = frameIndex
        self.frameStatus = frameStatus
        self.didRenderFrame = didRenderFrame
        self.framesPerSecond = framesPerSecond
        self.cpuFrameTimeSeconds = cpuFrameTimeSeconds
        self.cpuAverageFrameTimeSeconds = cpuAverageFrameTimeSeconds
        self.cpuMinimumFrameTimeSeconds = cpuMinimumFrameTimeSeconds
        self.cpuMaximumFrameTimeSeconds = cpuMaximumFrameTimeSeconds
        self.cpuDrawableWaitTimeSeconds = cpuDrawableWaitTimeSeconds
        self.cpuFrameThrottleTimeSeconds = cpuFrameThrottleTimeSeconds
        self.cpuEncodeTimeSeconds = cpuEncodeTimeSeconds
        self.gpuFrameTimeSeconds = gpuFrameTimeSeconds
        self.visitedNodeCount = visitedNodeCount
        self.drawCallCount = drawCallCount
        self.culledMeshCount = culledMeshCount
        self.drawnVertexCount = drawnVertexCount
        self.drawnTriangleCount = drawnTriangleCount
        self.sceneVertexCount = sceneVertexCount
        self.sceneTriangleCount = sceneTriangleCount
        self.hizCulledDrawCount = hizCulledDrawCount
        self.meshCacheHitCount = meshCacheHitCount
        self.meshCacheMissCount = meshCacheMissCount
        self.meshUploadCount = meshUploadCount
        self.meshBufferCacheCount = meshBufferCacheCount
        self.meshBufferMemoryByteCount = meshBufferMemoryByteCount
        self.textureCacheHitCount = textureCacheHitCount
        self.textureCacheMissCount = textureCacheMissCount
        self.textureUploadCount = textureUploadCount
        self.texturePruneCount = texturePruneCount
        self.textureResourceCacheCount = textureResourceCacheCount
        self.textureResourceMemoryByteCount = textureResourceMemoryByteCount
        self.transientRenderMemory = transientRenderMemory
        self.transientRenderMemoryByteCount = transientRenderMemoryByteCount
        self.realisticPreviewResolvedBackend = realisticPreviewResolvedBackend
        self.realisticPreviewWidth = realisticPreviewWidth
        self.realisticPreviewHeight = realisticPreviewHeight
        self.realisticPreviewSampleCount = realisticPreviewSampleCount
        self.realisticPreviewRequestedUpscaler = realisticPreviewRequestedUpscaler
        self.realisticPreviewAppliedUpscaler = realisticPreviewAppliedUpscaler
        self.realisticPreviewPresentationWidth = realisticPreviewPresentationWidth
        self.realisticPreviewPresentationHeight = realisticPreviewPresentationHeight
        self.realisticPreviewAccelerationBuildTimeSeconds = realisticPreviewAccelerationBuildTimeSeconds
        self.realisticPreviewAccelerationDidReuse = realisticPreviewAccelerationDidReuse
        self.realisticPreviewAccelerationPrimitiveCount = realisticPreviewAccelerationPrimitiveCount
        self.realisticPreviewAccelerationInstanceCount = realisticPreviewAccelerationInstanceCount
        self.lightCount = lightCount
    }
}
 
/// Backend-neutral result of an offscreen still render. Pixels are tightly
/// packed RGBA8, row-major, top row first; hosts encode their own image format.
public struct RenderedImage: Sendable {
    public let width: Int
    public let height: Int
    public let rgba8Pixels: [UInt8]

    public init(width: Int, height: Int, rgba8Pixels: [UInt8]) {
        self.width = width
        self.height = height
        self.rgba8Pixels = rgba8Pixels
    }
}

/// Renderer-owned state for prepared HDR image-based lighting data.
public enum RendererEnvironmentIBLPreparationState: Sendable, Equatable {
    /// No HDR environment is selected.
    case none
    /// An HDR environment is selected, but diffuse/specular IBL maps are not ready yet.
    case preparing
    /// Prepared diffuse/specular IBL maps are ready, either restored from disk or built by Metal.
    case ready
    /// Preparation failed. The associated string is intended for diagnostics/logging.
    case failed(String)
}

/// The host-facing rendering interface the engine drives each frame, plus the editor-facing
/// settings a host can toggle. Most settings have default (no-op) implementations in the extension
/// below, so a backend (or a test stub) only needs to provide the core: ``device``, ``stats``,
/// ``attachTo(view:)``, ``updateDrawableSize(to:)``, ``clearResourceCache()``, the
/// `setEnvironmentTexture` pair, and the two `render` entry points. ``MetalRenderer`` is the
/// production implementation.
@MainActor
public protocol Renderer: AnyObject {
    /// The Metal device backing this renderer.
    var device: MTLDevice { get }
    var isWireframeModeEnabled: Bool { get set }
    var renderMode: RendererMode { get set }
    var realisticPreviewBackend: RealisticPreviewBackendKind { get set }
    var realisticPreviewMaximumDimension: Int { get set }
    var realisticPreviewSettings: RendererRealisticPreviewSettings { get set }
    var debugViewMode: RendererDebugViewMode { get set }
    /// The selected quality tier, or `nil` for custom settings. Concrete renderers should apply
    /// the preset's complete ``RendererQualitySettings`` when this is assigned.
    var qualityPreset: RendererQualityPreset? { get set }
    var exposure: Float { get set }
    var toneMappingMode: RendererToneMappingMode { get set }
    var shadowSettings: RendererShadowSettings { get set }
    var volumetric: RendererVolumetricSettings { get set }
    var viewportGrid: RendererViewportGridSettings? { get set }
    var viewportOverlays: RendererViewportOverlaySettings? { get set }
    var objectOutlines: RendererObjectOutlineSettings? { get set }
    var environmentTexture: MTLTexture? { get set }
    var environmentCacheDirectory: URL? { get set }
    var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState { get }
    var environmentIntensity: Float { get set }
    /// `true` while the renderer is preparing background resources whose completion should be
    /// picked up by another frame, even in on-demand hosts.
    var hasPendingRenderResources: Bool { get }
    /// `true` while the renderer still wants additional frames even though scene inputs are
    /// unchanged — e.g. a progressive realistic-preview/path-traced image still accumulating
    /// samples toward convergence, or denoise/upscale that needs more passes.
    ///
    /// On-demand hosts should keep rendering while this is `true` and stop once it returns `false`
    /// (the image has converged), so the GPU idles instead of refreshing a finished static frame.
    /// - Important: This is a self-terminating keepalive, not an "always continuous" flag.
    var wantsContinuousRendering: Bool { get }
    /// Enables expensive per-frame diagnostics such as renderer memory totals.
    ///
    /// Keep this disabled unless a host is actively showing a diagnostics UI or
    /// recording a profiling sample; cheap counters in `stats` stay available.
    var collectsDetailedStats: Bool { get set }
    /// The latest per-frame diagnostics (see ``RendererStats``).
    var stats: RendererStats { get }
    /// Experimental A/B toggle: route the realtime raster colour pipeline through the render-graph
    /// backend instead of the classic inline sequence. A default (off, no-op) is provided, so only
    /// backends that implement a graph path need to override it.
    var useRenderGraph: Bool { get set }
    /// Encode live raster frames through an off-main worker when the host uses the completion-based
    /// render entry point. A default (off, no-op) is provided, so synchronous renderers ignore it.
    var usesAsyncRenderWorker: Bool { get set }
    /// Build per-tile forward light lists on the GPU (compute) instead of on the CPU. A default
    /// (off, no-op) is provided, so only backends with a GPU path need to override.
    var useGPULightTiling: Bool { get set }
    /// Frustum-cull point/spot lights whose influence range can't reach the camera frustum (drops
    /// their shading + shadow work). A default (off, no-op) is provided.
    var cullsLightsOutsideFrustum: Bool { get set }
    /// Collect the scene from a persistent spatial index instead of walking the graph every frame.
    /// A default (off, no-op) is provided.
    var useSpatialIndex: Bool { get set }
    /// Build the GPU Hi-Z depth pyramid each frame for visibility classification.
    /// A default (off, no-op) is provided.
    var buildsHiZPyramid: Bool { get set }
    /// Previous-frame GPU Hi-Z culling. Backends that support it must keep it gated by conservative
    /// reset rules and must not cull editor chrome, transparent surfaces, or shadow-caster lists.
    var usesHiZVisibilityCulling: Bool { get set }
    /// Reuse a light's shadow map across frames while it and the shadow casters are unchanged
    /// (static-shadow caching). A default (off, no-op) is provided.
    var cacheStaticShadows: Bool { get set }

    /// Binds the renderer to a Metal view and creates view-dependent resources.
    func attachTo(view: MTKView) throws
    /// Updates render targets for a new drawable size (in pixels).
    func updateDrawableSize(to size: CGSize)
    /// Drops cached GPU resources (mesh buffers, textures); call when switching scenes.
    func clearResourceCache()
    /// Sets the HDR environment texture directly, recording its source URL for IBL caching.
    func setEnvironmentTexture(_ texture: MTLTexture?, sourceURL: URL?)
    /// Loads and sets the HDR environment texture from `url`, caching prepared IBL maps under `cacheDirectory`.
    func setEnvironmentTexture(from url: URL, cacheDirectory: URL?) throws
    /// Renders `scene` through its active camera into the attached view.
    func render(scene: Scene)
    /// Renders `scene`, overriding the camera with `cameraOverride` (e.g. the editor viewport camera).
    func render(scene: Scene, cameraOverride: Node?)
    /// Renders `scene` and invokes `completion` after the frame's renderer stats are ready.
    ///
    /// Synchronous renderers call `completion` before returning. Off-main renderers may return
    /// immediately and call `completion` later on the main actor once their worker has submitted the
    /// frame and published `stats`.
    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping () -> Void)

    /// Renders `scene` from `camera` to an offscreen RGBA8 image at `size`,
    /// supersampled by `supersampleFactor` and box-downsampled, with no editor
    /// chrome (grid/overlays/selection). Returns `nil` if the backend cannot
    /// produce the image. Does not require an attached view.
    ///
    /// - Performance: This is a synchronous, supersampled still render — potentially expensive for
    ///   large sizes or factors. Call it off the live render path (e.g. for export/thumbnails), not
    ///   every frame.
    func renderImage(scene: Scene, camera: Node, size: CGSize, supersampleFactor: Int) -> RenderedImage?
}

public extension Renderer {
    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping () -> Void) {
        render(scene: scene, cameraOverride: cameraOverride)
        completion()
    }

    func renderImage(scene: Scene, camera: Node, size: CGSize, supersampleFactor: Int) -> RenderedImage? {
        nil
    }

    /// Default: no graph backend. Backends that implement one (e.g. `MetalRenderer`) override this
    /// with a stored property.
    var useRenderGraph: Bool {
        get { false }
        set { }
    }

    /// Default: no async render worker.
    var usesAsyncRenderWorker: Bool {
        get { false }
        set { }
    }

    /// Default: no GPU light-tiling path. Backends that implement one override this with a stored property.
    var useGPULightTiling: Bool {
        get { false }
        set { }
    }

    /// Default: no light frustum culling. Backends that support it override this with a stored property.
    var cullsLightsOutsideFrustum: Bool {
        get { false }
        set { }
    }

    /// Default: no spatial index. Backends that support it override this with a stored property.
    var useSpatialIndex: Bool {
        get { false }
        set { }
    }

    /// Default: no Hi-Z pyramid. Backends that support it override this with a stored property.
    var buildsHiZPyramid: Bool {
        get { false }
        set { }
    }

    /// Default: no Hi-Z culling. Backends that support it override this with a stored property.
    var usesHiZVisibilityCulling: Bool {
        get { false }
        set { }
    }

    /// Default: no static-shadow caching. Backends that support it override this with a stored property.
    var cacheStaticShadows: Bool {
        get { false }
        set { }
    }
}

public extension Renderer {
    var renderMode: RendererMode {
        get { .realtime }
        set {}
    }

    var realisticPreviewBackend: RealisticPreviewBackendKind {
        get { .automatic }
        set {}
    }

    var realisticPreviewMaximumDimension: Int {
        get { 720 }
        set {}
    }

    var realisticPreviewSettings: RendererRealisticPreviewSettings {
        get { RendererRealisticPreviewSettings() }
        set {}
    }

    var debugViewMode: RendererDebugViewMode {
        get { .shaded }
        set {}
    }

    var qualityPreset: RendererQualityPreset? {
        get { nil }
        set {}
    }

    var exposure: Float {
        get { 0 }
        set {}
    }

    var toneMappingMode: RendererToneMappingMode {
        get { .none }
        set {}
    }

    var shadowSettings: RendererShadowSettings {
        get { RendererShadowSettings(isEnabled: false) }
        set {}
    }

    var volumetric: RendererVolumetricSettings {
        get { RendererVolumetricSettings() }
        set {}
    }

    var viewportGrid: RendererViewportGridSettings? {
        get { nil }
        set {}
    }

    var viewportOverlays: RendererViewportOverlaySettings? {
        get { nil }
        set {}
    }

    var objectOutlines: RendererObjectOutlineSettings? {
        get { nil }
        set {}
    }

    var environmentTexture: MTLTexture? {
        get { nil }
        set {}
    }

    var environmentCacheDirectory: URL? {
        get { nil }
        set {}
    }

    var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState {
        environmentTexture == nil ? .none : .ready
    }

    var environmentIntensity: Float {
        get { 1 }
        set {}
    }

    var hasPendingRenderResources: Bool { false }

    var wantsContinuousRendering: Bool { false }

    var collectsDetailedStats: Bool {
        get { false }
        set {}
    }

    var stats: RendererStats { RendererStats() }

    func clearResourceCache() {}

    func setEnvironmentTexture(_ texture: MTLTexture?, sourceURL: URL?) {
        environmentTexture = texture
    }

    func setEnvironmentTexture(from url: URL, cacheDirectory: URL? = nil) throws {
        if let cacheDirectory {
            environmentCacheDirectory = cacheDirectory
        }
        let texture = try TextureLoader(device: device).loadEquirectangularEnvironment(from: url)
        setEnvironmentTexture(texture, sourceURL: url)
    }

    func render(scene: Scene, cameraOverride: Node?) {
        render(scene: scene)
    }

    /// Applies a quality preset in full: both ``RendererShadowSettings`` and the realistic-preview
    /// settings. This is the backend-neutral convenience for hosts that want one-call preset setup.
    func applyQualityPreset(_ preset: RendererQualityPreset) {
        let settings = preset.settings
        qualityPreset = preset
        shadowSettings = settings.shadowSettings
    }
}
