// atomic-feature: renderer.frame_diagnostics
// atomic-feature: environment.fog sweep
// atomic-feature: environment.raster_resolution_scale sweep
// atomic-feature: editor.debug_views sweep

//
//  Renderer.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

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
    /// The velocity/motion target, as `±maxDisplayedMotionPixels` screen-space pixel deltas mapped to
    /// red (x) and green (y) around a neutral grey. Produced only while temporal AA is on.
    case velocity = 10
    /// The accumulated screen-space GI injection texture: the measured indirect bounce (RGB through a
    /// fixed Reinhard preview curve) that the *next* frame's forward pass adds. Produced only while
    /// SSGI is on.
    case screenSpaceGI = 11
    /// The screen-space reflection target before compositing (RGB through a fixed Reinhard preview
    /// curve). Produced only while SSR is on.
    case screenSpaceReflections = 12
    /// Layer 0 of the ray-traced shadow mask (white = lit, black = shadowed) — the strongest
    /// directional caster when one traces. Produced only while a light uses `.rayTraced` shadows.
    case rayTracedShadowMask = 13

    /// Whether this mode presents an intermediate render target instead of the composited image.
    ///
    /// Buffer visualizations do **not** change how the frame renders: the normal shaded pipeline runs
    /// (it is what produces the buffer being inspected — a velocity view with temporal AA switched off
    /// would have nothing to show), and only the final presentation is replaced. The other debug modes
    /// replace forward *shading*, which is why they deliberately disable temporal and post features.
    public var isBufferVisualization: Bool {
        switch self {
        case .velocity, .screenSpaceGI, .screenSpaceReflections, .rayTracedShadowMask: true
        default: false
        }
    }

    /// Whether the frame renders its normal shaded pipeline — plain shading or a buffer visualization.
    public var usesShadedPipeline: Bool { self == .shaded || isBufferVisualization }
}

/// Tone-mapping operator applied when converting the linear HDR result to display output.
public enum RendererToneMappingMode: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// No tone mapping (clamp).
    case none = 0
    /// Reinhard operator.
    case reinhard = 1
    /// Approximate ACES filmic curve.
    case acesApproximation = 2
    /// The same Narkowicz ACES rational, renormalized so the curve reaches display white at the ACES
    /// white point (scene luminance 11.2) instead of clipping at ≈7.2.
    ///
    /// ``acesApproximation`` clamps its rational to `[0, 1]`, and the unnormalized curve already
    /// crosses 1 around input 7.2 — every brighter pixel collapses onto one flat plateau, so a smooth
    /// highlight gradient (a specular lobe, a bloom core) grows a hard edge where the plateau starts.
    /// Dividing by the curve's value at 11.2 (≈1.0116) moves that crossing out to 11.2, where the
    /// curve is nearly flat, so the transition into white is gradual and the ring disappears. Below
    /// the knee the two modes differ by ≈1.2% — a slightly brighter, otherwise identical filmic look.
    case acesApproximationNormalized = 3

    public var renderSettingTitle: String {
        switch self {
        case .none: "None"
        case .reinhard: "Reinhard"
        case .acesApproximation: "ACES Approximation"
        case .acesApproximationNormalized: "ACES (Normalized White)"
        }
    }
}

/// When the realtime raster path runs its scene-colour pipeline in scene-referred HDR (linear
/// `rgba16Float` scene colour, exposure + tone mapping deferred to the post composite) instead of
/// writing display-referred colour from every forward shader.
///
/// Deferring the view transform is strictly higher quality: the forward pass, transparents, SSR, the
/// bloom mip chain and the reduced-resolution composites then all work on scene-referred radiance, so
/// there is exactly one quantisation — the final 8-bit write — instead of one before post and one
/// after, and a scene-referred bloom threshold above 1.0 becomes meaningful (on the display-referred
/// path the composite reads colour already clamped to `1.0`, so any threshold ≥ 1 extracts nothing).
///
/// - Note: This is a *cost* trade: an `rgba16Float` scene colour (and, under MSAA, an `rgba16Float`
///   multisampled colour attachment) doubles that attachment's bandwidth versus an 8-bit target.
public enum RendererHDROrderingMode: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// HDR ordering only where the temporal pipeline requires it — temporal AA (and screen-space GI,
    /// which builds on it). The default, and the historical behaviour: MSAA and single-sample frames
    /// without TAA keep the display-referred pipeline byte-identical.
    case temporalOnly = 0
    /// HDR ordering whenever the scene-colour/post pipeline is active in the shaded view, including
    /// under MSAA and on the offscreen still path. Falls back to the display-referred pipeline for
    /// any frame whose required format-matched pipeline variants cannot be built.
    case always = 1

    public var renderSettingTitle: String {
        switch self {
        case .temporalOnly: "Temporal Only"
        case .always: "Always"
        }
    }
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

    /// Creates sanitized distance-fog settings.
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

    /// Returns a sanitized copy of these settings.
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

extension RendererFogSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Fog",
        namespace: "fog",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "Fog"),
            .infer("color", \.color, visibleWhen: \.isEnabled),
            .infer("density", \.density, min: 0, max: 1, step: 0.005, visibleWhen: \.isEnabled),
            .infer(
                "startDistance", \.startDistance,
                min: 0, max: 100, step: 0.1, visibleWhen: \.isEnabled
            ),
            .infer("maxOpacity", \.maxOpacity, min: 0, max: 1, step: 0.01, visibleWhen: \.isEnabled)
        ]
    )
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
/// Participating-medium settings shared by raster and path-traced primary rays. Changing a consumed
/// transport parameter restarts progressive tracing and temporal histories. Raster-only resolution,
/// jitter and upsample settings preserve path-tracer accumulation.
public struct RendererVolumetricSettings: Equatable, Sendable {
    /// Whether the participating medium is evaluated.
    public var isEnabled: Bool
    /// Scattering coefficient/density. Higher values thicken shafts and haze. Clamped non-negative.
    public var scattering: Float
    /// Absorption coefficient. Together with scattering this forms extinction. Clamped non-negative.
    public var absorption: Float
    /// Henyey-Greenstein phase asymmetry in `[-0.95, 0.95]`; positive values favor forward scatter.
    public var anisotropy: Float
    /// Optional host override of the phase asymmetry for point and spot lights.
    /// When absent, these lights follow ``anisotropy`` like directional lights.
    public var localLightAnisotropy: Float?
    /// Constant ambient in-scatter color used for sky/fill contribution when the medium is lit.
    public var ambientColor: Vector3
    /// Multiplier for ``ambientColor``.
    public var ambientIntensity: Float
    /// Optional world-space extent of the medium. The camera may stand outside it.
    /// A missing, nonfinite or empty box selects the original unbounded medium.
    public var worldBounds: AxisAlignedBoundingBox? = nil
    /// Optional 32 × 32 occupancy over the XZ extent of `worldBounds`, extruded along Y.
    /// Row zero starts at minimum Z and bit zero at minimum X. A set bit contains medium.
    /// Nil fills the whole box. Ignored for an unbounded medium.
    public var footprintMask: SIMD32<UInt32>?
    /// Maximum distance through the medium, starting at its entry point.
    public var maxDistance: Float
    /// Raymarch sample count. Higher values reduce banding at increased cost. Clamped to `1...32`.
    public var sampleCount: Int
    /// Optional exponential height falloff. `0` disables height shaping; positive values make density
    /// decrease above ``height``.
    public var heightFalloff: Float
    /// Reference world-space height for ``heightFalloff``.
    public var height: Float
    /// Resolution of the deferred volumetric pass relative to the native target, clamped to
    /// `0.25...1`. The live raster path evaluates the volumetric integral in its own
    /// reduced-resolution pass (reconstructing world positions from the resolved opaque depth) and
    /// composites it back with ``upsampleFilter`` before the transparent pass and tone mapping, so
    /// volumetric cost scales with this knob instead of native (Retina) resolution. When the frame
    /// has no HDR scene-color intermediate or no shader-readable resolved depth, rendering falls
    /// back to the previous inline in-fragment march at native resolution. Offscreen stills
    /// (`renderImage`) always use the inline full-resolution march (quality path).
    ///
    /// Default `0.5` — a deliberate default migration from the original inline implementation; see
    /// the release changelog. `1` keeps the deferred pass at full resolution.
    public var resolutionScale: Float
    /// Per-pixel jitter of the raymarch start in `0...1`, using interleaved gradient noise. `1`
    /// (default) offsets each pixel's march start by up to one step length, replacing the visible
    /// layer banding of the fixed step grid with unstructured noise; `0` restores centered,
    /// unjittered steps (the original behavior). Applies to both the deferred pass and the inline
    /// fallback/still paths.
    public var jitterStrength: Float
    /// Filter used to composite the reduced-resolution volumetric result back to full resolution.
    /// Default ``RendererUpsampleFilter/depthAware``, which keeps opaque edges crisp; use
    /// ``RendererUpsampleFilter/bilinear`` to trade edge fidelity for a slightly cheaper composite.
    public var upsampleFilter: RendererUpsampleFilter

    /// Creates sanitized volumetric media settings.
    public init(
        isEnabled: Bool = false,
        scattering: Float = 0.03,
        absorption: Float = 0,
        anisotropy: Float = 0,
        localLightAnisotropy: Float? = nil,
        ambientColor: Vector3 = Vector3(0.6, 0.65, 0.7),
        ambientIntensity: Float = 0.2,
        maxDistance: Float = 60,
        sampleCount: Int = 8,
        heightFalloff: Float = 0,
        height: Float = 0,
        resolutionScale: Float = 0.5,
        jitterStrength: Float = 1,
        upsampleFilter: RendererUpsampleFilter = .depthAware,
        worldBounds: AxisAlignedBoundingBox? = nil,
        footprintMask: SIMD32<UInt32>? = nil
    ) {
        self.isEnabled = isEnabled
        if let box = worldBounds,
           box.min.x.isFinite, box.min.y.isFinite, box.min.z.isFinite,
           box.max.x.isFinite, box.max.y.isFinite, box.max.z.isFinite,
           box.min.x < box.max.x, box.min.y < box.max.y, box.min.z < box.max.z {
            self.worldBounds = box
            self.footprintMask = footprintMask
        }
        self.scattering = max(0, scattering)
        self.absorption = max(0, absorption)
        self.anisotropy = max(-0.95, min(0.95, anisotropy))
        self.localLightAnisotropy = localLightAnisotropy.flatMap {
            $0.isFinite ? max(-0.95, min(0.95, $0)) : nil
        }
        self.ambientColor = ambientColor
        self.ambientIntensity = max(0, ambientIntensity)
        self.maxDistance = max(0.001, maxDistance)
        self.sampleCount = max(1, min(32, sampleCount))
        self.heightFalloff = max(0, heightFalloff)
        self.height = height
        self.resolutionScale = max(0.25, min(1, resolutionScale))
        self.jitterStrength = max(0, min(1, jitterStrength))
        self.upsampleFilter = upsampleFilter
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererVolumetricSettings {
        RendererVolumetricSettings(
            isEnabled: isEnabled,
            scattering: scattering,
            absorption: absorption,
            anisotropy: anisotropy,
            localLightAnisotropy: localLightAnisotropy,
            ambientColor: ambientColor,
            ambientIntensity: ambientIntensity,
            maxDistance: maxDistance,
            sampleCount: sampleCount,
            heightFalloff: heightFalloff,
            height: height,
            resolutionScale: resolutionScale,
            jitterStrength: jitterStrength,
            upsampleFilter: upsampleFilter,
            worldBounds: worldBounds,
            footprintMask: footprintMask
        )
    }
}

extension RendererVolumetricSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Volumetric",
        namespace: "volumetric",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "Volumetric"),
            .infer(
                "scattering", \.scattering,
                min: 0, max: 1, step: 0.005, visibleWhen: \.isEnabled
            ),
            .infer(
                "absorption", \.absorption,
                min: 0, max: 1, step: 0.005, visibleWhen: \.isEnabled
            ),
            .infer(
                "anisotropy", \.anisotropy,
                min: -0.95, max: 0.95, step: 0.01, visibleWhen: \.isEnabled
            ),
            .infer("ambientColor", \.ambientColor, visibleWhen: \.isEnabled),
            .infer(
                "ambientIntensity", \.ambientIntensity,
                min: 0, max: 8, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer(
                "maxDistance", \.maxDistance,
                min: 0.001, max: 500, step: 0.1, visibleWhen: \.isEnabled
            ),
            .infer("sampleCount", \.sampleCount, min: 1, max: 32, step: 1, visibleWhen: \.isEnabled),
            .infer(
                "heightFalloff", \.heightFalloff,
                min: 0, max: 4, step: 0.01, visibleWhen: \.isEnabled
            ),
            .infer("height", \.height, visibleWhen: \.isEnabled),
            .infer(
                "resolutionScale", \.resolutionScale,
                min: 0.25, max: 1, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer(
                "jitterStrength", \.jitterStrength,
                min: 0, max: 1, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer("upsampleFilter", \.upsampleFilter, visibleWhen: \.isEnabled)
        ]
    )
}

extension RendererVolumetricSettings {
    var gpuBoundsMin: SIMD4<Float> {
        guard let p = worldBounds?.min else { return .zero }
        return SIMD4(p.x, p.y, p.z, 1)
    }

    var gpuBoundsMax: SIMD4<Float> {
        guard let p = worldBounds?.max else { return .zero }
        return SIMD4(p.x, p.y, p.z, footprintMask == nil ? 0 : 1)
    }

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

    var resolvedLocalLightAnisotropy: Float { localLightAnisotropy ?? anisotropy }

    /// `FrameUniforms.volumetricRender`: x=jitter strength; y is patched at frame assembly with
    /// the temporal dither frame (animated march noise and shadow PCF rotation under TAA, 0
    /// otherwise), z=phase asymmetry for point and spot lights, w=reserved.
    var gpuRender: SIMD4<Float> {
        SIMD4<Float>(max(0, min(1, jitterStrength)), 0, resolvedLocalLightAnisotropy, 0)
    }
}

/// Conservative bloom controls for the realtime raster post pass.
///
/// Bloom extracts high-luminance colour from the resolved scene, blurs it with a small fixed kernel,
/// and adds it back before color grading. The default matches Atomic's historical built-in bloom so
/// existing scenes keep their look; hosts can disable or tune it without changing material emission.
/// Offscreen stills apply bloom only when ``RenderImageOptions/includesPostProcessing`` is enabled.
/// Bloom blur algorithm.
public enum BloomQuality: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// Single-pass fixed-offset kernel (default; the historical behavior). Cheap, but a large ``radius``
    /// undersamples and shows concentric rings around bright points.
    case fixedKernel
    /// Progressive downsample → blur → upsample-accumulate over a half-res mip chain (dual-filter): a
    /// wide, soft, ringing-free glow at any ``radius``/``intensity``. A few extra half-res passes.
    case mipChain
}

/// Upsample filter used to composite a reduced-resolution side target back to full resolution.
public enum RendererUpsampleFilter: CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// Plain bilinear magnification. Cheapest; can soften edges against opaque geometry.
    case bilinear
    /// Bilateral upsample weighted by full-resolution depth, so edges against opaque geometry stay crisp.
    /// Dedicated renderer effects use this when they own valid reduced- and full-resolution depth inputs.
    /// The generic ``ShaderMaterial/reducedResolution`` path currently resolves this request to
    /// ``bilinear`` because its side target does not provide that complete depth contract.
    case depthAware
}

/// Temporal-reconstruction mode for a reduced-resolution pass.
public enum RendererTemporalReconstructionMode: Sendable, Equatable {
    /// Plain spatial reduced-resolution: render at `scale`, upsample, composite. No history.
    case off
    /// Reserved reconstruction policy. The current Metal reduced-material path falls back to its spatial
    /// render+upsample path; no temporal history is allocated yet. `sampleFraction` and
    /// `historyReprojection` describe the future history implementation without silently enabling it.
    case reconstruct(sampleFraction: Float, historyReprojection: Bool)
}

/// Opt-in reduced-resolution settings for a host-flagged expensive fragment pass or `ShaderMaterial`.
/// **Generic**: the current Metal backend renders the flagged work into a lower-
/// resolution HDR side target and spatially composites it before tone mapping, while opaque geometry,
/// bloom, and UI stay full native resolution. `scale = 1` is the identity. The temporal field is reserved
/// for a future history implementation.
///
/// For a `ShaderMaterial`, the reduced target is composited as an outer post-transparent layer. Reduced
/// draws are sorted back-to-front among themselves, but they cannot interleave with ordinary transparent
/// draws. The current generic material path always uses bilinear upsampling; dedicated volumetric/AO
/// effects may use ``RendererUpsampleFilter/depthAware`` because they supply their own valid depth inputs.
public struct RendererReducedResolutionSettings: Equatable, Sendable {
    /// Fraction of native resolution to render the flagged work at (e.g. `0.5` = half res). Clamped to
    /// `(0, 1]`; `1` disables the reduction (identity path).
    public var scale: Float
    /// Temporal reconstruction mode (`.off` = plain spatial reduced res).
    public var temporal: RendererTemporalReconstructionMode
    /// Requested filter for compositing the reduced side target back to full resolution. The generic
    /// `ShaderMaterial` path currently uses bilinear even when this is explicitly
    /// ``RendererUpsampleFilter/depthAware``; the value remains representable for source compatibility
    /// and for renderer-owned passes with valid reduced/full-resolution depth.
    public var upsample: RendererUpsampleFilter

    /// Creates reduced-resolution settings. `scale` is clamped to `(0, 1]`.
    public init(
        scale: Float,
        temporal: RendererTemporalReconstructionMode = .off,
        upsample: RendererUpsampleFilter = .bilinear
    ) {
        self.scale = min(1, max(0.0001, scale))
        self.temporal = temporal
        self.upsample = upsample
    }

    /// Whether these settings actually reduce resolution (`scale < 1`). At `scale == 1` the flagged work
    /// renders at full res and the mechanism is the identity path.
    public var reducesResolution: Bool { scale < 1 }

    /// Effective filter for the generic `ShaderMaterial` side-target path. Depth-aware reconstruction
    /// must not be enabled until that path supplies both reduced-layer depth and full-resolution opaque
    /// depth with a defined sampling/occlusion contract.
    var effectiveShaderMaterialUpsampleFilter: RendererUpsampleFilter { .bilinear }
}

public struct RendererBloomSettings: Equatable, Sendable {
    /// Whether bloom is applied in the raster post pass.
    public var isEnabled: Bool
    /// Luminance threshold where bloom starts. Clamped to `0...16`.
    public var threshold: Float
    /// Bloom multiplier. `1` preserves Atomic's historical conservative bloom strength. Clamped to
    /// `0...8`.
    public var intensity: Float
    /// Blur spread. For ``BloomQuality/fixedKernel`` this scales the fixed sample kernel; for
    /// ``BloomQuality/mipChain`` it scales the upsample filter width (smooth wide glow). Clamped to
    /// `0.25...8`.
    public var radius: Float
    /// Smooth transition width above ``threshold``. Clamped to `0.001...8`.
    public var softKnee: Float
    /// Blur algorithm. Defaults to ``BloomQuality/fixedKernel`` (byte-for-byte the historical bloom).
    public var quality: BloomQuality

    /// Creates sanitized bloom settings.
    public init(
        isEnabled: Bool = true,
        threshold: Float = 0.78,
        intensity: Float = 1,
        radius: Float = 1,
        softKnee: Float = 0.22,
        quality: BloomQuality = .fixedKernel
    ) {
        self.isEnabled = isEnabled
        self.threshold = max(0, min(16, threshold))
        self.intensity = max(0, min(8, intensity))
        self.radius = max(0.25, min(8, radius))
        self.softKnee = max(0.001, min(8, softKnee))
        self.quality = quality
    }

    /// Whether this frame runs the multi-pass mip-chain bloom.
    public var usesMipChain: Bool { isEnabled && quality == .mipChain }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererBloomSettings {
        RendererBloomSettings(
            isEnabled: isEnabled,
            threshold: threshold,
            intensity: intensity,
            radius: radius,
            softKnee: softKnee,
            quality: quality
        )
    }
}

extension RendererBloomSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Bloom",
        namespace: "bloom",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "Bloom"),
            .infer("threshold", \.threshold, min: 0, max: 16, step: 0.05, visibleWhen: \.isEnabled),
            .infer("intensity", \.intensity, min: 0, max: 8, step: 0.05, visibleWhen: \.isEnabled),
            .infer("radius", \.radius, min: 0.25, max: 8, step: 0.05, visibleWhen: \.isEnabled),
            .infer("softKnee", \.softKnee, min: 0.001, max: 8, step: 0.01, visibleWhen: \.isEnabled),
            .infer("quality", \.quality, visibleWhen: \.isEnabled)
        ]
    )
}

/// Final-image color grading for the realtime raster path, applied in the post pass after the bloom
/// composite and tone mapping. Order of operations: tint multiply → contrast about mid-gray →
/// saturation → lift, then clamp to `0...1`. Offscreen stills apply grading only when
/// ``RenderImageOptions/includesPostProcessing`` is enabled. Values are clamped on init; the default
/// is identity and disabled.
public struct RendererColorGradeSettings: Equatable, Sendable {
    /// Whether grading is applied. When `false`, the post pass leaves the composited image unchanged.
    public var isEnabled: Bool
    /// Per-channel multiplicative tint (white balance). `(1, 1, 1)` is neutral.
    public var tint: Vector3
    /// Saturation: `0` is grayscale, `1` is unchanged, `>1` boosts. Clamped to `0...4`.
    public var saturation: Float
    /// Contrast about mid-gray, the middle of the sRGB scale: `1` is unchanged, higher values darken shadows
    /// and brighten highlights, lower values pull both towards mid-gray. The curve keeps black and white in
    /// place, so raising the contrast doesn't clip dark or bright detail. `0` turns the image into flat mid-gray.
    /// Clamped to `0...4`.
    public var contrast: Float
    /// Lift added to all channels after grading, raising the black floor. Clamped to `-1...1`.
    public var lift: Float
    /// Vignette strength. `0` (the default) is off — the final composite is
    /// byte-identical to a build without vignette, so the raster path is unchanged. `1` fully darkens
    /// the corners to black. Clamped to `0...1`. Applied last in the shared post composite (after the
    /// bloom composite, tone mapping, and grading), so it works on both the raster and path-tracer
    /// still paths regardless of whether ``isEnabled`` grading is on.
    public var vignetteIntensity: Float
    /// Corner-normalized radius where the vignette darkening completes: `1` reaches the image corners,
    /// smaller values pull the darkening toward the center. Clamped to `0.1...1.5`.
    public var vignetteRadius: Float
    /// Smoothstep falloff width inward from ``vignetteRadius`` (larger = softer, wider gradient).
    /// Clamped to `0.01...1.5`.
    public var vignetteSoftness: Float

    /// Creates sanitized colour-grading settings.
    public init(
        isEnabled: Bool = false,
        tint: Vector3 = Vector3(1, 1, 1),
        saturation: Float = 1,
        contrast: Float = 1,
        lift: Float = 0,
        vignetteIntensity: Float = 0,
        vignetteRadius: Float = 1,
        vignetteSoftness: Float = 0.6
    ) {
        self.isEnabled = isEnabled
        self.tint = tint
        self.saturation = max(0, min(4, saturation))
        self.contrast = max(0, min(4, contrast))
        self.lift = max(-1, min(1, lift))
        self.vignetteIntensity = max(0, min(1, vignetteIntensity))
        self.vignetteRadius = max(0.1, min(1.5, vignetteRadius))
        self.vignetteSoftness = max(0.01, min(1.5, vignetteSoftness))
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererColorGradeSettings {
        RendererColorGradeSettings(
            isEnabled: isEnabled,
            tint: tint,
            saturation: saturation,
            contrast: contrast,
            lift: lift,
            vignetteIntensity: vignetteIntensity,
            vignetteRadius: vignetteRadius,
            vignetteSoftness: vignetteSoftness
        )
    }
}

extension RendererColorGradeSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Color Grading",
        namespace: "colorGrading",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "Grade"),
            .infer("tint", \.tint, visibleWhen: \.isEnabled),
            .infer("saturation", \.saturation, min: 0, max: 4, step: 0.05, visibleWhen: \.isEnabled),
            .infer("contrast", \.contrast, min: 0, max: 4, step: 0.05, visibleWhen: \.isEnabled),
            .infer("lift", \.lift, min: -1, max: 1, step: 0.01, visibleWhen: \.isEnabled),
            .infer(
                "vignetteIntensity", \.vignetteIntensity,
                title: "Vignette", min: 0, max: 1, step: 0.01
            ),
            .infer(
                "vignetteRadius", \.vignetteRadius,
                title: "Vignette Radius", min: 0.1, max: 1.5, step: 0.01
            ),
            .infer(
                "vignetteSoftness", \.vignetteSoftness,
                title: "Vignette Softness", min: 0.01, max: 1.5, step: 0.01
            )
        ]
    )
}

/// How ``RendererAmbientOcclusionSettings`` interprets the sampling radius.
public enum RendererAmbientOcclusionRadiusMode: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// ``RendererAmbientOcclusionSettings/radius`` is a fixed distance in output pixels
    /// (historical behavior, byte-for-byte unchanged). Occlusion reach shrinks in world space as
    /// output resolution grows or geometry recedes from the camera.
    case pixels = 0
    /// ``RendererAmbientOcclusionSettings/worldRadius`` is a distance in world units (metres),
    /// projected to pixels per fragment from the resolved depth, so occlusion reach is
    /// resolution- and distance-independent. Requires a perspective camera (the engine's
    /// ``CameraComponent`` projection). Uses a paired-sample concavity estimator (per-pixel
    /// rotated axes, two step distances, horizon-slope weighting), so flat surfaces at grazing
    /// view angles do not self-occlude.
    case world = 1
}

/// The estimator the screen-space ambient occlusion evaluates.
public enum RendererAmbientOcclusionTechnique: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// The historical paired-sample concavity estimator (pixel- or world-radius mode) —
    /// byte-for-byte the pre-item-25 output. Default this release; GTAO promotion is a later,
    /// separate decision.
    case ssao = 0
    /// Ground-truth-based ambient occlusion: horizon-slice sampling around the view vector with
    /// cosine-weighted visibility integration over a depth-reconstructed normal, plus a thin-
    /// occluder (thickness) heuristic. Always world-radius (reads ``RendererAmbientOcclusionSettings/worldRadius``
    /// regardless of ``RendererAmbientOcclusionSettings/radiusMode``); requires a perspective
    /// camera. Deliberately different (more physical) darkening than ``ssao`` — grazing surfaces
    /// stop self-occluding and creases integrate the actual unoccluded arc. With TAA on
    /// (``RendererAntiAliasingMode/temporal``) the per-pixel sampling noise accumulates over the
    /// TAA history for free; standalone it dithers like the SSAO slot does today.
    case gtao = 1

    public var renderSettingTitle: String {
        switch self {
        case .ssao: "SSAO"
        case .gtao: "GTAO"
        }
    }
}

/// Quality tier for ``RendererAmbientOcclusionTechnique/gtao`` (slice/step budget per pixel).
public enum RendererAmbientOcclusionQuality: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// 2 horizon slices × 4 steps per side (16 depth taps) — the reduced-resolution default.
    case balanced = 0
    /// 3 horizon slices × 6 steps per side (36 depth taps) — for stills or full-resolution AO.
    case high = 1

    /// GTAO slice count for this tier.
    var sliceCount: Int { self == .high ? 3 : 2 }
    /// GTAO horizon-march steps per side for this tier.
    var stepsPerSide: Int { self == .high ? 6 : 4 }
}

/// Screen-space ambient occlusion for the realtime raster path. This is a post-process contact
/// shadow approximation that samples the resolved depth buffer after opaque raster rendering and
/// before editor/host overlays. Offscreen stills apply AO only when
/// ``RenderImageOptions/includesPostProcessing`` is enabled. It is intentionally conservative: the
/// default is disabled and leaves existing scenes unchanged.
public struct RendererAmbientOcclusionSettings: Equatable, Sendable {
    /// Whether screen-space AO is applied in the live raster post pass.
    public var isEnabled: Bool
    /// Multiplier for the darkening amount. Clamped to `0...2`.
    public var intensity: Float
    /// Sampling radius in output pixels, used when ``radiusMode`` is
    /// ``RendererAmbientOcclusionRadiusMode/pixels``. Clamped to `1...24`.
    public var radius: Float
    /// Minimum depth delta before a neighboring pixel can occlude the current pixel. Clamped to be
    /// non-negative; larger values reduce halos and false contact shadows. In
    /// ``RendererAmbientOcclusionRadiusMode/pixels`` mode this compares nonlinear device depth
    /// (typical values ~0.002); in ``RendererAmbientOcclusionRadiusMode/world`` mode it is a
    /// view-space distance in metres (typical values 0.005–0.05).
    public var bias: Float
    /// How the sampling radius is interpreted. Defaults to
    /// ``RendererAmbientOcclusionRadiusMode/pixels``, which preserves the historical output
    /// exactly; ``RendererAmbientOcclusionRadiusMode/world`` reads ``worldRadius`` instead of
    /// ``radius``.
    public var radiusMode: RendererAmbientOcclusionRadiusMode
    /// Sampling radius in world units (metres), used when ``radiusMode`` is
    /// ``RendererAmbientOcclusionRadiusMode/world``. Clamped to `0.01...10`. The per-fragment
    /// projected radius is bounded to a sane pixel range (1...64 px) so cost and cache behavior
    /// stay bounded when geometry is very close to the camera.
    public var worldRadius: Float
    /// Resolution of the ambient-occlusion estimate relative to the native target, clamped to
    /// `0.25...1`. When below `1`, the live raster path evaluates SSAO in its own reduced-resolution
    /// pass (sampling the full-resolution resolved depth) and the post composite reconstructs the
    /// full-resolution factor with a depth-aware bilateral upsample (``upsampleFilter``), so AO cost
    /// scales with this knob instead of native (Retina) resolution. AO is low-frequency, so half
    /// resolution is nearly lossless while the paired-sample world estimator — otherwise
    /// resolution-bound — costs about a quarter as much.
    ///
    /// Default `1` — the historical full-resolution inline path, byte-for-byte unchanged (the
    /// reduced pass is skipped entirely). When the frame has no HDR scene-color intermediate or no
    /// shader-readable resolved depth, rendering falls back to the inline full-resolution estimate
    /// regardless of this value. Offscreen stills (`renderImage`) always evaluate AO inline at full
    /// resolution (quality path).
    public var resolutionScale: Float
    /// Filter used to reconstruct the full-resolution AO factor from the reduced-resolution pass.
    /// Default ``RendererUpsampleFilter/depthAware``, which weights the reduced taps by resolved
    /// depth so contact darkening stays crisp against silhouette edges; use
    /// ``RendererUpsampleFilter/bilinear`` for a slightly cheaper, softer upsample. Only consulted
    /// when ``resolutionScale`` is below `1`.
    public var upsampleFilter: RendererUpsampleFilter
    /// Depth-aware spatial denoise applied to the AO factor before the composite, clamped to
    /// `0...1`. `0` (default) skips the filter entirely — the estimator's raw interleaved-gradient
    /// noise reaches the frame, byte-for-byte the historical output. Above `0`, AO is evaluated
    /// into its own target (even at `resolutionScale == 1`) and a bilateral blur runs over it —
    /// the strength widens the spatial kernel, while depth weighting keeps contact edges crisp.
    /// The estimators are dithered by design (games always pair them with exactly this filter);
    /// without it, high `intensity` values expose raw noise TAA alone cannot settle, because the
    /// neighborhood clamp keeps rejecting a high-variance history.
    public var denoiseStrength: Float
    /// The occlusion estimator. Default ``RendererAmbientOcclusionTechnique/ssao`` preserves the
    /// historical output byte-for-byte; ``RendererAmbientOcclusionTechnique/gtao`` upgrades the
    /// kernel to horizon-slice sampling with cosine-weighted visibility and reuses the
    /// same intensity/world-radius/reduced-resolution/upsample plumbing.
    public var technique: RendererAmbientOcclusionTechnique
    /// GTAO slice/step budget (``technique`` == `.gtao` only). Default `.balanced`.
    public var quality: RendererAmbientOcclusionQuality

    /// Creates sanitized ambient-occlusion settings.
    public init(
        isEnabled: Bool = false,
        intensity: Float = 0.35,
        radius: Float = 4,
        bias: Float = 0.002,
        radiusMode: RendererAmbientOcclusionRadiusMode = .pixels,
        worldRadius: Float = 0.5,
        resolutionScale: Float = 1,
        upsampleFilter: RendererUpsampleFilter = .depthAware,
        denoiseStrength: Float = 0,
        technique: RendererAmbientOcclusionTechnique = .ssao,
        quality: RendererAmbientOcclusionQuality = .balanced
    ) {
        self.isEnabled = isEnabled
        self.intensity = max(0, min(2, intensity))
        self.radius = max(1, min(24, radius))
        self.bias = max(0, bias)
        self.radiusMode = radiusMode
        self.worldRadius = max(0.01, min(10, worldRadius))
        self.resolutionScale = max(0.25, min(1, resolutionScale))
        self.upsampleFilter = upsampleFilter
        self.denoiseStrength = max(0, min(1, denoiseStrength))
        self.technique = technique
        self.quality = quality
    }

    /// Whether AO is evaluated in the reduced-resolution pass this frame (``resolutionScale`` below
    /// `1`). At `resolutionScale == 1` the estimator runs inline in the post composite at full
    /// resolution (the historical path).
    public var usesReducedResolution: Bool { resolutionScale < 1 }

    /// Whether the depth-aware spatial denoise runs on the AO factor this frame. Forces the
    /// dedicated AO target even at ``resolutionScale`` `1` (the filter needs a texture to read).
    public var usesDenoise: Bool { isEnabled && denoiseStrength > 0 }

    /// Whether the estimator reads ``worldRadius``. ``RendererAmbientOcclusionTechnique/gtao`` is
    /// always world-radius, and world-radius SSAO routes to the same horizon kernel; only pixel-mode
    /// SSAO reads ``radius`` and ``bias``. The schema below gates the controls on this so the
    /// Inspector never shows a radius slider the active estimator ignores.
    public var usesWorldRadius: Bool { technique == .gtao || radiusMode == .world }

    /// Schema gate: the pixel-radius controls (``radius``, ``bias``) apply to the active estimator.
    var showsPixelRadiusControls: Bool { isEnabled && !usesWorldRadius }
    /// Schema gate: ``worldRadius`` applies to the active estimator.
    var showsWorldRadiusControl: Bool { isEnabled && usesWorldRadius }
    /// Schema gate: ``radiusMode`` only matters for SSAO — GTAO ignores it.
    var showsRadiusModeControl: Bool { isEnabled && technique == .ssao }
    /// Schema gate: ``quality`` is the GTAO slice/step budget.
    var showsQualityControl: Bool { isEnabled && technique == .gtao }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererAmbientOcclusionSettings {
        RendererAmbientOcclusionSettings(
            isEnabled: isEnabled,
            intensity: intensity,
            radius: radius,
            bias: bias,
            radiusMode: radiusMode,
            worldRadius: worldRadius,
            resolutionScale: resolutionScale,
            upsampleFilter: upsampleFilter,
            denoiseStrength: denoiseStrength,
            technique: technique,
            quality: quality
        )
    }
}

extension RendererAmbientOcclusionSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Ambient Occlusion",
        namespace: "ambientOcclusion",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "AO"),
            .infer(
                "intensity", \.intensity,
                title: "AO Intensity", min: 0, max: 2, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer("technique", \.technique, visibleWhen: \.isEnabled),
            .infer("quality", \.quality, visibleWhen: \.showsQualityControl),
            .infer("radiusMode", \.radiusMode, visibleWhen: \.showsRadiusModeControl),
            .infer(
                "radius", \.radius,
                title: "Pixel Radius", min: 1, max: 24, step: 0.5, visibleWhen: \.showsPixelRadiusControls
            ),
            .infer("bias", \.bias, min: 0, max: 0.1, step: 0.001, visibleWhen: \.showsPixelRadiusControls),
            .infer(
                "worldRadius", \.worldRadius,
                min: 0.01, max: 10, step: 0.05, visibleWhen: \.showsWorldRadiusControl
            ),
            .infer(
                "resolutionScale", \.resolutionScale,
                min: 0.25, max: 1, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer("upsampleFilter", \.upsampleFilter, visibleWhen: \.isEnabled),
            .infer(
                "denoiseStrength", \.denoiseStrength,
                title: "Denoise", min: 0, max: 1, step: 0.05, visibleWhen: \.isEnabled
            )
        ]
    )
}

/// Screen-space reflection (SSR) settings for the live raster post pipeline.
///
/// SSR reflects the on-screen scene off glossy surfaces (floors, mirrors, polished metal) by marching
/// the depth buffer. It uses a G-buffer prepass (world normal + roughness + metallic) and the captured
/// scene color, so it adds cost only while ``isEnabled``. Reflections are screen-space, so geometry
/// outside the frame or behind other geometry cannot be reflected — the renderer fades those misses.
public struct RendererScreenSpaceReflectionSettings: Equatable, Sendable {
    /// Whether SSR is applied in the live raster post pass.
    public var isEnabled: Bool
    /// Overall reflection strength. Clamped to `0...1`.
    public var intensity: Float
    /// Maximum reflection ray distance in world units. Clamped to be positive.
    public var maxRayDistance: Float
    /// Depth-comparison tolerance (world units) for accepting a ray hit. Clamped to be positive.
    public var thickness: Float
    /// Surfaces rougher than this get no reflection (SSR cannot represent very blurry reflections
    /// cheaply). Clamped to `0...1`.
    public var maxRoughness: Float
    /// Fraction of the screen edge over which reflections fade out, to hide ray exits. Clamped `0...0.5`.
    public var edgeFade: Float
    /// Number of ray-march steps. Clamped to `8...256`.
    public var stepCount: Int
    /// Roughness cone-blur strength (stage 1a). While `> 0`, the ray-march samples a
    /// roughness-scaled mip of the prefiltered scene-color copy — rough surfaces get blurred
    /// reflections instead of fading toward the sharp-only cutoff — and the roughness fade holds
    /// full strength until near ``maxRoughness``. `0` restores the legacy sharp march + linear
    /// fade exactly (no mip generation is encoded). Scales the cone's tangent, so values above 1
    /// exaggerate the blur. Clamped `0...4`, default `1`.
    public var coneBlurStrength: Float
    /// Whether the live TAA path stabilizes reflections temporally (stage 1b): the
    /// march writes a dedicated reflection target that accumulates over a velocity-reprojected
    /// history (the SSGI pattern — 3×3 min-max clamp, Karis luminance-weighted feedback, shared
    /// TAA invalidation triggers) before compositing into the scene color. Engages only while
    /// temporal AA is active; otherwise (and for offscreen stills) the direct additive composite
    /// runs unchanged. Default `true`.
    public var isTemporalStabilizationEnabled: Bool
    /// Whether reflection rays that the screen-space march cannot resolve — geometry offscreen,
    /// behind the camera, or occluded on screen — fall back to a hardware ray trace through the
    /// shared acceleration structure. Hits are
    /// shaded approximately (explicit emission + base color × [constant ambient + diffuse IBL +
    /// one occlusion-tested directional light]; textures contribute their base-color factor only),
    /// then run the same reflectivity/fade/temporal chain as march hits. Under the temporal
    /// stabilizer, rough surfaces jitter the ray inside the cone-blur lobe and converge to a
    /// blurred reflection. Requires ``RendererCapabilities/supportsRayTracing``;
    /// unsupported devices and disabled frames keep the march-only behavior byte-identically.
    /// Default `false`.
    public var isRayTracedFallbackEnabled: Bool
    /// Whether reflections replace the environment in the surfaces' own specular lobes instead of being
    /// added over the finished picture. The trace then runs before the forward pass, against this frame's
    /// depth and the last frame's temporally resolved color, and each surface weighs it by its own lobes,
    /// a clear coat's included: lacquered wood, gloss laminate, glazed ceramic. Needs temporal
    /// anti-aliasing in HDR (`antiAliasing = .temporal`, like screen-space GI), does nothing without it
    /// and in offscreen stills, and ignores the temporal stabilizer and the ray-traced fallback.
    /// Default `false`.
    public var replacesEnvironment: Bool

    /// Creates sanitized screen-space reflection settings.
    public init(
        isEnabled: Bool = false,
        intensity: Float = 0.6,
        maxRayDistance: Float = 30,
        thickness: Float = 0.5,
        maxRoughness: Float = 0.6,
        edgeFade: Float = 0.1,
        stepCount: Int = 64,
        coneBlurStrength: Float = 1,
        isTemporalStabilizationEnabled: Bool = true,
        isRayTracedFallbackEnabled: Bool = false,
        replacesEnvironment: Bool = false
    ) {
        self.isEnabled = isEnabled
        self.intensity = max(0, min(1, intensity))
        self.maxRayDistance = max(0.01, maxRayDistance)
        self.thickness = max(0.0001, thickness)
        self.maxRoughness = max(0, min(1, maxRoughness))
        self.edgeFade = max(0, min(0.5, edgeFade))
        self.stepCount = max(8, min(256, stepCount))
        self.coneBlurStrength = max(0, min(4, coneBlurStrength))
        self.isTemporalStabilizationEnabled = isTemporalStabilizationEnabled
        self.isRayTracedFallbackEnabled = isRayTracedFallbackEnabled
        self.replacesEnvironment = replacesEnvironment
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererScreenSpaceReflectionSettings {
        RendererScreenSpaceReflectionSettings(
            isEnabled: isEnabled,
            intensity: intensity,
            maxRayDistance: maxRayDistance,
            thickness: thickness,
            maxRoughness: maxRoughness,
            edgeFade: edgeFade,
            stepCount: stepCount,
            coneBlurStrength: coneBlurStrength,
            isTemporalStabilizationEnabled: isTemporalStabilizationEnabled,
            isRayTracedFallbackEnabled: isRayTracedFallbackEnabled,
            replacesEnvironment: replacesEnvironment
        )
    }
}

extension RendererScreenSpaceReflectionSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Screen-Space Reflections",
        namespace: "screenSpaceReflection",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "SSR"),
            .infer(
                "intensity", \.intensity,
                title: "SSR Intensity", min: 0, max: 1, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer(
                "maxRayDistance", \.maxRayDistance,
                title: "SSR Distance", min: 0.01, max: 100, step: 0.1, visibleWhen: \.isEnabled
            ),
            .infer(
                "thickness", \.thickness,
                min: 0.0001, max: 5, step: 0.01, visibleWhen: \.isEnabled
            ),
            .infer(
                "maxRoughness", \.maxRoughness,
                title: "SSR Max Roughness", min: 0, max: 1, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer("edgeFade", \.edgeFade, min: 0, max: 0.5, step: 0.01, visibleWhen: \.isEnabled),
            .infer("stepCount", \.stepCount, min: 8, max: 256, step: 1, visibleWhen: \.isEnabled),
            .infer(
                "coneBlurStrength", \.coneBlurStrength,
                title: "SSR Cone Blur", min: 0, max: 4, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer(
                "isTemporalStabilizationEnabled", \.isTemporalStabilizationEnabled,
                title: "SSR Temporal", visibleWhen: \.isEnabled
            ),
            .infer(
                "isRayTracedFallbackEnabled", \.isRayTracedFallbackEnabled,
                title: "SSR RT Fallback", help: "Requires hardware ray tracing.",
                visibleWhen: \.isEnabled
            ),
            .infer(
                "replacesEnvironment", \.replacesEnvironment,
                title: "SSR Replaces Environment", help: "Requires temporal anti-aliasing.",
                visibleWhen: \.isEnabled
            )
        ]
    )
}

/// Anti-aliasing technique for the **realtime raster** viewport.
///
/// The two modes are alternatives — TAA replaces MSAA while it is on (the frame renders
/// single-sample with a jittered projection and resolves against reprojected history), so exactly
/// one technique pays its cost per frame. The offscreen still path (`renderImage`) ignores both:
/// it is always single-sample + supersampled.
public enum RendererAntiAliasingMode: Equatable, Sendable {
    /// Hardware multisampling at `samples` per pixel (clamped to the device-supported set
    /// `{1, 2, 4}`). The historical default (`4`); no temporal history, no ghosting, but shading
    /// runs per fragment and subpixel detail still shimmers under motion.
    case msaa(Int)
    /// Temporal anti-aliasing: single-sample render + per-frame Halton(2,3) projection jitter +
    /// history reprojection through the raster velocity target, with a YCoCg min-max neighborhood
    /// clamp against ghosting. Converges over ~a jitter cycle on static content; the renderer
    /// keeps an on-demand viewport awake for a bounded settle window after camera/content motion
    /// (see ``Renderer/wantsContinuousRendering``). Editor chrome (grid/gizmos/overlays) draws
    /// after the resolve and does not ghost, but shares the jittered projection — a bounded
    /// (±½ px) wobble accepted in this slice.
    case temporal
}

/// Anti-aliasing settings for the realtime raster viewport.
///
/// Default `.msaa(4)` preserves the historical output byte-for-byte. ``RendererAntiAliasingMode/temporal``
/// is opt-in this release (promotion to default is a later decision, after soak).
/// Specular anti-aliasing (``RendererSpecularAntialiasingSettings``) is independent and composes
/// with both modes — it widens rough specular lobes in the shader, which also reduces the
/// high-frequency specular flicker TAA would otherwise have to average out.
public struct RendererAntiAliasingSettings: Equatable, Sendable {
    /// The active technique. See ``RendererAntiAliasingMode``.
    public var mode: RendererAntiAliasingMode
    /// History blend factor for ``RendererAntiAliasingMode/temporal``: the fraction of the
    /// reprojected (clamped) history kept per frame. Clamped to `0.5...0.98`. Higher = smoother
    /// and slower to converge; lower = crisper and more shimmer. Default `0.9` (≈10-frame
    /// convergence time constant).
    public var temporalFeedback: Float
    /// Camera teleport heuristic for ``RendererAntiAliasingMode/temporal``: a camera position jump
    /// larger than this many world units in one frame invalidates the temporal history instead of
    /// reprojecting across the cut. Clamped to be positive. Default `10`; scale it with your scene
    /// (interior walkthroughs can lower it, space scales raise it).
    public var temporalCameraTeleportDistance: Float

    /// Creates sanitized anti-aliasing settings.
    public init(
        mode: RendererAntiAliasingMode = .msaa(4),
        temporalFeedback: Float = 0.9,
        temporalCameraTeleportDistance: Float = 10
    ) {
        switch mode {
        case .msaa(let samples):
            self.mode = .msaa(max(1, min(4, samples)))
        case .temporal:
            self.mode = .temporal
        }
        self.temporalFeedback = max(0.5, min(0.98, temporalFeedback))
        self.temporalCameraTeleportDistance = max(0.001, temporalCameraTeleportDistance)
    }

    /// Whether the temporal technique is selected.
    public var isTemporal: Bool { mode == .temporal }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererAntiAliasingSettings {
        RendererAntiAliasingSettings(
            mode: mode,
            temporalFeedback: temporalFeedback,
            temporalCameraTeleportDistance: temporalCameraTeleportDistance
        )
    }
}

/// Quality tier for ``RendererScreenSpaceGISettings`` (ray/step budget per half-resolution pixel).
public enum RendererScreenSpaceGIQuality: Int, CaseIterable, Sendable, Equatable, RenderSettingChoice {
    /// 4 hemisphere rays × 12 march steps — the realtime default.
    case balanced = 0
    /// 8 hemisphere rays × 16 march steps — for slower cameras or higher-end devices.
    case high = 1

    /// Hemisphere rays per pixel for this tier.
    var rayCount: Int { self == .high ? 8 : 4 }
    /// Screen-space march steps per ray for this tier.
    var stepCount: Int { self == .high ? 16 : 12 }
}

/// Screen-space diffuse global illumination for the realtime raster viewport.
///
/// A half-resolution pass gathers one-bounce diffuse irradiance by marching hemisphere rays through
/// the opaque depth buffer and sampling the **previous frame's TAA-resolved, scene-referred HDR
/// scene color** where they hit; the result is temporally accumulated and clamped (its own history,
/// invalidated with the TAA history), upsampled depth-aware to full resolution, and injected into
/// the forward shader's indirect-diffuse term — where it has data (ray hits) it *replaces* the
/// constant ambient / IBL irradiance for the occluded part of the hemisphere; on a miss or offscreen
/// it falls back to ambient/IBL, so a scene with no nearby geometry is unchanged.
///
/// - Important: Requires ``RendererAntiAliasingMode/temporal`` — SSGI reads the TAA history and
///   velocity target and is a no-op under MSAA. It is a **realtime approximation**: offscreen
///   occluders and hidden emitters contribute nothing, and the injected bounce lags one frame
///   (standard for forward SSGI; the temporal accumulation absorbs it). The offscreen still path
///   (`renderImage`) ignores it. Default **off** — output is byte-identical until enabled.
public struct RendererScreenSpaceGISettings: Equatable, Sendable {
    /// Whether screen-space diffuse GI is gathered and injected. Default `false`.
    public var isEnabled: Bool
    /// Multiplier on the injected bounce irradiance. Clamped to `0...8`. Default `1` (energy from
    /// the lit scene color, unscaled).
    public var intensity: Float
    /// Gather radius in world metres — how far a bounce ray may travel. Clamped to `0.1...100`.
    /// Default `3` (room-scale bounce).
    public var radius: Float
    /// Ray/step budget per half-resolution pixel. Default ``RendererScreenSpaceGIQuality/balanced``.
    public var quality: RendererScreenSpaceGIQuality

    /// Creates sanitized screen-space GI settings.
    public init(
        isEnabled: Bool = false,
        intensity: Float = 1,
        radius: Float = 3,
        quality: RendererScreenSpaceGIQuality = .balanced
    ) {
        self.isEnabled = isEnabled
        self.intensity = max(0, min(8, intensity))
        self.radius = max(0.1, min(100, radius))
        self.quality = quality
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererScreenSpaceGISettings {
        RendererScreenSpaceGISettings(isEnabled: isEnabled, intensity: intensity, radius: radius, quality: quality)
    }
}

extension RendererScreenSpaceGISettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Screen-Space GI",
        namespace: "screenSpaceGI",
        nodes: [
            .infer(
                "isEnabled", \.isEnabled,
                title: "SSGI", help: "Requires Temporal AA in the viewport."
            ),
            .infer(
                "intensity", \.intensity,
                title: "SSGI Intensity", min: 0, max: 8, step: 0.05, visibleWhen: \.isEnabled
            ),
            .infer(
                "radius", \.radius,
                title: "SSGI Radius", min: 0.1, max: 100, step: 0.1, visibleWhen: \.isEnabled
            ),
            .infer("quality", \.quality, title: "SSGI Quality", visibleWhen: \.isEnabled)
        ]
    )
}

/// Global-illumination techniques for the realtime raster viewport.
/// Groups the GI approximations that sit on the temporal
/// foundation (TAA/velocity/HDR ordering); today that is screen-space diffuse GI.
public struct RendererGlobalIlluminationSettings: Equatable, Sendable {
    /// Screen-space diffuse GI. Default off.
    public var screenSpaceGI: RendererScreenSpaceGISettings

    /// Creates sanitized global-illumination settings.
    public init(screenSpaceGI: RendererScreenSpaceGISettings = RendererScreenSpaceGISettings()) {
        self.screenSpaceGI = screenSpaceGI.sanitized()
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererGlobalIlluminationSettings {
        RendererGlobalIlluminationSettings(screenSpaceGI: screenSpaceGI)
    }
}

extension RendererGlobalIlluminationSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Global Illumination",
        namespace: "globalIllumination",
        nodes: [
            .infer("screenSpaceGI", \.screenSpaceGI)
        ]
    )
}

/// Specular anti-aliasing for the realtime raster path.
///
/// High-frequency normal maps can make GGX and clearcoat highlights sparkle under minification
/// because mipmapped normals average direction, not the specular lobe. Raster specular AA estimates
/// screen-space normal variance in the forward shader and widens the effective roughness for the
/// base specular and clearcoat lobes. The path tracer is unaffected because it already supersamples.
/// Independent of ``RendererAntiAliasingSettings`` — it composes with both MSAA and TAA.
public struct RendererSpecularAntialiasingSettings: Equatable, Sendable {
    /// Whether realtime raster specular lobes are widened from screen-space normal variance.
    public var isEnabled: Bool
    /// Multiplier applied to normal variance before widening roughness. Clamped to `0...4`.
    public var strength: Float
    /// Maximum per-pixel roughness increase. Clamped to `0...1` to preserve close-up normal detail.
    public var maxRoughnessIncrease: Float

    /// Creates sanitized specular anti-aliasing settings.
    public init(
        isEnabled: Bool = true,
        strength: Float = 0.5,
        maxRoughnessIncrease: Float = 0.25
    ) {
        self.isEnabled = isEnabled
        self.strength = max(0, min(4, strength))
        self.maxRoughnessIncrease = max(0, min(1, maxRoughnessIncrease))
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererSpecularAntialiasingSettings {
        RendererSpecularAntialiasingSettings(
            isEnabled: isEnabled,
            strength: strength,
            maxRoughnessIncrease: maxRoughnessIncrease
        )
    }
}

extension RendererBloomSettings {
    /// `GPURasterPostUniforms.bloomParams`: x = enabled flag, y = threshold, z = intensity,
    /// w = radius multiplier.
    var gpuParams: SIMD4<Float> {
        SIMD4<Float>(
            isEnabled ? 1 : 0,
            max(0, min(16, threshold)),
            max(0, min(8, intensity)),
            max(0.25, min(8, radius))
        )
    }

    /// `GPURasterPostUniforms.bloomOptions`: x = soft knee, y = mip-chain mode (0/1; the composite then
    /// samples the precomputed bloom texture instead of the inline kernel), zw = reserved.
    var gpuOptions: SIMD4<Float> {
        SIMD4<Float>(max(0.001, min(8, softKnee)), usesMipChain ? 1 : 0, 0, 0)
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

    /// `GPURasterPostUniforms.vignette`: x = intensity, y = radius, z = softness, w = reserved.
    /// A `0` intensity is the neutral default — the post shader treats it as a hard
    /// no-op, so the raster path is byte-identical when vignette is unused. Independent of ``isEnabled``
    /// (grading): the vignette applies whenever its intensity is positive.
    var gpuVignette: SIMD4<Float> {
        SIMD4<Float>(
            max(0, min(1, vignetteIntensity)),
            max(0.1, min(1.5, vignetteRadius)),
            max(0.01, min(1.5, vignetteSoftness)),
            0
        )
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

    /// `GPURasterPostUniforms.aoWorldParams`: x = radius-mode flag (0 = pixels, 1 = world),
    /// y = world radius in metres, z = projection vertical scale (`P[1][1]`; pixels per metre at
    /// 1 m view distance is `0.5 * P11 * outputHeight`), w = reserved.
    func gpuWorldParams(projectionMatrix: Matrix4x4) -> SIMD4<Float> {
        SIMD4<Float>(
            radiusMode == .world ? 1 : 0,
            max(0.01, min(10, worldRadius)),
            projectionMatrix[1, 1],
            0
        )
    }

    /// `GPURasterPostUniforms.aoDepthParams`: x/y = the perspective projection's depth terms
    /// `A = P[2][2]` and `B = P[2][3]`, which reconstruct positive view distance from sampled
    /// device depth as `viewDistance = B / (depth + A)` (right-handed projection, NDC depth
    /// 0 = near … 1 = far). z = the scene colour's alpha encodes each RGB channel’s share of indirect
    /// light, the only part AO darkens (the forward pass writes it whenever AO is on, see
    /// ``gpuWritesIndirectShare``). The frame graph sets w when OIT already contributed to HDR colour.
    func gpuDepthParams(projectionMatrix: Matrix4x4) -> SIMD4<Float> {
        SIMD4<Float>(projectionMatrix[2, 2], projectionMatrix[2, 3], gpuWritesIndirectShare, 0)
    }

    /// `FrameUniforms.viewTransformOptions.w` and `aoDepthParams.z`: whether opaque forward draws store
    /// their indirect share in the scene colour's alpha for the post composite's AO. On exactly when AO
    /// is, so the composite reads that alpha only on frames that wrote it.
    var gpuWritesIndirectShare: Float {
        isEnabled ? 1 : 0
    }

    /// `GPURasterPostUniforms.aoUpsampleParams`: x = post-composite AO source mode
    /// (`0` inline full-resolution estimate, `1` reduced-resolution bilinear upsample,
    /// `2` reduced-resolution depth-aware bilateral upsample), y = bilateral depth sigma in view
    /// metres, zw = reserved.
    ///
    /// - Parameter reducedActive: Whether the renderer ran the reduced-resolution AO pass this
    ///   frame. When `false`, mode is `0` and the composite estimates AO inline (historical path).
    func gpuUpsampleParams(reducedActive: Bool) -> SIMD4<Float> {
        let mode: Float
        if reducedActive {
            mode = upsampleFilter == .depthAware ? 2 : 1
        } else {
            mode = 0
        }
        return SIMD4<Float>(mode, 0.1, 0, 0)
    }

    /// `GPURasterPostUniforms.aoUpsampleParams` packing for the AO **denoise** pass (the pass has
    /// its own uniforms instance; the composite never sees these): y = bilateral depth sigma in
    /// view metres (same metric as the upsample), z = kernel radius in AO-target texels —
    /// `denoiseStrength` widens it from 1 (tight 3×3) to 3 (7×7). The frame graph adds the resolution shares, x and w.
    var gpuDenoiseParams: SIMD4<Float> {
        SIMD4<Float>(0, 0.1, (1 + 2 * denoiseStrength).rounded(), 0)
    }

    /// `GPURasterPostUniforms.aoTechniqueParams`: x = technique (0 SSAO / 1 GTAO), y = GTAO slice
    /// count, z = GTAO steps per horizon side, w = GTAO temporal dither frame. `.zero` (the
    /// appended-slot default) selects SSAO, keeping every pre-item-25 caller byte-identical. This
    /// form packs `w = 0` — the deterministic dither pattern for stills and TAA-off frames.
    var gpuTechniqueParams: SIMD4<Float> {
        gpuTechniqueParams(temporalFrame: 0)
    }

    /// Same packing with the GTAO temporal dither frame in `w`: live TAA frames pass the frame
    /// index (wrapped by the caller) so the shader advances its slice-rotation/step noise along an
    /// R2 sequence per frame instead of gluing one dither realization to the screen — the
    /// grazing-angle banding fix. SSAO ignores `w`.
    func gpuTechniqueParams(temporalFrame: Float) -> SIMD4<Float> {
        SIMD4<Float>(
            Float(technique.rawValue),
            Float(quality.sliceCount),
            Float(quality.stepsPerSide),
            temporalFrame
        )
    }
}

extension RendererSpecularAntialiasingSettings {
    /// `FrameUniforms.specularAAOptions`: x=enabled, y=strength, z=max roughness increase, w=reserved.
    var gpuOptions: SIMD4<Float> {
        SIMD4<Float>(
            isEnabled ? 1 : 0,
            max(0, min(4, strength)),
            max(0, min(1, maxRoughnessIncrease)),
            0
        )
    }
}

/// What one live `render(scene:cameraOverride:completion:)` call actually did.
public enum RenderFrameOutcome: Sendable, Equatable {
    /// Presentation was queued and all GPU commands for the frame completed successfully.
    /// This is not a physical-display scanout acknowledgment.
    case presented
    /// Required encoding or GPU execution failed; the cause identifies the failed operation.
    case failed(RenderFailure)
    /// The tick was absorbed without producing a frame: the worker was still encoding the previous
    /// frame (or the pacer coalesced the request). Nothing new reaches the display for this call.
    case coalesced
    /// Rendering was skipped entirely (no active camera, renderer not ready, allocation failure).
    case skipped
}

/// High-level rendering path requested by a host; unsupported paths use the backend's documented fallback.
public enum RendererMode: String, Codable, CaseIterable, Sendable, Equatable {
    case realtime
    case pathTracer
}

/// Implementation preference for `RendererMode.pathTracer`. This is intentionally
/// separate from the public render mode so experimental backends can be added/removed without
/// changing the product-level mode contract.
public enum RayTracingBackend: String, Codable, CaseIterable, Sendable, Equatable {
    /// Prefer Metal RT on ray-tracing-capable devices and fall back to the portable compute path otherwise.
    case automatic = "auto"
    /// Portable Metal compute path backed by renderer-owned GPU buffers.
    case compute
    /// Experimental backend built on Metal acceleration structures; falls back to compute when unavailable.
    case hardware
}

/// How the live raster view fills its window, at full resolution or from fewer pixels
/// (``MetalRenderer/rasterResolutionScale``).
public enum RendererRasterUpscaling: String, Codable, CaseIterable, Sendable, Equatable {
    /// Each frame is magnified as it is.
    case bilinear
    /// MetalFX rebuilds the full picture from the last frames, whose projections are each moved by a part of a pixel.
    /// Needs temporal anti-aliasing and a GPU that MetalFX supports; other frames are magnified.
    case temporal
}

/// Presentation scaler requested for path-tracer output.
///
/// `.native` keeps the current fullscreen presentation path. The remaining modes ask the Metal
/// backend to reconstruct a low-resolution progressive/RT texture when the current runtime supports
/// Atomic's preview inputs, falling back without changing scene semantics.
public enum RendererUpscalerMode: String, Codable, CaseIterable, Sendable, Equatable {
    case native
    case spatial
    /// Stable MetalFX temporal upscaler using color, depth, and motion inputs. It reprojects history
    /// and upscales, but does not use the path tracer's material AOVs for neural denoising.
    case temporal
    /// Experimental MetalFX neural-denoised temporal upscaler. It reprojects history and denoises the
    /// noisy path-traced color with normal, diffuse/specular-albedo, and roughness AOVs before upscaling.
    /// Unsupported devices or unavailable inputs fall back to the plain ``temporal`` mode. A GPU fault
    /// inside MetalFX after encoding cannot be recovered, so hosts should keep this opt-in until the
    /// platform implementation is proven stable on their deployment OS and hardware.
    /// Live temporal reconstruction consumes scene-linear HDR before bloom, exposure and tone mapping.
    case temporalDenoised
}

extension RendererUpscalerMode {
    /// Whether this mode requires free-running temporal jitter, per-frame samples, and history semantics.
    var usesTemporalReconstruction: Bool {
        switch self {
        case .temporal, .temporalDenoised:
            return true
        case .native, .spatial:
            return false
        }
    }
}

/// Progressive-sampling budget for the path-tracer preview — the "real-time vs production"
/// switch. The live preview accumulates one sample per frame; this mode decides how many samples it
/// gathers before it stops driving frames and lets the GPU idle on the converged image.
public enum RendererSamplingBudget: Equatable, Sendable {
    /// Accumulate exactly `samples` per converged image, then idle. Deterministic; at `samples == 1`
    /// this is the real-time floor (~1 spp every frame, with denoise/upscale carrying quality).
    /// Clamped to `samples >= 1`.
    case fixedSamples(Int)
    /// Refine for up to `milliseconds` of wall-clock after each change, then idle on what converged —
    /// the time-bounded analog of `.convergeTo` (stop by elapsed time instead of a sample count). Use it
    /// for "spend at most N ms cleaning up the image, then stop." (Packing several samples into each
    /// presented frame to hold a target frame time is a later real-time refinement; today the live
    /// preview accumulates one sample per frame and simply stops once the budget elapses.)
    /// Clamped to `milliseconds > 0`.
    case timeBudget(milliseconds: Double)
    /// Keep accumulating until `samples` are gathered, then idle on the converged image — the
    /// production-still mode (higher `samples` = lower noise). Clamped to `samples >= 1`.
    case convergeTo(samples: Int)

    /// Sample target reported for `.timeBudget` to consumers that cannot pace by wall-clock (e.g. an
    /// offline still render). The live preview paces `.timeBudget` by elapsed time, not this count.
    public static let timeBudgetFallbackSamples = 256

    /// Number of accumulated samples after which a sample-paced consumer stops requesting new frames.
    /// `.fixedSamples` and `.convergeTo` use this directly (they diverge once temporal reuse lands);
    /// `.timeBudget` reports ``timeBudgetFallbackSamples`` here, but the live loop paces it by time via
    /// ``wantsMoreSamples(sampleCount:convergenceElapsedMilliseconds:)``.
    public var sampleTarget: Int {
        switch self {
        case let .fixedSamples(samples): return max(1, samples)
        case .timeBudget: return Self.timeBudgetFallbackSamples
        case let .convergeTo(samples): return max(1, samples)
        }
    }

    /// Whether the progressive preview should keep accumulating under this budget. Pure policy (no
    /// device/clock) so the live render loop and tests share one definition.
    /// - Parameters:
    ///   - sampleCount: samples accumulated into the current convergence (`0` = no preview produced yet).
    ///   - convergenceElapsedMilliseconds: wall-clock since this convergence's first sample, or `nil`
    ///     when no convergence is in flight yet (treated as "keep going"). Only consulted for
    ///     `.timeBudget`; the sample-count modes ignore it.
    public func wantsMoreSamples(sampleCount: Int, convergenceElapsedMilliseconds: Double?) -> Bool {
        guard sampleCount >= 1 else { return false }
        switch self {
        case let .timeBudget(milliseconds):
            guard let elapsed = convergenceElapsedMilliseconds else { return true }
            return elapsed < milliseconds
        case .fixedSamples, .convergeTo:
            return sampleCount < sampleTarget
        }
    }

    /// Returns a clamped copy (sample counts `>= 1`, time budget `> 0` falling back to 8 ms ≈ 120 fps).
    public func sanitized() -> RendererSamplingBudget {
        switch self {
        case let .fixedSamples(samples): return .fixedSamples(max(1, samples))
        case let .timeBudget(milliseconds): return .timeBudget(milliseconds: milliseconds > 0 ? milliseconds : 8)
        case let .convergeTo(samples): return .convergeTo(samples: max(1, samples))
        }
    }
}

/// How the path tracer lights a path vertex from the analytic (point, spot, directional, area) lights.
public enum RendererAnalyticLightSampling: String, Codable, CaseIterable, Sendable, Equatable {
    /// Every light, each with its own shadow ray. The historical behaviour: least noise per sample, and a
    /// sample costs one shadow ray per light at every vertex.
    case everyLight
    /// One light per vertex, picked in proportion to what it would add unshadowed, with one shadow ray.
    /// Unbiased; a sample is cheaper the more lights the scene has, and somewhat noisier.
    case oneLight
}

/// Direct-light sampling strategy for the path tracer.
public enum RendererLightSampling: String, Codable, CaseIterable, Sendable, Equatable {
    /// One importance-sampled light per shading vertex (next-event estimation). The default.
    case nee
    /// Resampled Importance Sampling (the core of ReSTIR DI): draw several light candidates per shading
    /// vertex and resample one proportional to its contribution, cutting direct-lighting variance with
    /// many or large emitters. Unbiased — only the noise changes. Temporal + spatial reservoir reuse build
    /// on this.
    case restir
    /// Diagnostic only: BSDF sampling with no next-event estimation (the path must randomly hit emitters).
    /// Very noisy, but an *independent* unbiased estimator — used in tests to validate the energy of the
    /// NEE / balance-MIS / RIS paths against a reference that shares none of their light-sampling code.
    case bsdfOnly
}

/// Multiple-importance-sampling weighting for the path tracer's single-sample next-event estimation and
/// its BSDF-sampling partner (a diffuse or base GGX continuation that hits an emitter). Applies only to
/// ``RendererLightSampling/nee``; ReSTIR keeps the binary lobe-split its reservoir derivation assumes.
public enum RendererMISMode: String, Codable, CaseIterable, Sendable, Equatable {
    /// Binary lobe-split: NEE takes the whole diffuse direct-emissive term and the BSDF-sampled emissive
    /// hit is fully suppressed. Provably unbiased, but higher variance on glossy/emissive interplay.
    case binaryLobeSplit
    /// Balance heuristic: NEE and the BSDF-sampled emissive hit are combined with weights
    /// `p_i / (p_nee + p_bsdf)` in the solid-angle measure. Balance each diffuse and base GGX lobe separately using its selection probability. The default.
    case balance
}

/// Denoiser applied to the path-tracer preview color before presentation (Axis B, B2). This is the
/// *fallback* selector for when MetalFX temporal reconstruction is off or unavailable. Under either
/// temporal upscaler mode MetalFX carries reconstruction and this stage is skipped regardless of the value.
public enum RendererPathTracerDenoiser: String, Codable, CaseIterable, Sendable, Equatable {
    /// The historical normal/depth-aware resolve filter only (a single-pass still-preview spatial blur,
    /// blended by ``RendererPathTracerSettings/denoiseStrength``). Default — stills converge and do not need
    /// spatiotemporal filtering, so the `pt_*` goldens stay byte-identical.
    case resolveFilter
    /// SVGF-class edge-aware spatiotemporal fallback: temporal accumulation with per-object-motion
    /// reprojection + history clamping (anti-ghosting), then variance-guided à-trous wavelet spatial passes
    /// guided by the albedo/normal/depth AOVs. For the real-time preview when MetalFX is unavailable; keeps
    /// a moving 1-spp image usable instead of resetting to visible noise. Not the full SVGF variance
    /// estimator.
    case svgfFallback
}

/// How the path tracer treats a material's weighted baked-lighting layers.
///
/// Baked lighting and traced lighting can double-count: a bake that already contains a bounce, re-lit by
/// a tracer that computes the same bounce, is wrong in a way that looks like an exposure bug. The host
/// states its intent rather than the renderer guessing.
public enum PathTracerBakedLightingMode: Int, Sendable, Equatable, CaseIterable {
    /// The tracer owns all lighting and the baked layers are not sampled. Correct when the bake is stale
    /// or was only ever a raster stand-in for what the tracer now computes properly.
    case ignored = 0
    /// `albedo × Σ (weight_i × layer_i.sample(uv1))` — the raster forward composition. Correct when the
    /// bake is being *reproduced*, e.g. checking a baked result against a traced reference, or presenting
    /// baked content in path-traced mode. The default.
    case albedoModulation = 1
    /// The bake is irradiance the tracer must not recompute: the surface *emits*
    /// `albedo × Σ (weight_i × layer_i.sample(uv1))` and still receives the tracer's own lighting on top.
    /// Correct when the baked layers represent light sources (glowing panels, sky contribution) rather
    /// than a full lighting solution.
    case emissive = 2
}

/// Quality knobs for the path-tracer preview path. Values are clamped on init.
/// Path-tracing transport, sampling and presentation controls. Transport/sampling policy changes
/// restart HDR accumulation and incompatible temporal histories. Display/filter changes preserve HDR
/// samples while resetting display history; budgets and sample scheduling preserve compatible samples.
public struct RendererPathTracerSettings: Equatable, Sendable {
    /// Maximum number of material texture bindings accepted by the preview atlas.
    public static let maximumMaterialTextureBindings = 4096
    /// Upper bound for the path tracer's per-path vertex/bounce count.
    public static let maximumBounces = 32
    /// Default ``materialTextureAtlasByteBudget``: 512 MiB, roughly 110 uncompressed 1K RGBA8 maps at
    /// full resolution once packing headroom is counted.
    public static let defaultMaterialTextureAtlasByteBudget = 512 * 1024 * 1024
    /// Lower bound for ``materialTextureAtlasByteBudget`` (1 MiB).
    public static let minimumMaterialTextureAtlasByteBudget = 1024 * 1024
    /// Upper bound for ``materialTextureAtlasByteBudget`` (4 GiB).
    public static let maximumMaterialTextureAtlasByteBudget = 4 * 1024 * 1024 * 1024

    /// Maximum number of path vertices traced per sample (primary hit plus bounces). Higher values
    /// capture more indirect light at higher cost. Clamped to `1...maximumBounces`.
    public var maxBounces: Int
    /// Blend amount for the denoise stage. `0` disables it, `1` keeps full filtering. For the historical
    /// `.resolveFilter` denoiser this blends the resolve spatial filter; for the `.svgfFallback` denoiser it
    /// blends the SVGF-class temporal-accumulated + à-trous-filtered result over the raw color (so the same
    /// knob keeps meaning "how much denoising"). See ``denoiser``.
    public var denoiseStrength: Float
    /// Denoiser applied to the preview color when the MetalFX temporal upscaler is off/unavailable (see
    /// ``RendererPathTracerDenoiser``). Default `.resolveFilter` (unchanged behavior; stills stay
    /// byte-identical). Set `.svgfFallback` for the spatiotemporal fallback on the moving real-time preview.
    public var denoiser: RendererPathTracerDenoiser
    /// Upper bound for material textures packed into the path-tracer atlas; the textures past it draw
    /// their material's flat colour. Every tier keeps the maximum: the atlas's byte budget is what bounds
    /// its memory, by halving tiles, and a lower count dropped whole materials. A furnished flat's ~30
    /// bakes, 3–5 maps each, passed Balanced's old 64 and its floors stayed flat for good.
    public var materialTextureBindingLimit: Int
    /// Upper bound, in bytes, for the path-tracer material texture atlas's resident page textures
    /// combined. 8-bit sources cost 4 bytes per texel (sRGB colour is decoded by the sampler, not
    /// pre-expanded to half), 16-bit float sources 8. When the referenced textures do not fit, the atlas
    /// halves the largest tiles (box-filtered) until they do and reports how many in
    /// ``RendererStats/pathTracerTextureAtlasDownscaledTextureCount``; no texture is dropped.
    /// Clamped to `minimumMaterialTextureAtlasByteBudget...maximumMaterialTextureAtlasByteBudget`.
    ///
    /// - Important: changing the budget repacks every resident texture and restarts progressive
    ///   accumulation, like ``materialTextureBindingLimit``.
    public var materialTextureAtlasByteBudget: Int
    /// Presentation upscaler for the path-tracer result.
    public var upscalerMode: RendererUpscalerMode
    /// Progressive-sampling budget — the real-time vs production switch (see ``RendererSamplingBudget``).
    /// Default `.convergeTo(samples: 256)` matches the renderer's historical fixed convergence target,
    /// so the default behaves exactly as before.
    public var samplingBudget: RendererSamplingBudget
    /// Path-vertex index at which unbiased Russian-roulette path termination begins. Lower values kill
    /// low-throughput paths sooner (faster, noisier); higher values keep longer paths (slower, cleaner).
    /// Clamped to `1...maxBounces`. Default `2` — the renderer's historical fixed start.
    public var russianRouletteStartBounce: Int
    /// Path-traced samples accumulated per *displayed* frame in either temporal upscaler mode (other modes
    /// ignore it and render one progressive sample per frame). Higher values feed MetalFX a much less
    /// noisy frame — the biggest real-time quality lever, since a denoiser is only as good as its input.
    ///
    /// - Performance: cost is **GPU trace work, linear in N** — all inner samples share one compute
    ///   encoder, so CPU encode stays flat (measured: ~0.2 ms encode at N=1…8 while the GPU span scales
    ///   2.3 → 15.6 ms on an M4 Pro at 640×305). When the GPU frame outruns the
    ///   display interval the frames-in-flight pacer throttles, and that wait is reported in
    ///   ``RendererStats/cpuFrameTimeSeconds`` — read ``RendererStats/gpuFrameTimeSeconds`` (which
    ///   includes the trace buffer) to see where the time actually goes. Clamped to `1...16`.
    ///   Default `1` (one progressive sample; the temporal image only settles under a static camera).
    ///   `2`–`4` is the intended real-time operating point on Apple-silicon-class GPUs: enough input for
    ///   MetalFX to stabilize a moving image, with the frame budget still display-bound at typical
    ///   internal resolutions. `8`+ is a quality mode for captures where the frame rate is allowed to be
    ///   GPU-bound.
    public var temporalSamplesPerFrame: Int
    /// Direct-light sampling strategy (see ``RendererLightSampling``). Default `.nee` (unchanged behavior).
    public var lightSampling: RendererLightSampling
    /// Light candidates resampled per shading vertex when `lightSampling == .restir` (ignored for `.nee`).
    /// More candidates = lower direct-lighting variance at higher cost. Clamped to `1...32`. Default `8`.
    public var restirCandidateCount: Int
    /// When `lightSampling == .restir`, reuse the previous frame's reservoir (reprojected via the camera) —
    /// ReSTIR's temporal reuse, the big variance win that keeps a moving camera clean. Default `true`;
    /// unbiased (validated NEE ≡ RIS ≡ RIS+temporal on the energy guard). Ignored for `.nee`. Turn off to
    /// isolate the per-frame RIS.
    public var restirTemporalReuse: Bool
    /// When `lightSampling == .restir`, merge a small deterministic set of neighbouring pixels' reservoirs
    /// into this pixel's — ReSTIR's *spatial* reuse (Increment 3). Neighbours are taken from the previous
    /// frame's reservoir buffer (fully written, no in-kernel race) at deterministic per-seed offsets within
    /// a small radius, gated by a depth/normal validity check so samples are not combined across geometry
    /// edges. Uses the biased-but-clamped combination (M-normalised, no per-sample MIS `Z`) — see the GI
    /// design doc's Increment-3 note for the variant choice and its residual-bias tradeoff. Default `true`
    /// (the numbers justify it — it lowers many-emitter direct-lighting MSE materially at a small cost).
    /// Ignored for `.nee`; deterministic under a fixed seed. Turn off to isolate temporal-only reuse.
    public var restirSpatialReuse: Bool
    /// MIS weighting for the single-sample NEE / BSDF-hit emitter pair (see ``RendererMISMode``). Default
    /// `.balance` — lower glossy-emissive variance. Only affects `lightSampling == .nee`.
    public var misMode: RendererMISMode
    /// Explicitly next-event-sample the environment (background) for diffuse surfaces, MIS-combined with the
    /// background-miss BSDF partner — converges diffuse-under-sky lighting faster than relying on
    /// continuation rays to randomly hit the background. The environment is the analytic zenith/horizon/
    /// ground gradient (the PT has no HDR environment texture bound), which cosine sampling importance-
    /// samples well; a luminance alias table over an HDR environment map is a follow-up once such a map is
    /// bound to the path tracer. Default `true`. Unbiased; deterministic under a fixed seed.
    public var environmentImportanceSampling: Bool
    /// Display transform applied when resolving the accumulated HDR path-tracer radiance to the display
    /// target (both `renderImage` stills and the live preview). This is the *path-tracer* display curve;
    /// it is independent of the renderer-wide ``Renderer/toneMappingMode``, which continues to drive the
    /// raster path unchanged.
    ///
    /// - `nil` (default): the engine picks a sensible filmic default (``RendererToneMappingMode/acesApproximation``)
    ///   so an untuned host does not get HDR clipped straight to white. The physically-based integrator
    ///   produces radiance well past `1.0` in normally-lit interiors, and without a curve those highlights
    ///   clamp to `(255,255,255)` and bright surfaces vanish into a bright background.
    /// - Non-`nil`: the host has explicitly chosen the path-tracer display transform. Set
    ///   ``RendererToneMappingMode/none`` to write raw clamped HDR (the pre-0.7 default), or any other
    ///   operator to override the engine default.
    ///
    /// A per-still ``RenderImageOptions/toneMappingMode`` override still takes precedence for that one
    /// render. Exposure is taken from ``Renderer/exposure`` (default `0` EV) as before.
    ///
    /// - Important: This changes the *default* path-tracer look versus pre-0.7 Atomic (which resolved with
    ///   no tone mapping). Hosts that relied on raw HDR output must set this to
    ///   ``RendererToneMappingMode/none`` explicitly. The raster path is unaffected.
    public var pathTracerDisplayTransform: RendererToneMappingMode?
    /// How the path tracer treats a material's weighted baked-lighting layers
    /// (``TextureMaterial/lightmapTexture`` + ``TextureMaterial/lightmapLayerTextures``, sampled by the
    /// secondary UV set). Default ``PathTracerBakedLightingMode/albedoModulation`` — the raster
    /// composition — so a scene whose lighting is a bake renders recognisably in both modes instead of
    /// going black in one of them. See ``PathTracerBakedLightingMode`` for when each treatment is correct.
    public var bakedLightingMode: PathTracerBakedLightingMode
    /// Diagnostic (not public API surface — no init parameter): force uniform emitter selection instead of
    /// the power-weighted alias table. Used only by the convergence probe to A/B the importance-sampling
    /// win against a uniform baseline; leave `false` in production.
    var debugUniformEmitterSelection: Bool = false
    /// What the scene's ambient light means to the path tracer (``RendererPathTracerAmbientLighting``).
    /// Default ``RendererPathTracerAmbientLighting/fill``, the historical behaviour; hosts that use the
    /// path tracer as a lighting reference set ``RendererPathTracerAmbientLighting/sky``. Changing it
    /// restarts accumulation.
    public var ambientLighting: RendererPathTracerAmbientLighting = .fill
    /// How each path vertex samples the analytic lights (``RendererAnalyticLightSampling``). Default
    /// ``RendererAnalyticLightSampling/everyLight``, the historical behaviour. Changing it restarts accumulation.
    public var analyticLightSampling: RendererAnalyticLightSampling = .everyLight
    /// GPU time, milliseconds, the live preview's tracing may take in one frame: the trace dispatch alone,
    /// timed by its encoder's timestamps, so leave the rest of the frame (resolve, composite, the host's own
    /// passes) room beside it. With a budget, a still view
    /// traces its sample in slices of the image over several frames, so each frame stays within it and the
    /// viewport keeps the display's rate; the image refines by tiles. `nil` (the default) traces the whole
    /// image every frame, however long that takes. Stills and stats-free offscreen renders ignore it.
    /// Changing it keeps the samples gathered.
    public var frameBudgetMilliseconds: Double?
    /// Whether a moving camera's frames are traced at a lower resolution, chosen so a whole frame fits
    /// ``frameBudgetMilliseconds`` (no effect without a budget). Once the camera rests the image returns to
    /// full resolution and refines from the moving frame's picture. Default `false`. Changing it keeps the
    /// samples gathered.
    public var reducesResolutionWhileMoving = false
    /// Openings the sky shines through (``RendererSkyPortal``): half of the environment samples aim
    /// at them, which takes most of the noise out of rooms lit through their windows. Empty by
    /// default. They share the analytic-light budget (`MetalRenderer.maxPathTracerAnalyticLights`); the
    /// ones past it are left out. Changing them restarts accumulation.
    public var skyPortals: [RendererSkyPortal] = []
    /// How much brighter the daylight is drawn: the sky (the environment light, the background a ray
    /// that leaves meets, the sky portals) and the directional and ambient lights. Point, spot and area
    /// lights and emissive surfaces keep their own brightness. A host that exposes a room up for the
    /// daylight through its windows sets this instead of ``Renderer/exposure``, so its lamps stay as
    /// bright as in the realtime renderer. Default `1`; clamped to `0…maximumDaylightScale`. Changing it
    /// restarts accumulation.
    public var daylightScale: Float = 1

    /// Bounds for ``frameBudgetMilliseconds``: below a millisecond a slice is mostly overhead; past 100 ms the
    /// budget no longer keeps anything interactive.
    public static let minimumFrameBudgetMilliseconds = 1.0
    public static let maximumFrameBudgetMilliseconds = 100.0
    /// Upper bound for `temporalSamplesPerFrame`.
    public static let maximumTemporalSamplesPerFrame = 16
    /// Upper bound for `restirCandidateCount`.
    public static let maximumRestirCandidateCount = 32
    /// Upper bound for `daylightScale`: 6 EV.
    public static let maximumDaylightScale: Float = 64

    /// Creates sanitized path-tracer quality settings.
    public init(
        maxBounces: Int = 4,
        denoiseStrength: Float = 1,
        denoiser: RendererPathTracerDenoiser = .resolveFilter,
        materialTextureBindingLimit: Int = RendererPathTracerSettings.maximumMaterialTextureBindings,
        materialTextureAtlasByteBudget: Int = RendererPathTracerSettings.defaultMaterialTextureAtlasByteBudget,
        upscalerMode: RendererUpscalerMode = .native,
        samplingBudget: RendererSamplingBudget = .convergeTo(samples: 256),
        russianRouletteStartBounce: Int = 2,
        temporalSamplesPerFrame: Int = 1,
        lightSampling: RendererLightSampling = .nee,
        restirCandidateCount: Int = 8,
        restirTemporalReuse: Bool = true,
        restirSpatialReuse: Bool = true,
        misMode: RendererMISMode = .balance,
        environmentImportanceSampling: Bool = true,
        pathTracerDisplayTransform: RendererToneMappingMode? = nil,
        bakedLightingMode: PathTracerBakedLightingMode = .albedoModulation
    ) {
        self.bakedLightingMode = bakedLightingMode
        self.maxBounces = min(max(maxBounces, 1), RendererPathTracerSettings.maximumBounces)
        self.denoiseStrength = min(max(denoiseStrength, 0), 1)
        self.denoiser = denoiser
        self.materialTextureBindingLimit = min(
            max(materialTextureBindingLimit, 1),
            RendererPathTracerSettings.maximumMaterialTextureBindings
        )
        self.materialTextureAtlasByteBudget = min(
            max(materialTextureAtlasByteBudget, RendererPathTracerSettings.minimumMaterialTextureAtlasByteBudget),
            RendererPathTracerSettings.maximumMaterialTextureAtlasByteBudget
        )
        self.upscalerMode = upscalerMode
        self.samplingBudget = samplingBudget.sanitized()
        self.russianRouletteStartBounce = min(max(russianRouletteStartBounce, 1), self.maxBounces)
        self.temporalSamplesPerFrame = min(
            max(temporalSamplesPerFrame, 1),
            RendererPathTracerSettings.maximumTemporalSamplesPerFrame
        )
        self.lightSampling = lightSampling
        self.restirCandidateCount = min(
            max(restirCandidateCount, 1),
            RendererPathTracerSettings.maximumRestirCandidateCount
        )
        self.restirTemporalReuse = restirTemporalReuse
        self.restirSpatialReuse = restirSpatialReuse
        self.misMode = misMode
        self.environmentImportanceSampling = environmentImportanceSampling
        self.pathTracerDisplayTransform = pathTracerDisplayTransform
    }

    /// The engine's default path-tracer display transform when the host has not set
    /// ``pathTracerDisplayTransform``. A filmic curve so untuned hosts get highlight roll-off instead of
    /// hard clipping to white.
    public static let defaultDisplayTransform: RendererToneMappingMode = .acesApproximation

    /// The path-tracer display transform to actually apply: the host's explicit
    /// ``pathTracerDisplayTransform`` when set, otherwise ``defaultDisplayTransform``.
    public var resolvedDisplayTransform: RendererToneMappingMode {
        pathTracerDisplayTransform ?? RendererPathTracerSettings.defaultDisplayTransform
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererPathTracerSettings {
        var sanitizedCopy = RendererPathTracerSettings(
            maxBounces: maxBounces,
            denoiseStrength: denoiseStrength,
            denoiser: denoiser,
            materialTextureBindingLimit: materialTextureBindingLimit,
            materialTextureAtlasByteBudget: materialTextureAtlasByteBudget,
            upscalerMode: upscalerMode,
            samplingBudget: samplingBudget,
            russianRouletteStartBounce: russianRouletteStartBounce,
            temporalSamplesPerFrame: temporalSamplesPerFrame,
            lightSampling: lightSampling,
            restirCandidateCount: restirCandidateCount,
            restirTemporalReuse: restirTemporalReuse,
            restirSpatialReuse: restirSpatialReuse,
            misMode: misMode,
            environmentImportanceSampling: environmentImportanceSampling,
            pathTracerDisplayTransform: pathTracerDisplayTransform,
            bakedLightingMode: bakedLightingMode
        )
        sanitizedCopy.debugUniformEmitterSelection = debugUniformEmitterSelection
        sanitizedCopy.ambientLighting = ambientLighting
        sanitizedCopy.analyticLightSampling = analyticLightSampling
        sanitizedCopy.frameBudgetMilliseconds = frameBudgetMilliseconds.flatMap {
            $0.isFinite && $0 > 0 ? min(max($0, RendererPathTracerSettings.minimumFrameBudgetMilliseconds),
                                        RendererPathTracerSettings.maximumFrameBudgetMilliseconds) : nil
        }
        sanitizedCopy.reducesResolutionWhileMoving = reducesResolutionWhileMoving
        sanitizedCopy.skyPortals = skyPortals.filter { $0.width > 0 && $0.height > 0 }
        sanitizedCopy.daylightScale = daylightScale.isFinite
            ? min(max(daylightScale, 0), RendererPathTracerSettings.maximumDaylightScale)
            : 1
        return sanitizedCopy
    }

    // MARK: - Presets
    //
    // Named starting points the plan calls for ("users start from a preset and override fields").
    // These are path-tracer-only config values; they are complementary to the editor-facing
    // ``RendererQualityPreset`` (performance/balanced/quality/upscaled), which bundles shadows + PT for
    // the whole viewport. Host apps (and the standalone game) can adopt these directly.

    /// Real-time: 1 spp per frame + MetalFX spatial upscale + full denoise, shallow paths. Lowest
    /// latency; leans on denoise/upscale (and, later, temporal) for quality.
    public static let realtime = RendererPathTracerSettings(
        maxBounces: 3,
        denoiseStrength: 1,
        upscalerMode: .spatial,
        samplingBudget: .fixedSamples(1),
        russianRouletteStartBounce: 2
    )

    /// Balanced: moderate convergence at native resolution — a middle ground for interactive editing.
    public static let balanced = RendererPathTracerSettings(
        maxBounces: 5,
        denoiseStrength: 0.85,
        upscalerMode: .native,
        samplingBudget: .convergeTo(samples: 64)
    )

    /// Production still: deep convergence, light denoise, native resolution — for final still output.
    public static let productionStill = RendererPathTracerSettings(
        maxBounces: 12,
        denoiseStrength: 0.4,
        upscalerMode: .native,
        samplingBudget: .convergeTo(samples: 1024)
    )
}

/// A bundle of the quality-related settings selected by a ``RendererQualityPreset``.
public struct RendererQualitySettings: Equatable, Sendable {
    /// Shadow settings supplied by the preset.
    public var shadowSettings: RendererShadowSettings
    /// Path-tracer settings supplied by the preset.
    public var pathTracerSettings: RendererPathTracerSettings

    /// Creates a sanitized quality settings bundle.
    public init(
        shadowSettings: RendererShadowSettings,
        pathTracerSettings: RendererPathTracerSettings = RendererPathTracerSettings()
    ) {
        self.shadowSettings = shadowSettings.sanitized()
        self.pathTracerSettings = pathTracerSettings.sanitized()
    }
}

/// Named quality tiers that map to concrete ``RendererQualitySettings`` (shadows + path tracer).
public enum RendererQualityPreset: String, CaseIterable, Sendable, Equatable {
    case performance
    case balanced
    case quality
    /// Performance-tier shadows/budget plus MetalFX spatial upscaling of the path-tracer preview
    /// (`upscalerMode = .spatial`): the path tracer renders below native and MetalFX upscales to the
    /// drawable. An orthogonal "render low, upscale" mode, not a higher quality tier.
    case upscaled

    /// The concrete settings for this preset.
    public var settings: RendererQualitySettings {
        switch self {
        case .performance:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 1024,
                    strength: 0.85,
                    softness: 1,
                    cascadeCount: 2,
                    spotShadowMapSize: 512
                ),
                pathTracerSettings: RendererPathTracerSettings(denoiseStrength: 1)
            )
        case .balanced:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(),
                pathTracerSettings: RendererPathTracerSettings(denoiseStrength: 0.85)
            )
        case .quality:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 4096,
                    strength: 0.85,
                    softness: 3,
                    spotShadowMapSize: 2048
                ),
                pathTracerSettings: RendererPathTracerSettings(denoiseStrength: 0.55)
            )
        case .upscaled:
            return RendererQualitySettings(
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 1024,
                    strength: 0.85,
                    softness: 1,
                    cascadeCount: 2,
                    spotShadowMapSize: 512
                ),
                pathTracerSettings: RendererPathTracerSettings(
                    denoiseStrength: 1,
                    upscalerMode: .spatial
                )
            )
        }
    }
}

/// Shadow-mapping configuration shared by the directional (cascaded), spot, and point shadow
/// passes. All values are clamped to safe ranges on init.
public struct RendererShadowSettings: Equatable, Sendable {
    /// Whether shadow mapping is enabled.
    public var isEnabled: Bool
    /// The scene-wide shadow technique — what every light with
    /// ``LightShadowTechnique/inherit`` renders with. ``LightShadowTechnique/shadowMap`` by default
    /// (today's picture for every existing scene); ``LightShadowTechnique/rayTraced`` asks for
    /// hardware ray-traced soft shadows and degrades to shadow maps where the device or
    /// ``allowsRayTracedShadows`` cannot honour it. Never ``LightShadowTechnique/inherit`` itself
    /// (sanitized to `.shadowMap`): this is the value being inherited.
    public var technique: LightShadowTechnique
    /// Directional cascade shadow-map resolution (per cascade slice). Quantized on init to one of
    /// ``supportedMapSizes``; an off-list value is not preserved.
    public var mapSize: Int
    /// Constant depth bias in shadow-map texels: the lookup moves this many texels' world size toward
    /// the light before the depth comparison. The texel is the directional cascade's, or for a spot
    /// or point light the map's texel at the fragment's distance, so the bias in metres follows the
    /// map's resolution and never the scene's caster extent or the light's range — the shadow stays
    /// attached to the base of a thin caster. Clamped to `0...8`.
    ///
    /// Replaces the earlier `bias`, a fraction of normalized depth that grew with each cascade's
    /// depth range and, for a spot, with the square of the distance (peter-panning).
    public var depthBias: Float
    /// Slope-scaled depth bias, in units of the soft-PCF kernel: the lookup also moves toward the light
    /// by `slopeDepthBias × tan(angle between normal and light) × kernel radius`, where the kernel radius
    /// is ``softness`` texels (at least one). At `1` that is exactly how far a flat receiver's own depth
    /// drifts across the kernel, which is what otherwise turns soft shadows into acne on surfaces at an
    /// angle to the light. Clamped to `0...4`; `tan` is capped at 4 for grazing surfaces.
    ///
    /// Replaces the earlier `slopeBias` (normalized-depth units, see ``depthBias``).
    public var slopeDepthBias: Float
    /// Shadow darkness multiplier in `0...1`.
    public var strength: Float
    /// PCF kernel radius in shadow-map texels — the softness of the penumbra. 0 is a hard
    /// edge; larger values spread the soft falloff. Sampled as a fixed-tap Poisson disk, so
    /// cost is constant regardless of radius. Directional cascades measure it in cascade-0 texels so
    /// the penumbra keeps its world width across cascades.
    ///
    /// The slope depth bias scales with this radius (see ``slopeDepthBias``), so a wider penumbra
    /// also lifts a thin caster's shadow further off its base. The default 2 keeps the edge close to
    /// a ray-traced hard sun's at the default map size; the old default 6 detached the shadow of a
    /// 10 cm wall by several centimetres.
    public var softness: Float
    /// Number of cascaded shadow maps for the directional light (1...`maxCascades`). More
    /// cascades pack texel density near the camera, keeping shadows crisp when zoomed in; each
    /// adds one depth-only pass and one slice of the shadow map array.
    public var cascadeCount: Int
    /// Offsets the shadow lookup along the surface normal by this many shadow-map texels (resolution-
    /// aware: scaled by each cascade's world texel size, a point light's cube texel at the fragment's
    /// distance, or a spot map's texel at its range) to remove acne. Kept modest: because the offset
    /// moves the sample sideways along the surface, too large a value leaks light at concave corners
    /// (the thin-wall-joint artifact), so it is tuned just high enough to clear acne.
    public var normalBias: Float
    /// Resolution of each shadow-casting spot light's perspective shadow map. Separate from the
    /// directional `mapSize` so a quality preset can budget local-light shadows independently.
    /// Quantized on init to one of ``supportedSpotShadowMapSizes``.
    public var spotShadowMapSize: Int
    /// Budget of simultaneous shadow-casting point lights; each granted caster owns one slice of
    /// the shared shadow cube array. Clamped to `1...16` on init.
    ///
    /// **Init-time:** the renderer allocates the cube array and slot-assignment state at this size
    /// when it is created (`RenderConfiguration.shadowSettings`); assigning `shadowSettings` on a
    /// live renderer keeps the budget it was created with (the setter normalizes this field back to
    /// the active value). Quality presets carry no budget opinion and never change it.
    ///
    /// When a scene submits more opted-in casters than the budget, slices go to the strongest
    /// candidates by camera-relative priority with sticky ownership and takeover hysteresis (see
    /// ``maxPointShadowLights-swift.type.property`` for the oversubscription rule);
    /// requested-vs-active counts are reported through ``ShadowDiagnostics``.
    ///
    /// - Important: GPU memory scales linearly with the budget and with the square of
    ///   ``pointShadowCubeSize``. One cube slice at the default 1024² face resolution is
    ///   6 × 1024² × 4 bytes ≈ 24 MB, so a budget of 16 reserves ≈ 384 MB once the first
    ///   shadow-casting point light appears (the array stays unallocated until then); at 512² a
    ///   slice is ≈ 6 MB.
    public var maxPointShadowLights: Int
    /// Face resolution of each shadow-casting point light's cube map. Quantized on init to one of
    /// ``supportedPointShadowCubeSizes``.
    ///
    /// **Init-time**, like ``maxPointShadowLights-swift.property``: the cube array is allocated at
    /// this size when the renderer is created, a live `shadowSettings` assignment keeps it, and
    /// quality presets never change it. A host with many soft-edged lamps trades resolution for
    /// slices here: twelve 512² cubes take less memory than four 1024² ones.
    public var pointShadowCubeSize: Int
    /// Budget of simultaneous shadow-casting spot lights (one perspective shadow map each).
    /// Clamped to `1...4` on init: the forward shader's `FrameUniforms.spotShadowViewProj[4]` —
    /// part of the public append-only surface-shader ABI — caps the spot budget at 4, so raising it
    /// is an ABI change, not a configuration change. Init-time and oversubscription semantics match
    /// ``maxPointShadowLights-swift.property``.
    public var maxSpotShadowLights: Int

    /// Renderer/device master enable for ray-traced shadows. When `true`
    /// and the device supports hardware ray tracing, a light opted into ``LightComponent/shadowTechnique``
    /// `.rayTraced` traces its shadow through the shared acceleration structure instead of a shadow map.
    /// When `false`, the device lacks ray tracing, or no `.rayTraced` light is present, every light falls
    /// back to its shadow map (silent, documented fallback) and no acceleration structure is built.
    /// Default `true`; the per-light flag is the actual switch, so this default changes no existing scene.
    public var allowsRayTracedShadows: Bool
    /// Occlusion rays traced per pixel per ray-traced light (`1...8`, default 2). Soft-shadow penumbra
    /// width comes from the light's angular radius / source radius; more samples reduce penumbra noise at
    /// linear cost. Denoised by ``rayTracedShadowDenoise`` when enabled.
    public var rayTracedShadowSamplesPerLight: Int
    /// Whether the ray-traced shadow mask is spatially denoised (a cheap edge-aware blur) before forward
    /// shading samples it. Default `true`. Temporal accumulation is the documented upgrade path once a
    /// history/TAA path exists; this slice is spatial-only.
    public var rayTracedShadowDenoise: Bool

    /// Cache RT visibility on lightmap UVs, independent of indirect lighting. Other receivers
    /// use regular shadow maps. Off by default. Camera motion alone does not retrace the atlas.
    public var cachesRayTracedShadowsOnSurfaces = false
    /// During a light-only drag keep geometry and indirect settings fixed. Reuse indirect light
    /// and defer tracing until the host clears this flag and requests a frame. Live raster only.
    public var isPreviewingLightChange = false
    /// Briefly blend complete surface visibility with regular maps on live blocker edits, and the rooms' light and
    /// sky before an edit with those after it (``interiorDaylight``).
    public var fadesSurfaceShadows = false
    /// The sky's shadow on the ambient and environment terms (``RendererSkyOcclusionSettings``). Off by
    /// default.
    public var skyOcclusion = RendererSkyOcclusionSettings()
    /// Daylight in closed rooms: the sky through openings on the surface atlas and the rooms' bounced light
    /// (``RendererInteriorDaylightSettings``). Off by default.
    public var interiorDaylight = RendererInteriorDaylightSettings()

    /// Hard cap on cascades — must match the array size in the shader's `FrameUniforms`.
    public static let maxCascades = 4

    /// Directional cascade shadow-map resolutions the renderer allocates, ascending.
    ///
    /// ``mapSize`` is not a continuous knob: init snaps any other value to the largest entry not
    /// greater than it. This list is therefore the whole editable domain — the Inspector schema
    /// offers exactly these values, so a host cannot set a resolution the next reconstruction of
    /// these settings (a `.ascene` round trip, `sanitized()`) would silently rewrite.
    public static let supportedMapSizes = [1024, 2048, 4096]

    /// Spot shadow-map resolutions, ascending. Same quantization and Inspector contract as
    /// ``supportedMapSizes``; kept a tier lower because every shadow-casting spot light owns one.
    public static let supportedSpotShadowMapSizes = [512, 1024, 2048]
    /// Face resolutions a point light's shadow cube can take.
    public static let supportedPointShadowCubeSizes = [256, 512, 1024, 2048]
    /// Default ``pointShadowCubeSize``.
    public static let defaultPointShadowCubeSize = 1024

    /// Maximum number of local (point/spot) lights that can own a ray-traced shadow-mask layer in a
    /// single frame. With the directional light this bounds the mask texture-array depth at
    /// `maxRayTracedShadowLights + 1`. Local RT lights beyond the budget fall back to their shadow map.
    /// The depth is a hard bound on the whole frame: layers are granted in submission order, so a
    /// second ray-traced directional light takes the place of the last local one and any light past
    /// the bound falls back to its shadow map too.
    ///
    /// - Note: There is no hard tier boundary inside this budget — cost scales with the work each
    ///   half of the pass actually does, so N lights cost about N times one light. The **trace** is
    ///   proportional to rays (`pixels x lights x rayTracedShadowSamplesPerLight`): measured on an
    ///   M4 Pro at 1600x1000, cost per ray is flat across 1, 2, and 4 lights. The **denoise** is
    ///   proportional to mask reads, not to rays: it shares one depth neighbourhood across every mask
    ///   layer, so adding a light adds 25 mask taps per pixel and no extra depth taps. Budget against
    ///   ``RendererStats/rayTracedShadowTraceMilliseconds`` and
    ///   ``RendererStats/rayTracedShadowDenoiseMilliseconds``, which time the two dispatches
    ///   separately; the frame graph's `rtShadows` bucket cannot attribute an async dispatch and will
    ///   mislead.
    public static let maxRayTracedShadowLights = 4

    /// Analytic (point/spot/directional/area) lights the **raster forward path** evaluates in a single
    /// frame.
    ///
    /// When a scene submits more, the renderer selects by camera-relative importance (directional first,
    /// then power over distance) and reports the surplus in ``RendererStats/droppedLightCount`` rather
    /// than dropping silently.
    ///
    /// - Important: this budget buys *submitted* lights, not per-fragment cost. Fragment cost is bounded by
    ///   the tile overlap count, up to 512; the full budget is reachable through the tiled forward path.
    ///   Three paths deliberately keep the historical 64: the untiled forward fallback, the volumetric
    ///   raymarch (which evaluates lights per step), and the path tracer. A scene between 64 and this
    ///   budget therefore looks different across those paths — the surplus is reported, never silent.
    ///   Raising them is measured work, not a constant bump.
    /// - Performance: A dense tile retains all overlapping submitted lights, so 512 coincident lights
    ///   cost more per fragment than 64. GPU tile buffers grow with submission count and reuse their
    ///   per-slot high-water storage. Refresh copied shader helper headers when adopting this behavior.
    ///
    /// - Important: Emissive *geometry* is not bounded by this budget. A scene lit by its own surfaces —
    ///   ceiling panels, signage, screens — feeds the path tracer's emissive triangle list and ReSTIR DI
    ///   sampler, which have no per-frame light cap; see ``RendererStats/pathTracerEmissiveTriangleCount``.
    ///   Authoring both an emissive surface *and* a coincident analytic light double-counts that energy.
    public static let maxAnalyticLights = 512

    /// Default budget of simultaneous shadow-casting point lights — the value the per-instance
    /// ``maxPointShadowLights-swift.property`` takes when not configured. Each granted caster owns
    /// one slice of the shared shadow cube array (allocated at the configured budget when the
    /// renderer is created).
    ///
    /// When a scene submits more opted-in casters than the budget, the renderer grants slices to
    /// the strongest candidates by camera-relative priority (`intensity · maxChannel · range² /
    /// distance²`, the same shape as forward light selection) and keeps the assignment sticky: a
    /// light that owns a slice keeps it while it stays submitted and shadow-casting, and a stronger
    /// candidate must exceed the weakest owner's priority by ~2× to take its slice. Oversubscription
    /// therefore degrades to a stable "most relevant casters shadow" instead of per-frame popping.
    /// Requested-vs-active caster counts are reported through ``ShadowDiagnostics``.
    public static let maxPointShadowLights = 4

    /// Default budget of simultaneous shadow-casting spot lights (one perspective shadow map each)
    /// — the value the per-instance ``maxSpotShadowLights-swift.property`` takes when not
    /// configured, and also its upper clamp (the shader ABI fixes 4 spot shadow matrices).
    /// Oversubscription behaves exactly like ``maxPointShadowLights-swift.type.property``.
    public static let maxSpotShadowLights = 4

    /// Creates sanitized shadow settings.
    public init(
        isEnabled: Bool = true,
        technique: LightShadowTechnique = .shadowMap,
        mapSize: Int = 2048,
        depthBias: Float = RendererShadowSettings.defaultDepthBias,
        slopeDepthBias: Float = RendererShadowSettings.defaultSlopeDepthBias,
        strength: Float = 0.85,
        softness: Float = 2,
        cascadeCount: Int = 3,
        normalBias: Float = 2.0,
        spotShadowMapSize: Int = 1024,
        maxPointShadowLights: Int = RendererShadowSettings.maxPointShadowLights,
        maxSpotShadowLights: Int = RendererShadowSettings.maxSpotShadowLights,
        pointShadowCubeSize: Int = RendererShadowSettings.defaultPointShadowCubeSize,
        allowsRayTracedShadows: Bool = true,
        rayTracedShadowSamplesPerLight: Int = 2,
        rayTracedShadowDenoise: Bool = true
    ) {
        self.isEnabled = isEnabled
        self.technique = technique == .inherit ? .shadowMap : technique
        self.mapSize = Self.clampedMapSize(mapSize)
        self.depthBias = max(0, min(8, depthBias))
        self.slopeDepthBias = max(0, min(4, slopeDepthBias))
        self.strength = max(0, min(1, strength))
        self.softness = max(0, min(16, softness))
        self.cascadeCount = max(1, min(Self.maxCascades, cascadeCount))
        self.normalBias = max(0, min(8, normalBias))
        self.spotShadowMapSize = Self.clampedSpotMapSize(spotShadowMapSize)
        self.maxPointShadowLights = max(1, min(16, maxPointShadowLights))
        self.maxSpotShadowLights = max(1, min(Self.maxSpotShadowLights, maxSpotShadowLights))
        self.pointShadowCubeSize = RenderSettingOptions.snapped(pointShadowCubeSize,
                                                                to: Self.supportedPointShadowCubeSizes)
        self.allowsRayTracedShadows = allowsRayTracedShadows
        self.rayTracedShadowSamplesPerLight = max(1, min(8, rayTracedShadowSamplesPerLight))
        self.rayTracedShadowDenoise = rayTracedShadowDenoise
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> RendererShadowSettings {
        var sanitized = RendererShadowSettings(
            isEnabled: isEnabled,
            technique: technique,
            mapSize: mapSize,
            depthBias: depthBias,
            slopeDepthBias: slopeDepthBias,
            strength: strength,
            softness: softness,
            cascadeCount: cascadeCount,
            normalBias: normalBias,
            spotShadowMapSize: spotShadowMapSize,
            maxPointShadowLights: maxPointShadowLights,
            maxSpotShadowLights: maxSpotShadowLights,
            pointShadowCubeSize: pointShadowCubeSize,
            allowsRayTracedShadows: allowsRayTracedShadows,
            rayTracedShadowSamplesPerLight: rayTracedShadowSamplesPerLight,
            rayTracedShadowDenoise: rayTracedShadowDenoise
        )
        sanitized.cachesRayTracedShadowsOnSurfaces = cachesRayTracedShadowsOnSurfaces
        sanitized.isPreviewingLightChange = isPreviewingLightChange
        sanitized.fadesSurfaceShadows = fadesSurfaceShadows
        sanitized.skyOcclusion = skyOcclusion.sanitized()
        sanitized.interiorDaylight = interiorDaylight
        return sanitized
    }

    /// Default ``depthBias``, in shadow-map texels.
    public static let defaultDepthBias: Float = 0.5
    /// Default ``slopeDepthBias``, in soft-PCF kernel radii.
    public static let defaultSlopeDepthBias: Float = 1

    /// Source compatibility for the normalized-depth `bias`/`slopeBias` initializer. Those values do
    /// not convert — their size in metres depended on each cascade's depth range — so they are
    /// ignored and ``depthBias``/``slopeDepthBias`` take their defaults.
    @available(*, deprecated, message: "bias/slopeBias were normalized-depth values and are ignored; use depthBias (texels) and slopeDepthBias (kernel radii)")
    public init(
        isEnabled: Bool = true,
        technique: LightShadowTechnique = .shadowMap,
        mapSize: Int = 2048,
        bias: Float,
        slopeBias: Float,
        strength: Float = 0.85,
        softness: Float = 2,
        cascadeCount: Int = 3,
        normalBias: Float = 2.0,
        spotShadowMapSize: Int = 1024,
        maxPointShadowLights: Int = RendererShadowSettings.maxPointShadowLights,
        maxSpotShadowLights: Int = RendererShadowSettings.maxSpotShadowLights,
        pointShadowCubeSize: Int = RendererShadowSettings.defaultPointShadowCubeSize,
        allowsRayTracedShadows: Bool = true,
        rayTracedShadowSamplesPerLight: Int = 2,
        rayTracedShadowDenoise: Bool = true
    ) {
        self.init(
            isEnabled: isEnabled,
            technique: technique,
            mapSize: mapSize,
            strength: strength,
            softness: softness,
            cascadeCount: cascadeCount,
            normalBias: normalBias,
            spotShadowMapSize: spotShadowMapSize,
            maxPointShadowLights: maxPointShadowLights,
            maxSpotShadowLights: maxSpotShadowLights,
            pointShadowCubeSize: pointShadowCubeSize,
            allowsRayTracedShadows: allowsRayTracedShadows,
            rayTracedShadowSamplesPerLight: rayTracedShadowSamplesPerLight,
            rayTracedShadowDenoise: rayTracedShadowDenoise
        )
    }

    private static func clampedMapSize(_ value: Int) -> Int {
        RenderSettingOptions.snapped(value, to: supportedMapSizes)
    }

    private static func clampedSpotMapSize(_ value: Int) -> Int {
        RenderSettingOptions.snapped(value, to: supportedSpotShadowMapSizes)
    }
}

extension RendererShadowSettings: RenderSettingsProviding {
    /// The techniques a scene can choose as its default — every `LightShadowTechnique` but `.inherit`.
    static let sceneWideTechniques: [LightShadowTechnique] = [.shadowMap, .rayTraced]

    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Shadows",
        namespace: "shadow",
        nodes: [
            .infer("isEnabled", \.isEnabled, title: "Shadows"),
            // Hand-built rather than inferred: the scene-wide picker must not offer `.inherit`, which
            // is the value being inherited (and is sanitized to shadow maps if it ever arrives).
            .setting(RenderSettingDescriptor(
                metadata: RenderSettingMetadata(
                    id: "technique",
                    title: "Technique",
                    help: "The technique every light set to Inherit renders with. Ray Traced needs hardware ray tracing and Allow RT Shadows; otherwise it degrades to shadow maps."
                ),
                isVisible: { $0.isEnabled },
                control: .choice(RenderSettingChoiceValue(
                    options: Self.sceneWideTechniques.enumerated().map {
                        RenderSettingChoiceOption(id: $0.offset, title: $0.element.renderSettingTitle)
                    },
                    selectedIndex: { root in Self.sceneWideTechniques.firstIndex(of: root.technique) ?? 0 },
                    setSelectedIndex: { root, index in
                        guard Self.sceneWideTechniques.indices.contains(index) else { return }
                        root.technique = Self.sceneWideTechniques[index]
                    }
                ))
            )),
            .choices(
                "mapSize", \.mapSize,
                values: RendererShadowSettings.supportedMapSizes,
                title: "Map Size", visibleWhen: \.isEnabled
            ),
            .infer("depthBias", \.depthBias, min: 0, max: 8, step: 0.01, visibleWhen: \.isEnabled),
            .infer(
                "slopeDepthBias", \.slopeDepthBias,
                min: 0, max: 4, step: 0.01, visibleWhen: \.isEnabled
            ),
            .infer("strength", \.strength, min: 0, max: 1, step: 0.01, visibleWhen: \.isEnabled),
            .infer("softness", \.softness, min: 0, max: 16, step: 0.1, visibleWhen: \.isEnabled),
            .infer(
                "cascadeCount", \.cascadeCount,
                min: 1, max: 4, step: 1, visibleWhen: \.isEnabled
            ),
            .infer("normalBias", \.normalBias, min: 0, max: 8, step: 0.01, visibleWhen: \.isEnabled),
            .choices(
                "spotShadowMapSize", \.spotShadowMapSize,
                values: RendererShadowSettings.supportedSpotShadowMapSizes,
                title: "Spot Map Size", visibleWhen: \.isEnabled
            ),
            .infer(
                "allowsRayTracedShadows", \.allowsRayTracedShadows,
                title: "Allow RT Shadows", visibleWhen: \.isEnabled
            ),
            .infer(
                "rayTracedShadowSamplesPerLight", \.rayTracedShadowSamplesPerLight,
                title: "RT Samples", min: 1, max: 8, step: 1, visibleWhen: \.isEnabled
            ),
            .infer(
                "rayTracedShadowDenoise", \.rayTracedShadowDenoise,
                title: "RT Denoise", visibleWhen: \.isEnabled
            )
        ]
    )
}

/// A read-only snapshot of the active shadow configuration, refreshed each rendered frame. Lets a
/// host surface what is actually casting shadows (type, resolution, caster count) and flag when more
/// shadow-casting local lights were requested than the renderer's budget allows.
public struct ShadowDiagnostics: Equatable, Sendable {
    /// Whether shadow diagnostics are active for the current frame.
    public var isEnabled: Bool
    /// The directional sun has a shadow caster this frame (a directional light, shadows enabled).
    public var directionalShadowActive: Bool
    /// Number of active directional cascades.
    public var directionalCascadeCount: Int
    /// Directional cascade shadow-map resolution.
    public var directionalMapSize: Int
    /// Point lights actually given a cube-map slice this frame (≤ the renderer's point budget).
    public var pointShadowActiveCount: Int
    /// Point lights that asked to cast (`castsShadows`), before clamping to the budget.
    public var pointShadowRequestedCount: Int
    /// Point light cube-map face resolution.
    public var pointShadowCubeSize: Int
    /// Spot lights actually given a map slice this frame (≤ the renderer's spot budget).
    public var spotShadowActiveCount: Int
    /// Spot lights that asked to cast (`castsShadows`), before clamping to the budget.
    public var spotShadowRequestedCount: Int
    /// Spot light shadow-map resolution.
    public var spotShadowMapSize: Int
    /// Mesh items eligible to cast shadows (lit, non-emissive) submitted this frame.
    public var shadowCasterMeshCount: Int
    /// Directional lights that asked to cast (`castsShadows`) this frame. Only **one** cascaded
    /// shadow map exists; the strongest caster owns it and any other casting directional renders
    /// unshadowed — hosts should surface a warning when this exceeds 1 (see
    /// ``isOverDirectionalShadowBudget``).
    public var directionalShadowRequestedCount: Int

    /// Creates a shadow diagnostics snapshot.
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
                shadowCasterMeshCount: Int = 0,
                directionalShadowRequestedCount: Int = 0) {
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
        self.directionalShadowRequestedCount = directionalShadowRequestedCount
    }

    /// More shadow-casting point or spot lights were requested than the renderer could service.
    public var isOverLocalShadowBudget: Bool {
        pointShadowRequestedCount > pointShadowActiveCount || spotShadowRequestedCount > spotShadowActiveCount
    }

    /// More than one directional light requested shadows: only the strongest gets the cascaded map,
    /// the rest render unshadowed (they light through walls).
    public var isOverDirectionalShadowBudget: Bool {
        directionalShadowRequestedCount > 1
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
    /// Whether the viewport grid is drawn.
    public var isEnabled: Bool
    /// Visibility rule for cameras above/below the grid plane.
    public var visibility: RendererViewportGridVisibility
    /// World-space Y height of the grid plane.
    public var elevation: Float
    /// Half-extent of the grid along X, in world units.
    public var extent: Float
    /// Half-extent along Z, in world units. `nil` keeps the grid square (uses ``extent``).
    ///
    /// Exists so the grid can be drawn to a rectangular footprint — an asset's declared size budget
    /// is width × depth, and a square grid could only show one of the two.
    public var depthExtent: Float?
    /// World-space distance between minor grid lines.
    public var spacing: Float
    /// Number of minor intervals between major grid lines.
    public var majorLineEvery: Int
    /// Minor grid line colour.
    public var minorColor: Vector3
    /// Minor grid line alpha in `0...1`.
    public var minorAlpha: Float
    /// Major grid line colour.
    public var majorColor: Vector3
    /// Major grid line alpha in `0...1`.
    public var majorAlpha: Float
    /// X-axis line colour.
    public var xAxisColor: Vector3
    /// Z-axis line colour.
    public var zAxisColor: Vector3
    /// Axis line alpha in `0...1`.
    public var axisAlpha: Float
    /// Minor line width in pixels.
    public var minorLineWidthPixels: Float
    /// Major line width in pixels.
    public var majorLineWidthPixels: Float
    /// Axis line width in pixels.
    public var axisLineWidthPixels: Float
    /// Fade start distance; zero disables fading unless ``fadeEndDistance`` is larger.
    public var fadeStartDistance: Float
    /// Fade end distance; must be greater than ``fadeStartDistance`` to enable fading.
    public var fadeEndDistance: Float

    /// Creates sanitized viewport grid settings.
    public init(
        isEnabled: Bool = true,
        visibility: RendererViewportGridVisibility = .twoSided,
        elevation: Float = 0,
        extent: Float = 24,
        depthExtent: Float? = nil,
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
        // Sanitized like `extent`: a depth smaller than one cell would draw a grid with no lines.
        self.depthExtent = depthExtent.map { max($0, sanitizedSpacing) }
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

/// Controls the realtime raster foreground mesh layer.
///
/// Meshes assigned to ``MeshRenderLayer/foreground`` are rendered after the world colour pass and
/// before editor/game UI overlays. The layer is intended for camera-facing foreground geometry that
/// should not be clipped by nearby world depth. Foreground mesh participation in picking, shadows,
/// and path-tracing geometry is controlled per ``MeshComponent``; by default foreground components
/// opt out of those world systems.
public struct RendererForegroundLayerSettings: Equatable, Sendable {
    /// Depth policy used when drawing foreground meshes.
    public enum DepthMode: Int, Sendable, Equatable {
        /// Clear a foreground-only depth target before drawing the layer, so foreground meshes depth
        /// test against each other but never against world depth.
        case clearDepthBeforeLayer = 0
        /// Ignore depth tests and do not write depth. Useful for simple single-mesh overlays.
        case alwaysPassNoDepthWrite = 1
    }

    /// Whether foreground-layer meshes are drawn by the raster path.
    public var isEnabled: Bool
    /// Depth behavior for the foreground layer.
    public var depthMode: DepthMode

    /// Creates foreground-layer settings.
    public init(
        isEnabled: Bool = true,
        depthMode: DepthMode = .clearDepthBeforeLayer
    ) {
        self.isEnabled = isEnabled
        self.depthMode = depthMode
    }
}

/// Immutable-at-construction renderer setup: clear color, output format, initial render mode,
/// preview/quality/shadow defaults, exposure, and tone mapping. Pass one to `MetalRenderer(configuration:)`.
public struct RenderConfiguration {
    /// Background clear color, stored linear (decoded from `clearColorEncoding` on init).
    public var clearColor: LinearRGBA
    /// Semantic drawable colour format resolved by the active backend.
    public var colorFormat: RendererColorFormat
    /// Initial renderer mode.
    public var renderMode: RendererMode
    /// Initial backend preference for path-tracer output.
    public var pathTracerBackend: RayTracingBackend
    /// Longest-side cap for the interactive path-tracer preview. Hosts can raise it
    /// for sharper inspection without changing the final render contract.
    public var pathTracerMaximumDimension: Int
    /// Requested MSAA sample count for the **realtime raster** viewport (the offscreen still path is
    /// always single-sample + supersampled and ignores this). The renderer clamps this to the nearest
    /// device-supported value in `{1, 2, 4}` at creation. Default `4` matches the historical hardcoded
    /// behavior where supported. See ``Renderer/rasterSampleCount``.
    public var rasterSampleCount: Int
    /// Requested realtime-raster render scale in `0.5...1`: the opaque/forward and raster post passes
    /// render into a `scale × native` target and upscale to the drawable (editor chrome stays full
    /// resolution). `1` (default) is byte-identical to native rendering. The offscreen still path
    /// always renders full-resolution and ignores this. See ``Renderer/rasterResolutionScale``.
    public var rasterResolutionScale: Float
    /// Requests per-pass GPU timing at renderer creation. Currently unavailable in Metal;
    /// ``RendererStats/passTimingsMilliseconds`` stays empty. Default `false`. See
    /// ``Renderer/collectsPassTimings``.
    public var collectsPassTimings: Bool
    /// Initial path-tracer quality settings.
    public var pathTracerSettings: RendererPathTracerSettings
    /// Initial debug view mode.
    public var debugViewMode: RendererDebugViewMode
    /// Optional initial quality preset.
    public var qualityPreset: RendererQualityPreset?
    /// Initial exposure value.
    public var exposure: Float
    /// Initial tone-mapping mode.
    public var toneMappingMode: RendererToneMappingMode
    /// Initial shadow settings.
    public var shadowSettings: RendererShadowSettings
    /// Atmospheric distance fog applied in the forward pass. Default disabled.
    public var fog: RendererFogSettings
    /// Participating media / volumetric light scattering. Default disabled.
    public var volumetric: RendererVolumetricSettings
    /// Raster bloom applied in the post pass. Default preserves Atomic's historical bloom.
    public var bloom: RendererBloomSettings
    /// Final-image color grading applied in the raster post pass. Default identity/disabled.
    public var colorGrading: RendererColorGradeSettings
    /// Live raster screen-space ambient occlusion. Default disabled.
    public var ambientOcclusion: RendererAmbientOcclusionSettings
    /// Anti-aliasing technique for the realtime raster viewport. Defaults to `.msaa(rasterSampleCount)`;
    /// an explicit `.msaa(n)` overrides `rasterSampleCount` (one source of truth).
    public var antiAliasing: RendererAntiAliasingSettings
    /// Realtime raster specular anti-aliasing. Default enabled.
    public var specularAntialiasing: RendererSpecularAntialiasingSettings
    /// Realtime raster foreground mesh layer. Default enabled with world-depth reset.
    public var foregroundLayer: RendererForegroundLayerSettings
    /// Planetary atmospheric scattering (Rayleigh/Mie). Default disabled.
    public var atmosphere: RendererAtmosphereSettings
    /// Light-source visual (disc + HDR glare) for the primary directional light. Default disabled.
    public var lightVisual: RendererLightVisualSettings

    /// Creates renderer configuration, decoding clear colour and applying preset overrides.
    public init(
        clearColor: LinearRGBA = LinearRGBA(red: 0.07, green: 0.07, blue: 0.09, alpha: 1),
        clearColorEncoding: ColorEncoding = .sRGB,
        colorFormat: RendererColorFormat = .sdr,
        renderMode: RendererMode = .realtime,
        pathTracerBackend: RayTracingBackend = .automatic,
        pathTracerMaximumDimension: Int = 720,
        rasterSampleCount: Int = 4,
        rasterResolutionScale: Float = 1,
        collectsPassTimings: Bool = false,
        pathTracerSettings: RendererPathTracerSettings = RendererPathTracerSettings(),
        debugViewMode: RendererDebugViewMode = .shaded,
        qualityPreset: RendererQualityPreset? = nil,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        shadowSettings: RendererShadowSettings = RendererShadowSettings(),
        fog: RendererFogSettings = RendererFogSettings(),
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        bloom: RendererBloomSettings = RendererBloomSettings(),
        colorGrading: RendererColorGradeSettings = RendererColorGradeSettings(),
        ambientOcclusion: RendererAmbientOcclusionSettings = RendererAmbientOcclusionSettings(),
        specularAntialiasing: RendererSpecularAntialiasingSettings = RendererSpecularAntialiasingSettings(),
        foregroundLayer: RendererForegroundLayerSettings = RendererForegroundLayerSettings(),
        atmosphere: RendererAtmosphereSettings = RendererAtmosphereSettings(),
        lightVisual: RendererLightVisualSettings = RendererLightVisualSettings(),
        antiAliasing: RendererAntiAliasingSettings? = nil
    ) {
        self.clearColor = clearColorEncoding.decodeToLinear(clearColor)
        self.colorFormat = colorFormat
        self.renderMode = renderMode
        self.pathTracerBackend = pathTracerBackend
        self.pathTracerMaximumDimension = max(32, pathTracerMaximumDimension)
        self.rasterSampleCount = rasterSampleCount
        self.rasterResolutionScale = max(0.5, min(1, rasterResolutionScale))
        self.collectsPassTimings = collectsPassTimings
        self.pathTracerSettings = qualityPreset?.settings.pathTracerSettings
            ?? pathTracerSettings.sanitized()
        self.debugViewMode = debugViewMode
        self.qualityPreset = qualityPreset
        self.exposure = exposure
        self.toneMappingMode = toneMappingMode
        if let qualityPreset {
            // Presets override shadow quality but carry no budget opinion: the local-light shadow
            // budgets are init-time allocation sizes, kept from the explicitly passed settings.
            var presetShadowSettings = qualityPreset.settings.shadowSettings
            let sanitizedSettings = shadowSettings.sanitized()
            presetShadowSettings.maxPointShadowLights = sanitizedSettings.maxPointShadowLights
            presetShadowSettings.maxSpotShadowLights = sanitizedSettings.maxSpotShadowLights
            presetShadowSettings.pointShadowCubeSize = sanitizedSettings.pointShadowCubeSize
            self.shadowSettings = presetShadowSettings
        } else {
            self.shadowSettings = shadowSettings.sanitized()
        }
        self.fog = fog.sanitized()
        self.volumetric = volumetric.sanitized()
        self.bloom = bloom.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
        self.specularAntialiasing = specularAntialiasing.sanitized()
        self.foregroundLayer = foregroundLayer
        self.atmosphere = atmosphere.sanitized()
        self.lightVisual = lightVisual.sanitized()
        // `nil` (default) derives the AA settings from `rasterSampleCount` so the two knobs cannot
        // conflict at configuration time; an explicit value wins (its `.msaa(n)` count also
        // overrides `rasterSampleCount`, keeping one source of truth).
        if let antiAliasing {
            let sanitizedAA = antiAliasing.sanitized()
            self.antiAliasing = sanitizedAA
            if case .msaa(let samples) = sanitizedAA.mode {
                self.rasterSampleCount = samples
            }
        } else {
            self.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(rasterSampleCount))
        }
    }
}

public extension ColorEncoding {
    /// Decodes a backend-neutral RGBA value from this encoding into linear colour space.
    func decodeToLinear(_ color: LinearRGBA) -> LinearRGBA {
        LinearRGBA(
            red: decodeToLinear(color.red),
            green: decodeToLinear(color.green),
            blue: decodeToLinear(color.blue),
            alpha: color.alpha
        )
    }
}

/// The outcome of the most recent render tick: rendered, idle, skipped (with the reason), or
/// failed mid-frame (with the failing stage).
public enum RendererFrameStatus: Equatable, Sendable {
    case idle
    case rendered
    case skippedNoActiveCamera
    /// The view had no drawable or render pass descriptor available this tick.
    case skippedDrawableUnavailable
    case skippedRendererNotReady
    /// The frame's render graph failed to compile (declared pass reads/writes are inconsistent).
    case failedRenderGraphCompile
    /// The transient texture pool could not allocate the frame's intermediate render targets.
    case failedTransientAllocation
    /// A render pass failed while encoding: a required pipeline, intermediate texture, or command
    /// encoder was unavailable mid-frame, or required mesh buffers could not be allocated.
    case failedRenderEncoding
    /// At least one command buffer failed GPU execution; see the renderer failure diagnostic.
    case failedGPUExecution
}

/// Per-frame transient GPU/CPU-backed renderer memory that is not part of the stable mesh or texture caches.
///
/// Hosts use this breakdown to distinguish normal temporary render-target residency from leaks in durable resource caches.
public struct RendererTransientMemoryStats: Equatable, Sendable {
    /// Shadow-map render targets retained for reuse across frames.
    public var shadowByteCount: Int
    /// Selection mask/outline intermediate targets retained for reuse across frames.
    public var selectionByteCount: Int
    /// GPU path-tracer output textures.
    public var pathTracerOutputTextureByteCount: Int
    /// GPU path-tracer depth/normal/albedo attribute texture.
    public var pathTracerAttributeTextureByteCount: Int
    /// GPU path-tracer HDR accumulation ping-pong textures.
    public var pathTracerAccumulationTextureByteCount: Int
    /// GPU path-tracer linear BVH triangle/node buffers.
    public var pathTracerAccelerationBufferByteCount: Int
    /// Unique builder-owned Metal RT structures and retained build/geometry buffers, including
    /// unsubmitted cached mesh generations. Uses AS allocated sizes and logical buffer lengths;
    /// external/GPU-only readers and device allocator overhead are outside this category.
    public var pathTracerMetalRTAccelerationStructureByteCount: Int
    /// GPU path-tracer light-list buffer.
    public var pathTracerLightBufferByteCount: Int
    /// Fallback material texture used when a sampled material map is unavailable.
    public var pathTracerFallbackTextureByteCount: Int

    /// Total memory owned by the GPU path-tracer pass.
    public var pathTracerByteCount: Int {
        pathTracerOutputTextureByteCount
            + pathTracerAttributeTextureByteCount
            + pathTracerAccumulationTextureByteCount
            + pathTracerAccelerationBufferByteCount
            + pathTracerMetalRTAccelerationStructureByteCount
            + pathTracerLightBufferByteCount
            + pathTracerFallbackTextureByteCount
    }

    /// Total transient renderer memory represented by this breakdown.
    public var totalByteCount: Int {
        shadowByteCount
            + selectionByteCount
            + pathTracerByteCount
    }

    /// Creates a transient-memory breakdown.
    public init(
        shadowByteCount: Int = 0,
        selectionByteCount: Int = 0,
        pathTracerOutputTextureByteCount: Int = 0,
        pathTracerAttributeTextureByteCount: Int = 0,
        pathTracerAccumulationTextureByteCount: Int = 0,
        pathTracerAccelerationBufferByteCount: Int = 0,
        pathTracerMetalRTAccelerationStructureByteCount: Int = 0,
        pathTracerLightBufferByteCount: Int = 0,
        pathTracerFallbackTextureByteCount: Int = 0
    ) {
        self.shadowByteCount = shadowByteCount
        self.selectionByteCount = selectionByteCount
        self.pathTracerOutputTextureByteCount = pathTracerOutputTextureByteCount
        self.pathTracerAttributeTextureByteCount = pathTracerAttributeTextureByteCount
        self.pathTracerAccumulationTextureByteCount = pathTracerAccumulationTextureByteCount
        self.pathTracerAccelerationBufferByteCount = pathTracerAccelerationBufferByteCount
        self.pathTracerMetalRTAccelerationStructureByteCount = pathTracerMetalRTAccelerationStructureByteCount
        self.pathTracerLightBufferByteCount = pathTracerLightBufferByteCount
        self.pathTracerFallbackTextureByteCount = pathTracerFallbackTextureByteCount
    }
}

/// GPU time attributed to a named render pass by a backend with valid per-encoder instrumentation.
///
/// The Metal backend currently leaves ``RendererStats/passTimingsMilliseconds`` empty. Timestamps
/// between asynchronous encoders cannot prove a pass duration; scaling those intervals to the whole
/// command buffer fabricated a partition. Keep this value type for compatible host/backend APIs.
public struct RendererPassTiming: Equatable, Sendable {
    /// The render-graph pass name this bucket measures (e.g. `shadows`, `forward`, `post`). Generic —
    /// a renderer-pass identifier, never a host/domain concept.
    public var name: String
    /// GPU wall time attributed to the pass this frame, in milliseconds.
    public var gpuMilliseconds: Double

    /// Creates a per-pass GPU timing bucket.
    public init(name: String, gpuMilliseconds: Double) {
        self.name = name
        self.gpuMilliseconds = gpuMilliseconds
    }
}

/// Per-frame renderer diagnostics: timing (CPU/GPU), scene/draw counts, cache hit/miss/memory, and
/// path-tracer state. Some memory fields are only populated when `collectsDetailedStats` is on.
public struct RendererStats: Equatable, Sendable {
    /// Monotonic renderer frame index.
    public var frameIndex: UInt64
    /// True while the row describes CPU submission whose GPU outcome is still pending.
    /// `didRenderFrame` and `.rendered` describe encoded work until this becomes false.
    public var gpuCompletionPending = false
    /// Outcome of the most recent render tick; pending GPU execution is marked separately.
    public var frameStatus: RendererFrameStatus
    /// Whether the most recent tick produced and submitted a frame.
    public var didRenderFrame: Bool
    /// True when this frame's colour pipeline ran through the render graph. Always true now that
    /// the render graph is the only raster backend; retained for diagnostics/compatibility.
    public var usedRenderGraph = false
    /// True when this frame built its forward per-tile light lists on the GPU
    /// (`Renderer.useGPULightTiling`); false for the CPU path. Diagnostics only.
    public var usedGPULightTiling = false
    /// True when this frame evaluated volumetrics in the deferred reduced-resolution pass
    /// (``RendererVolumetricSettings/resolutionScale``); false when volumetrics were disabled or
    /// fell back to the inline in-fragment march (no post pass / no readable depth / debug view).
    /// Diagnostics only.
    public var usedDeferredVolumetrics = false
    /// True when this frame composited its transparent surfaces through weighted OIT; false when it
    /// drew them sorted back to front, or had none. Diagnostics only.
    public var usedWeightedOIT = false
    /// True when this frame evaluated SSAO in the reduced-resolution pass
    /// (``RendererAmbientOcclusionSettings/resolutionScale`` below `1`); false when AO was disabled,
    /// ran at full resolution, or fell back to the inline estimate (no post pass / no readable depth
    /// / debug view / still). Diagnostics only.
    public var usedReducedResolutionAmbientOcclusion = false
    /// True when this frame ran the raster TAA resolve (velocity target + temporal accumulation —
    /// ``RendererAntiAliasingMode/temporal``); false when MSAA/no-AA rendered the frame or TAA was
    /// bypassed (no scene-color intermediate / debug view / still). Diagnostics only.
    public var usedTemporalAntiAliasing = false
    /// True when MetalFX rebuilt this frame at full size (``RendererRasterUpscaling/temporal``). Diagnostics only.
    public var usedTemporalRasterUpscaling = false
    /// True when this frame ran the scene-color pipeline in scene-referred HDR (HDR ordering:
    /// HDR transient, deferred exposure/tone map in the post composite, OIT composed before the
    /// TAA resolve). False on the classic display-referred path — including the fallback when the
    /// format-matched pipeline variants could not be built. Diagnostics only.
    public var usedHDRSceneColor = false
    /// True when this frame encoded the screen-space GI chain (gather + temporal + upsample —
    /// ``RendererGlobalIlluminationSettings/screenSpaceGI``); false when SSGI is disabled, TAA is
    /// not active (SSGI requires the temporal chain), or the pass could not encode. Diagnostics
    /// only.
    public var usedScreenSpaceGI = false
    /// Set when ``Renderer/debugViewMode`` selected a buffer visualization this frame could not
    /// present, because the target it inspects was not produced — its feature is off, or the pass did
    /// not encode. `nil` when a shading mode was selected or the requested buffer *was* presented.
    ///
    /// Without this the frame would silently fall back to the composited image, which is
    /// indistinguishable from "the buffer is uniformly black". Hosts should surface the unavailable
    /// view rather than leave the user reading a shaded frame as buffer contents.
    public var unavailableDebugBufferView: RendererDebugViewMode?
    /// True when this frame's SSR ran the temporally stabilized path (trace to the dedicated
    /// reflection target + history accumulation + composite —
    /// ``RendererScreenSpaceReflectionSettings/isTemporalStabilizationEnabled``); false when SSR
    /// is off, TAA is not active, stabilization is disabled, or the chain could not encode (the
    /// direct additive composite ran instead). Diagnostics only.
    public var usedScreenSpaceReflectionTemporal = false
    /// True when this frame's SSR bound the hardware ray-traced miss fallback
    /// (``RendererScreenSpaceReflectionSettings/isRayTracedFallbackEnabled``): the shared
    /// acceleration structure + material triangles were prepared and the march's misses traced.
    /// False when the fallback is off, the device lacks ray tracing, or the scene had no traceable
    /// geometry. Diagnostics only.
    public var usedRayTracedReflectionFallback = false
    /// Number of lights whose shadows were traced into the ray-traced shadow mask this frame.
    /// `0` when no light opts into `.rayTraced`, the device lacks ray
    /// tracing, or the frame fell back to shadow maps (no acceleration structure / no depth — the
    /// documented safe fallback), so a non-zero value certifies the mask was actually traced.
    /// Diagnostics only.
    public var rayTracedShadowLightCount = 0
    /// Completed-frame rate reported by the renderer.
    public var framesPerSecond: Double
    /// CPU wall time for the current frame.
    public var cpuFrameTimeSeconds: Double
    /// Rolling average CPU frame time.
    public var cpuAverageFrameTimeSeconds: Double
    /// Rolling minimum CPU frame time.
    public var cpuMinimumFrameTimeSeconds: Double
    /// Rolling maximum CPU frame time.
    public var cpuMaximumFrameTimeSeconds: Double
    /// **Main-thread** time spent acquiring the drawable in the current frame.
    ///
    /// Measures only the drawable acquisition that happens on the main actor: eager acquisition (up
    /// front) or late-main acquisition (just before submission). With worker-side drawable acquisition
    /// (the default async path), the native drawable-pool wait happens on the render worker instead,
    /// so this is `0` for those frames — the
    /// main thread no longer blocks on the drawable pool, which is the point of moving acquisition
    /// off-main. It stays an honest measure of *main-thread* drawable stall in every mode.
    public var cpuDrawableWaitTimeSeconds: Double
    /// CPU time spent waiting for the renderer frame-in-flight semaphore in the current frame.
    public var cpuFrameThrottleTimeSeconds: Double
    /// Total active renderer CPU work for a submitted frame. Explicitly phased live-raster frames sum
    /// main preparation, worker encoding, and main completion; legacy/early-exit paths fall back to
    /// frame wall time minus known main drawable/throttle waits.
    public var cpuEncodeTimeSeconds: Double
    /// Main-thread time a pipelined frame waited, after capturing its snapshot, for the previous
    /// frame's encoding to finish (see ``MetalRenderer/overlapsFrameCaptureWithEncoding``). `0` when
    /// the frame was not captured ahead.
    public var cpuPipelineWaitTimeSeconds: Double = 0
    /// Whether this frame was collected and captured while the previous frame still encoded.
    public var pipelinedFrameCapture = false
    /// Active main-actor raster preparation before worker submission, excluding drawable and
    /// frame-throttle waits. Includes scene collection, immutable snapshot/resource planning, and
    /// render-graph compilation. `0` for paths that do not publish this split.
    public var cpuMainPreparationTimeSeconds: Double = 0
    /// Active main-actor work after worker encoding. Includes cache pruning and, on the synchronous
    /// path, status bookkeeping plus `present`/`commit`; excludes the async dispatch back to main,
    /// stats finalization, and the host completion callback.
    public var cpuMainCompletionTimeSeconds: Double = 0
    /// Time the asynchronous render worker spent waiting for the native drawable pool. Kept
    /// separate from ``cpuDrawableWaitTimeSeconds``, which remains an honest main-thread stall metric.
    public var cpuWorkerDrawableWaitTimeSeconds: Double = 0
    /// Active render-worker time spent preparing GPU resources, encoding the live raster graph, and
    /// calling `present`/`commit` on the asynchronous path. Excludes worker drawable wait, queueing,
    /// GPU execution, and the main completion hop. `0` for unsupported paths.
    public var cpuWorkerEncodeTimeSeconds: Double = 0
    /// Sum of the three active CPU phases for a submitted live-raster frame. This excludes drawable/
    /// throttle waits, async queue latency, GPU execution, and callback latency.
    public var cpuActiveFrameTimeSeconds: Double = 0
    // Measurement-only breakdown of main preparation for same-session attribution. These internal,
    // opt-in stopwatches cover collection, capture, mesh preparation, content planning and graph build;
    // their sum excludes remaining attachment/configuration work and is not presentation cadence.
    /// Main-actor time inside ``SceneRenderCollector/collect(scene:camera:)`` this frame.
    var cpuCollectTimeSeconds: Double = 0
    /// Main-actor time capturing (or reusing) the immutable raster frame snapshot this frame.
    var cpuSnapshotCaptureTimeSeconds: Double = 0
    /// Main-actor time in the per-item mesh-residency walk (visible + shadow meshes) this frame.
    var cpuMeshPrepareTimeSeconds: Double = 0
    /// Detailed-stats-only live raster content/RT-light plan construction time.
    var cpuRasterContentPlanTimeSeconds: Double = 0
    /// Detailed-stats-only live graph construction, compilation and resource resolution time.
    var cpuRasterGraphBuildTimeSeconds: Double = 0
    /// Portion of ``cpuCollectTimeSeconds`` spent building per-entry render items.
    var cpuCollectItemsTimeSeconds: Double = 0
    /// Portion of ``cpuCollectTimeSeconds`` spent in the render-state sort.
    var cpuCollectSortTimeSeconds: Double = 0
    /// GPU execution time of the most recently completed frame's command buffer.
    /// Reported one frame late because completion is asynchronous; `0` until the
    /// first frame completes or when the backend cannot measure GPU time.
    public var gpuFrameTimeSeconds: Double
    /// Number of scene nodes visited during scene collection.
    public var visitedNodeCount: Int
    /// Number of draw calls submitted for the frame.
    public var drawCallCount: Int
    /// Number of physical raster mesh draws submitted with `instanceCount > 1` this frame.
    public var instancedDrawCallCount: Int = 0
    /// Physical directional-cascade shadow draws submitted this frame, summed over cascades. With
    /// batching a run of compatible casters is one draw, so this is well below the caster count.
    public var shadowDrawCallCount: Int = 0
    /// Subset of ``shadowDrawCallCount`` submitted with `instanceCount > 1`.
    public var shadowInstancedDrawCallCount: Int = 0
    /// Shadow-casting items skipped by a directional cascade because their bounds lie outside its
    /// light volume, summed over cascades.
    public var shadowCascadeCulledCasterCount: Int = 0
    /// Directional-cascade texels drawn this frame, summed over cascades. A cascade drawn whole adds
    /// its map size squared; one kept from the previous frame adds only the strips its window newly
    /// covers and the footprints of the casters that changed (``Renderer/cacheStaticShadows``).
    public var shadowCascadeDrawnTexelCount: Int = 0
    /// Peak bytes of the per-frame shadow caster draw-uniform upload. Footprint, not copy traffic:
    /// the records are uploaded once and reused by every cascade.
    public var shadowInstanceBufferByteCount: Int = 0
    /// Number of physical mesh draws submitted by the shared forward/depth/G-buffer encoder. Unlike
    /// ``drawCallCount``, this excludes fullscreen post, sky, particles, and auxiliary shadow passes.
    public var forwardMeshDrawCallCount: Int = 0
    /// Number of logical raster mesh instances represented by submitted geometry draws. Scalar mesh
    /// draws contribute one; an instanced draw contributes its `instanceCount`.
    public var drawnMeshInstanceCount: Int = 0
    /// Largest logical instance count represented by one physical raster mesh draw this frame.
    public var largestInstanceBatch: Int = 0
    /// Peak used-byte footprint of any frame-slot draw-uniform binding prepared for raster
    /// instancing this frame. This is not cumulative CPU upload traffic: separate pass encoders may
    /// rewrite the same immutable snapshot payload byte-identically.
    public var instanceBufferByteCount: Int = 0
    /// Successful forward draw-uniform ring growth allocations in this frame.
    /// Steady capacity is zero; this excludes other buffers/textures and CPU allocations.
    public var forwardDrawBufferAllocationCount: Int = 0
    /// Logical mesh instances that used scalar submission because batching was disabled/ineligible or
    /// the draw-uniform upload could not be represented or allocated.
    public var instancingFallbackCount: Int = 0
    /// Number of meshes culled before drawing.
    public var culledMeshCount: Int
    /// Number of vertices submitted for drawing.
    public var drawnVertexCount: Int
    /// Number of triangles submitted for drawing.
    public var drawnTriangleCount: Int
    /// Total vertex count in the collected scene.
    public var sceneVertexCount: Int
    /// Total triangle count in the collected scene.
    public var sceneTriangleCount: Int
    /// GPU Hi-Z depth-pyramid dimensions / mip count built this frame (`Renderer.buildsHiZPyramid`
    /// or `Renderer.usesHiZVisibilityCulling`); `0` when the pyramid was not built.
    public var hizPyramidWidth = 0
    /// GPU Hi-Z depth-pyramid height built this frame.
    public var hizPyramidHeight = 0
    /// GPU Hi-Z depth-pyramid mip count built this frame.
    public var hizPyramidMipCount = 0
    /// GPU visibility classification counts (one cycle late). `0` when the visibility pass did not run.
    public var hizVisibleCount = 0
    /// GPU visibility occluded count from the previous completed classification.
    public var hizOccludedCount = 0
    /// GPU visibility unknown/conservative-keep count from the previous completed classification.
    public var hizUnknownCount = 0
    /// Previous-frame Hi-Z draws skipped this frame. `0` when the culling gate is disabled, reset, or
    /// no previous occluded set is safe to consume.
    public var hizCulledDrawCount = 0
    /// Mesh resource cache hits this frame.
    public var meshCacheHitCount: Int
    /// Mesh resource cache misses this frame.
    public var meshCacheMissCount: Int
    /// Mesh buffer uploads this frame.
    public var meshUploadCount: Int
    /// Deformed meshes (``Mesh/deformation``) whose new vertices the GPU computed this frame.
    public var gpuDeformedMeshCount = 0
    /// Deformed meshes whose new vertices the CPU computed and uploaded this frame: their kernel is still
    /// compiling, or could not be built.
    public var cpuDeformedMeshCount = 0
    /// Index-buffer writes this frame. A fixed-topology streaming mesh uploads new vertices while
    /// this stays at `0` after the immutable topology allocation has warmed.
    public var meshIndexUploadCount: Int
    /// Number of immutable mesh generations retained by the renderer cache; one logical asset may
    /// have several simultaneously referenced generations.
    public var meshBufferCacheCount: Int
    /// Sum of unique vertex/index buffer lengths retained by the mesh cache. Shared topology is
    /// counted once; driver overhead and allocations retained only by pending GPU work are excluded.
    public var meshBufferMemoryByteCount: Int
    /// Texture resource cache hits this frame.
    public var textureCacheHitCount: Int
    /// Texture resource cache misses this frame.
    public var textureCacheMissCount: Int
    /// Texture uploads this frame.
    public var textureUploadCount: Int
    /// Texture resources pruned this frame.
    public var texturePruneCount: Int
    /// Number of texture resources retained by renderer caches.
    public var textureResourceCacheCount: Int
    /// Bytes retained by texture resource caches.
    public var textureResourceMemoryByteCount: Int
    /// Detailed transient render memory for the current frame.
    public var transientRenderMemory: RendererTransientMemoryStats
    /// Total transient render memory for compatibility with older diagnostics UIs.
    public var transientRenderMemoryByteCount: Int
    /// Actual backend that produced the current path-tracer frame.
    /// `.automatic` means no concrete path-tracer backend produced a frame this tick.
    public var pathTracerResolvedBackend: RayTracingBackend
    /// Width of the internal path-tracer render target.
    public var pathTracerWidth: Int
    /// Height of the internal path-tracer render target.
    public var pathTracerHeight: Int
    /// Accumulated path-tracer sample count.
    public var pathTracerSampleCount: Int
    /// Slices the path tracer's sample in progress is cut into (``RendererPathTracerSettings/frameBudgetMilliseconds``):
    /// 1 traces the whole image each frame.
    public var pathTracerSliceCount = 1
    /// GPU milliseconds the path tracer's trace of one whole sample costs at this frame's size, as measured
    /// while a frame budget is set; nil before anything is measured or without a budget.
    public var pathTracerSampleMilliseconds: Double?
    /// Upscaler requested by the host for path-tracer presentation.
    public var pathTracerRequestedUpscaler: RendererUpscalerMode
    /// Upscaler that was actually applied this frame; `.native` means no upscaling pass ran.
    public var pathTracerAppliedUpscaler: RendererUpscalerMode
    /// Width presented to the drawable after optional upscaling.
    public var pathTracerPresentationWidth: Int
    /// Height presented to the drawable after optional upscaling.
    public var pathTracerPresentationHeight: Int
    /// CPU time spent preparing path-tracer acceleration data for this frame.
    public var pathTracerAccelerationBuildTimeSeconds: Double
    /// True when the acceleration data came from the cached geometry key instead of a rebuild.
    public var pathTracerAccelerationDidReuse: Bool
    /// Primitive count represented by the path-tracer acceleration data.
    public var pathTracerAccelerationPrimitiveCount: Int
    /// Instance/geometry count represented by the path-tracer acceleration data.
    public var pathTracerAccelerationInstanceCount: Int
    /// Number of lights submitted to the renderer this frame.
    public var lightCount: Int
    /// Analytic-light budget slots that changed hands this frame (see
    /// ``SceneRenderSubmission/lightSelectionChangeCount``). `0` on a scene under budget, and `0` for a
    /// camera dolly through an over-budget scene whose lights did not change: selection applies an
    /// incumbency boost so motion alone never re-ranks the kept set, and a light that appeared this
    /// frame must outrank an established one by 2x to take its slot. A persistently non-zero value
    /// while nothing enters or leaves the scene means the kept set is churning — visible as pools of
    /// light popping in and out.
    public var lightSelectionChangeCount: Int = 0
    /// Scene lights the renderer dropped this frame because the per-frame analytic-light budget
    /// (``RendererShadowSettings/maxAnalyticLights``) was exceeded. `0` when every light was submitted.
    /// The selection is renderer-owned and documented (importance by power and camera distance,
    /// directional first) so hosts do not reimplement a ranking; this counter is what keeps the drop from
    /// being silent. Emissive *geometry* is not bounded by this budget and never appears here.
    ///
    /// This counts drops at *submission*. A submitted light can still miss a dense tile's list — that is
    /// counted separately in ``forwardTileLightOverflowCount``.
    public var droppedLightCount: Int = 0
    /// Per-tile light-list slots the CPU forward binning could not fill this frame, summed over tiles: the
    /// normal tile capacity covers all 512 submitted lights, so supported scenes should report zero.
    /// One light overflowing three tiles would count three times —
    /// the quantity is how much shading the frame lost, not how many distinct lights were involved.
    ///
    /// Published after current-frame CPU encoding, including the first frame and synchronous
    /// offscreen raster stats. Both full/reduced grid counters reset at the encoding boundary;
    /// a grid unused by this frame contributes zero. This is not a previous-frame observation.
    ///
    /// GPU-binned grids contribute zero here; mixed frames count only CPU-binned grids. Observe
    /// ``MetalRenderer/lightTilingHandler`` for opt-in completed GPU counts, correlated by frame index.
    /// A zero CPU value cannot certify that GPU tile lists did not overflow.
    /// A persistently non-zero CPU value indicates the scene exceeds the current per-tile capacity.
    public var forwardTileLightOverflowCount: Int = 0
    /// Successful unique forward light-buffer writes made while encoding this frame (including its
    /// first frame). Equal light values and shadow assignments share one upload across shaded layers
    /// and volumetrics. Normally `1` for a shaded frame, `0` when no encode requests a buffer; distinct
    /// versions legitimately count separately and use separate storage. This is upload traffic, not
    /// draw count or a previous-frame sample. The empty-light placeholder counts as one write.
    public var forwardLightRingWriteCount: Int = 0
    /// Number of particle/billboard instances actually drawn this frame (after any capacity clamp).
    public var particleInstanceCount: Int = 0
    /// Number of particle/billboard batches (GPU-instanced draws) submitted this frame, after the
    /// per-frame source-count clamp. One ``ParticleSource`` contributes one batch.
    public var particleBatchCount: Int = 0
    /// Successful particle instance-buffer allocations across all particle encodes in this frame.
    public var particleBufferAllocationCount: Int = 0
    /// Particle instance bytes written by the CPU, excluding buffer capacity and texture uploads.
    public var particleBufferUploadByteCount: Int = 0
    /// Number of particle instances dropped this frame because the documented per-frame instance
    /// budget (8192) was
    /// exceeded. `0` when the frame stayed within budget. Diagnostics only — a persistently non-zero
    /// value means an effect is over budget.
    public var particleDroppedInstanceCount: Int = 0
    /// MSAA sample count the realtime raster path actually used this frame (`Renderer.rasterSampleCount`
    /// after device clamping; `1` when MSAA is disabled or the frame was not a live raster frame).
    /// Diagnostics only.
    public var rasterSampleCount: Int = 1
    /// Width in pixels the realtime raster scene+post passes rendered at this frame. Equals the drawable
    /// width at ``rasterResolutionScale`` `1`; smaller when the render scale reduced the raster target
    /// before the full-resolution upscale to the drawable. `0` when no live raster frame ran. Diagnostics only.
    public var rasterRenderWidth: Int = 0
    /// Height in pixels the realtime raster scene+post passes rendered at this frame. See
    /// ``rasterRenderWidth``. Diagnostics only.
    public var rasterRenderHeight: Int = 0

    // MARK: Cache-effectiveness counters
    //
    // Additive, default-zero per-frame recompute counters for render caches whose miss is expensive
    // *and* invisible to output (a 100%-miss cache produces byte-identical pixels, so correctness and
    // golden tests are structurally blind to it). A static,
    // settled frame must drive all of these to `0` after warm-up; a non-zero value on an unchanged scene
    // is a silent per-frame recompute. Behavioral cache-hit tests and the `--self-check-held-selection`
    // phase gate on these deterministically, without wall-clock timing.

    /// Full feature-edge (selection-outline) adjacency extractions performed this frame. The
    /// O(triangles) build runs on the main-thread render loop, so a held selection on a static mesh
    /// must extract once and then stay at `0` every subsequent frame. A smooth mesh (no feature
    /// creases) extracts an *empty* set — which still has to be cached, or it re-extracts every frame
    /// invisibly. The counter makes that bug loud.
    public var featureEdgeExtractionCount: Int = 0
    /// Full image-based-lighting (split-sum) precomputes performed this frame. The GPU convolution
    /// (equirect→cube, irradiance, prefilter) runs once per environment source; an unchanged
    /// environment must reuse the built maps, so a settled frame stays at `0`. A non-zero value on a
    /// static scene means the IBL source identity is churning and the convolution re-runs per frame.
    public var iblPrepareCount: Int = 0
    /// Static point-light cube-shadow slices re-rendered this frame (6 faces each). With
    /// `Renderer.cacheStaticShadows` on, an unchanged light reuses its retained cube slice while the casters
    /// within its range stay as they are, so a settled frame stays at `0`, and moving one object redraws only
    /// the lights it is or was near. Counts slices actually re-rendered, not slices present.
    public var pointShadowRerenderCount: Int = 0
    /// Spot- and area-light shadow-map slices re-rendered this frame. With `Renderer.cacheStaticShadows`
    /// on, an unchanged light over an unchanged caster set reuses its slice, so a settled frame stays at
    /// `0` (the same contract as ``pointShadowRerenderCount``).
    public var spotShadowRerenderCount: Int = 0
    /// Times this frame redrew the sky-occlusion height map (``RendererSkyOcclusionSettings``): 1 when
    /// the casters, the region or the size changed, 0 while the cached map is reused.
    public var skyOcclusionRedrawCount: Int = 0
    /// The viewport needs more frames to prepare or trace the current shadow atlas.
    public var surfaceShadowBakePending = false
    /// Weight of the regular shadow map during a live atlas transition. Zero outside a fade.
    public var surfaceShadowMapWeight: Float = 0
    /// Weight of the atlas's layer of the sky over the rooms' mean share of it, 0...1: between the two while the
    /// layer eases in (``RendererInteriorDaylightSettings/tracesSkyOnSurfaces``). Zero without the layer.
    public var surfaceSkyWeight: Float = 0
    /// The share the rooms' light before the last change still has over the new one, 0...1, while it eases
    /// (``RendererInteriorDaylightSettings/rooms``). Zero once the new light is whole.
    public var oldRoomLightShare: Float = 0
    /// Number of direct shadow atlas layers completed this frame. Zero on a cache hit.
    public var surfaceShadowLayerBakeCount: Int = 0
    /// World boxes where the shadow maps stand in for the atlas this frame, around casters that moved since
    /// it was traced; zero when the map weight covers the whole atlas.
    public var surfaceShadowRegionCount: Int = 0
    /// Atlas texels traced again this frame by a local update: those whose light a moved caster can change.
    public var surfaceShadowRetracedTexelCount: Int = 0
    /// Probe-volume update cycles this frame ran (``RendererProbeVolumeSettings``): 0 once the probes
    /// have settled and nothing changed.
    public var probeVolumeUpdateCycleCount: Int = 0
    /// Probes in the volume this frame lit with; 0 while the volume is off.
    public var probeVolumeProbeCount: Int = 0
    /// Whether the probes still have update cycles to run; the live viewport keeps rendering meanwhile.
    public var probeVolumeUpdatePending: Bool = false
    /// Texels the scene lightmap bakes (``RendererLightmapSettings``); 0 when it is off.
    public var lightmapTexelCount: Int = 0
    /// Samples every lightmap texel holds in the bake's current accumulation: the fewest of any layer shown.
    public var lightmapSamplesPerTexel: Int = 0
    /// Lightmap layers in use: the environment's and one per light (``RendererLightmapSettings/maxLayers``).
    public var lightmapLayerCount: Int = 0
    /// Whether the lightmap bake has work left (the live view keeps rendering until it settles).
    public var lightmapBakePending: Bool = false
    /// GPU milliseconds the last timed lightmap bake frame took; 0 when no bake ran or the device has no
    /// timestamp counters. Published a frame or two late.
    public var lightmapBakeMilliseconds: Double = 0
    /// Bytes the lightmap holds on the GPU: its atlas textures and layers, texel list, sums and scene
    /// triangles.
    public var lightmapMemoryBytes: Int = 0
    /// Path-tracer bottom-level acceleration structures (BLAS) built this frame on the hardware
    /// (Metal RT) backend — distinct immutable mesh generations, even when many instances share one.
    /// New or deformed generations build once; coexisting generations of one mesh ID remain separate. A
    /// static world with only a moving camera or rigidly moving objects stays at `0` after warm-up:
    /// moving an object is a top-level instance-transform update, not a BLAS rebuild. A non-zero value
    /// on a scene with no geometry edits can indicate `contentVersion` churn or re-admission after
    /// unsubmitted-cache eviction. Always `0` on the compute backend, which builds a single
    /// flat world-space BVH per changed frame and has no bottom-level partition (see the
    /// ENGINE_CONTRACTS "Path Tracer Static/Dynamic Geometry Partitioning" entry).
    public var pathTracerBottomLevelBuildCount: Int = 0
    /// Path-tracer instance references resolved from this/previous frame's BLAS cache on the hardware
    /// backend (unchanged geometry, whether or not the object moved). A cold four-instance shared mesh
    /// reports one build and three reuses. Whole-frame reuse reports zero builds/reuses. With `built`:
    /// per-frame BLAS cost is proportional to the deformed set, and rigid movers add only a top-level
    /// rebuild. `0` on the compute backend.
    public var pathTracerBottomLevelReuseCount: Int = 0
    /// True when the hardware-backend path tracer rebuilt only its top level this frame while reusing
    /// every bottom-level structure — the "something moved rigidly, nothing deformed" fast path
    /// (`bottomLevelBuildCount == 0` and the frame was not fully reused). Diagnostics only.
    public var pathTracerTopLevelOnlyRebuild: Bool = false
    /// Full software (compute-backend) BVH builds this frame (`0` or `1`). The CPU structure is built on a
    /// *geometry* change — a mesh added, removed, or edited — or when a refit degraded past the quality
    /// threshold. A scene whose objects only move stays at `0` after the first frame; a non-zero value on
    /// a scene with no geometry edits means mesh identity or content versions are churning.
    ///
    /// Always `0` on the hardware (Metal RT) backend, where **no** CPU BVH is built at all: that backend's
    /// partition is reported by ``pathTracerBottomLevelBuildCount`` / ``pathTracerBottomLevelReuseCount``
    /// instead. A non-zero value while ``pathTracerResolvedBackend`` is `.hardware` would mean the pass
    /// paid for a software structure the hardware path never traverses.
    public var pathTracerGeometryRebuildCount: Int = 0
    /// Software (compute-backend) BVH refits this frame (`0` or `1`): a placement-only delta — object or
    /// material-UV transforms — rebaked the world-space triangles and refit the node bounds while keeping
    /// the tree. This is the software counterpart of the hardware backend's "top level only" rebuild, and
    /// is mutually exclusive with a same-frame ``pathTracerGeometryRebuildCount`` (a refit that trips the
    /// quality fallback is reported as the rebuild it became). Always `0` on the hardware backend.
    public var pathTracerGeometryRefitCount: Int = 0
    /// Path-tracer material texture-atlas build tasks started since the renderer last reset its
    /// path-tracer state. **Cumulative**, unlike the per-frame counters above: atlas builds run off the
    /// frame thread, so a rebuild shows up as a slow first frame and elevated memory rather than as
    /// anything attributable. Holding a static camera over a static scene must leave this constant after
    /// the first build; a value that keeps climbing is a recurring repack.
    public var pathTracerTextureAtlasBuildCount: Int = 0
    /// How many of ``pathTracerTextureAtlasBuildCount`` completed as an *incremental append* — new tiles
    /// placed in the resident atlas's free space, resident tiles untouched — rather than a full repack.
    /// The difference is the number of full repacks, so "one material came into view" is distinguishable
    /// from "every texture was packed again". Cumulative.
    public var pathTracerTextureAtlasIncrementalUpdateCount: Int = 0
    /// Bytes currently resident in the path-tracer material texture atlas (page textures + region
    /// tables). Diagnostics only.
    public var pathTracerTextureAtlasByteCount: Int = 0
    /// Resident path-tracer atlas tiles stored below their source resolution because
    /// ``RendererPathTracerSettings/materialTextureAtlasByteBudget`` could not hold them at full size.
    /// `0` means every referenced texture is resident at source resolution. Diagnostics only.
    public var pathTracerTextureAtlasDownscaledTextureCount: Int = 0
    /// Emissive-triangle light-list rebuilds this frame (`0` or `1`). The list plus its Walker alias table
    /// is O(emissive triangles) to build and upload, so it is cached on a content hash over which items
    /// emit, their transforms, mesh versions, and emission. A frame in which no geometry or material
    /// revision changed must stay at `0` — a scene lit by a hundred emissive fixtures is then free to hold.
    public var pathTracerEmissiveRebuildCount: Int = 0
    /// Upper bound on shadow rays this frame, before background and range rejection.
    /// Counts screen pixels or surface texels times updated layers times samples. Zero on a cache hit. The pass's own GPU cost is not separately attributable: per-pass
    /// timing stamps *encoder stage boundaries*, and a compute dispatch that runs asynchronously
    /// retires its work inside whichever bucket is open when the GPU finishes, so `rtShadows` reads
    /// near-zero while its cost lands on a neighbouring pass. Divide the frame-over-frame
    /// ``gpuFrameTimeSeconds`` delta by this count to get cost per ray, which is the number that
    /// distinguishes trace cost from acceleration-structure churn (the latter shows up in
    /// ``pathTracerBottomLevelBuildCount`` instead).
    public var rayTracedShadowRayCount: Int = 0
    /// GPU milliseconds the ray-traced shadow *trace* dispatch took, measured by timestamps sampled at
    /// that compute encoder's own start/end rather than at frame-graph stage boundaries — so unlike the
    /// `rtShadows` pass bucket this attributes an async dispatch correctly. Published one frame late
    /// (a command-buffer completion handler resolves it) and `0` on a device with no timestamp counter
    /// set, or on a frame where no light traced. Divide by ``rayTracedShadowRayCount`` for cost per ray.
    public var rayTracedShadowTraceMilliseconds: Double = 0
    /// GPU milliseconds the ray-traced shadow *denoise* dispatch took, measured the same way. `0` when
    /// `RendererShadowSettings.rayTracedShadowDenoise` is off. Its cost scales with mask layers rather
    /// than with rays, so a host comparing this against ``rayTracedShadowTraceMilliseconds`` can tell
    /// trace cost from filter cost without a GPU capture.
    public var rayTracedShadowDenoiseMilliseconds: Double = 0
    /// Compute encoders the path tracer created for this frame's *trace* dispatches (`0` when no traced
    /// frame ran). All inner samples of a multi-sample temporal frame share **one** encoder — binding the
    /// scene (including the bottom-level-structure residency sweep) once and issuing one dispatch per
    /// sample — so this stays `1` at any `temporalSamplesPerFrame`. A value equal to the sample count
    /// means the per-sample re-bind regression is back (N encoders made the CPU
    /// encode, not the GPU trace, the cost of extra samples). The resolve/denoise encoders are not
    /// counted.
    public var pathTracerTraceEncoderCount: Int = 0
    /// Emissive triangles currently in the path tracer's light list. Every one of them is a next-event /
    /// ReSTIR DI sampling candidate — unlike analytic lights, emissive geometry has no per-frame cap, so
    /// this can be far larger than ``lightCount`` without anything being dropped.
    public var pathTracerEmissiveTriangleCount: Int = 0
    /// Spatial-index (``SceneRenderIndex``) entries re-snapshotted this frame because their transform
    /// or stable-ID mesh generation or bounds padding changed. A scene with N changed entries in an M-entry world
    /// drives this to ≈N, not M; a static/camera-only frame stays at `0`. Only the spatial-index collect
    /// path populates it.
    public var indexEntriesUpdatedCount: Int = 0
    /// Full ``SceneRenderIndex`` rebuilds this frame (`0` or `1`). A warm index rebuilds only on a
    /// *content* change (add/remove/visibility/component); a
    /// transform-only or static frame stays at `0`. A non-zero value while only objects *move* means
    /// the incremental update path regressed to full rebuilds.
    public var indexRebuildCount: Int = 0
    /// Compatibility counter for object-BVH refits. The flat scene index reports `0`: it refreshes
    /// changed entry bounds directly and does not maintain an unused tree. This does not count the
    /// separate path-tracing acceleration structures.
    public var indexRefitCount: Int = 0

    // MARK: Frame-path resource counters
    //
    // Additive, default-zero per-frame counters for resource work that happens *inside* frame
    // encoding: the world-streaming referee uses
    // them to show where first use and re-entry of streamed content cost a frame. A settled static
    // frame reports `0` for all of them. Dynamic textures (host-driven per-frame uploads), external
    // textures and editor chrome buffers are outside these counters.

    /// File-backed or generated textures read, decoded and uploaded synchronously while this frame
    /// was encoded, because the renderer cache had no copy (every cache miss that reached the texture
    /// loader, including failed loads). Each one stalls the encoding thread for disk I/O, decode, mip
    /// generation and upload; ``synchronousTextureLoadMilliseconds`` is their summed cost.
    public var synchronousTextureLoadCount: Int = 0
    /// Wall-clock milliseconds the encoding thread spent in this frame's
    /// ``synchronousTextureLoadCount`` loads. Measured around each load, so it includes disk I/O,
    /// decode, mip generation and upload; it is CPU time on the frame path, not GPU time.
    public var synchronousTextureLoadMilliseconds: Double = 0
    /// Bytes this frame uploaded for first use of static resources: the lengths of newly created
    /// immutable mesh vertex/index buffers (an unchanged allocation shared with an earlier generation
    /// is not counted) plus the allocated size, mip chain included, of each synchronously loaded
    /// texture. Upload traffic, not residency: compare ``meshBufferMemoryByteCount`` and
    /// ``textureResourceMemoryByteCount`` for what stays resident.
    public var framePathUploadByteCount: Int = 0
    /// Textures whose identity the renderer had loaded and then released earlier in this run (since
    /// creation or the last ``Renderer/clearResourceCache()``) and loaded again: content that left the
    /// scene, lost its cached copy, and paid the full decode again on return. Counts synchronous loads
    /// in this frame plus off-frame preparations (``Renderer/prepareResources(for:priority:)``)
    /// published since the previous frame, so moving a decode off the frame path does not hide it.
    /// The renderer remembers at least the 4,096 most recent releases per kind; a texture released
    /// longer ago reloads without being counted. Identities are remembered, never pixels.
    public var textureRedecodeCount: Int = 0
    /// Mesh generations uploaded again after the renderer pruned them earlier in this run because
    /// their mesh had left the submission, on the frame path or by an off-frame preparation published
    /// since the previous frame. A generation superseded by newer content of a mesh that is still in
    /// the scene is replaced, not released, and is not counted. The same bounded history as
    /// ``textureRedecodeCount`` applies.
    public var meshBufferReuploadCount: Int = 0

    // MARK: Off-frame resource preparation
    //
    // Default-zero counters for ``Renderer/prepareResources(for:priority:)`` and
    // ``Renderer/unpreparedResourcePolicy``. Publication counters cover the preparations whose GPU
    // upload completed and published since the previous frame's stats; they are attributed to the next
    // frame that runs, live or offscreen. None of this work is in the frame-path counters above.

    /// Static textures this frame bound as the material placeholder because they were not prepared
    /// and ``Renderer/unpreparedResourcePolicy`` is ``UnpreparedResourcePolicy/deferWithPlaceholder``
    /// (one per binding, so a texture used by several draws counts once per draw).
    public var deferredTextureCount: Int = 0
    /// Distinct mesh generations this frame skipped because they were not prepared under
    /// ``UnpreparedResourcePolicy/deferWithPlaceholder``.
    public var deferredMeshCount: Int = 0
    /// Textures off-frame preparation published to the cache since the previous frame.
    public var preparedTexturePublicationCount: Int = 0
    /// Mesh generations off-frame preparation published to the cache since the previous frame.
    public var preparedMeshPublicationCount: Int = 0
    /// Bytes off-frame preparation uploaded and published since the previous frame: each published
    /// texture's allocated size plus each published mesh's vertex and index buffer lengths.
    public var preparedUploadByteCount: Int = 0
    /// Completed off-frame uploads since the previous frame that were **not** published because their
    /// request had been cancelled or superseded meanwhile (the ABA guard working, not an error).
    public var preparedPublicationRejectedCount: Int = 0

    // MARK: Per-pass GPU timing (realtime raster)

    /// A backend's valid per-pass GPU breakdown, when available. Empty means unavailable, not zero
    /// GPU work. Metal currently returns `[]`, including when ``Renderer/collectsPassTimings`` is true:
    /// its former between-encoder timestamps could not attribute overlapping pass execution.
    /// Whole-frame ``gpuFrameTimeSeconds`` and the separately instrumented RT-shadow dispatch remain
    /// available. Never infer pass cost from a scaled partition of the whole command-buffer duration.
    public var passTimingsMilliseconds: [RendererPassTiming] = []

    /// Sum of the durable/cache and transient categories currently represented by this snapshot.
    /// This is partial accounting, not exact unique retained GPU allocation or process footprint.
    /// Categories may omit resources or overlap; do not add this value to device/process totals.
    public var totalResourceMemoryByteCount: Int {
        meshBufferMemoryByteCount + textureResourceMemoryByteCount + transientRenderMemoryByteCount
    }

    /// Creates a renderer stats snapshot.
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
        cpuMainPreparationTimeSeconds: Double = 0,
        cpuMainCompletionTimeSeconds: Double = 0,
        cpuWorkerDrawableWaitTimeSeconds: Double = 0,
        cpuWorkerEncodeTimeSeconds: Double = 0,
        cpuActiveFrameTimeSeconds: Double = 0,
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
        meshIndexUploadCount: Int = 0,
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
        pathTracerResolvedBackend: RayTracingBackend = .automatic,
        pathTracerWidth: Int = 0,
        pathTracerHeight: Int = 0,
        pathTracerSampleCount: Int = 0,
        pathTracerRequestedUpscaler: RendererUpscalerMode = .native,
        pathTracerAppliedUpscaler: RendererUpscalerMode = .native,
        pathTracerPresentationWidth: Int = 0,
        pathTracerPresentationHeight: Int = 0,
        pathTracerAccelerationBuildTimeSeconds: Double = 0,
        pathTracerAccelerationDidReuse: Bool = false,
        pathTracerAccelerationPrimitiveCount: Int = 0,
        pathTracerAccelerationInstanceCount: Int = 0,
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
        self.cpuMainPreparationTimeSeconds = cpuMainPreparationTimeSeconds
        self.cpuMainCompletionTimeSeconds = cpuMainCompletionTimeSeconds
        self.cpuWorkerDrawableWaitTimeSeconds = cpuWorkerDrawableWaitTimeSeconds
        self.cpuWorkerEncodeTimeSeconds = cpuWorkerEncodeTimeSeconds
        self.cpuActiveFrameTimeSeconds = cpuActiveFrameTimeSeconds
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
        self.meshIndexUploadCount = meshIndexUploadCount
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
        self.pathTracerResolvedBackend = pathTracerResolvedBackend
        self.pathTracerWidth = pathTracerWidth
        self.pathTracerHeight = pathTracerHeight
        self.pathTracerSampleCount = pathTracerSampleCount
        self.pathTracerRequestedUpscaler = pathTracerRequestedUpscaler
        self.pathTracerAppliedUpscaler = pathTracerAppliedUpscaler
        self.pathTracerPresentationWidth = pathTracerPresentationWidth
        self.pathTracerPresentationHeight = pathTracerPresentationHeight
        self.pathTracerAccelerationBuildTimeSeconds = pathTracerAccelerationBuildTimeSeconds
        self.pathTracerAccelerationDidReuse = pathTracerAccelerationDidReuse
        self.pathTracerAccelerationPrimitiveCount = pathTracerAccelerationPrimitiveCount
        self.pathTracerAccelerationInstanceCount = pathTracerAccelerationInstanceCount
        self.lightCount = lightCount
    }
}

/// Backend-neutral result of an offscreen still render. Pixels are tightly
/// packed RGBA8, row-major, top row first; hosts encode their own image format.
public struct RenderedImage: Sendable {
    /// Image width in pixels.
    public let width: Int
    /// Image height in pixels.
    public let height: Int
    /// Tightly packed RGBA8 pixels, row-major, top row first.
    public let rgba8Pixels: [UInt8]
    /// GPU wall time for this still render, in seconds, or `nil` when stats were not requested
    /// (``RenderImageOptions/collectStats`` was `false`) or the backend cannot measure it.
    ///
    /// When present this is `gpuEndTime - gpuStartTime` of the offscreen render command buffer,
    /// which covers the forward/content pass, optional raster post processing, and the supersample
    /// downsample — everything encoded on the GPU before readback. CPU-side texture readback is
    /// excluded, so this is directly comparable to the live path's ``RendererStats/gpuFrameTimeSeconds``.
    public let gpuTimeSeconds: Double?

    /// Creates a rendered-image value from tightly packed RGBA8 pixels.
    public init(width: Int, height: Int, rgba8Pixels: [UInt8], gpuTimeSeconds: Double? = nil) {
        self.width = width
        self.height = height
        self.rgba8Pixels = rgba8Pixels
        self.gpuTimeSeconds = gpuTimeSeconds
    }
}

/// Options for renderer-owned offscreen still rendering.
///
/// The legacy `renderImage(..., supersampleFactor:)` API forwards to this contract with
/// ``includesPostProcessing`` disabled, preserving historical offscreen output for thumbnails and
/// tests. Hosts that use still images for visual QA should opt into post processing so bloom, color
/// grading, and depth-based raster post effects match the live viewport more closely.
public struct RenderImageOptions: Sendable, Equatable {
    /// Supersampling factor for raster stills. Values are clamped by renderers, currently to `1...4`.
    public var supersampleFactor: Int
    /// Whether the still runs the shared beauty post stack before readback. On the raster path this is
    /// the live raster post pass; on the path-tracer path it is the **same** bloom +
    /// color-grade + vignette composite over the accumulated HDR frame (driven by the renderer's
    /// live `bloom`/`colorGrading`). Off by default — the default still is tone-map-only and
    /// byte-identical.
    public var includesPostProcessing: Bool
    /// Explicit future hook for renderer overlays. The current Metal raster still path does not draw
    /// viewport overlays because depth-tested overlay parity needs a downsampled-depth contract.
    public var includesViewportOverlays: Bool
    /// Whether raster stills honor transparent materials' ``ShaderMaterial/reducedResolution`` hints.
    /// When enabled, flagged shells render into their requested smaller target and composite back before
    /// post processing. Off by default to preserve the historical full-resolution still path.
    public var honorsReducedResolutionMaterials: Bool
    /// Optional tone-mapping override for this still render. `nil` uses the renderer's current
    /// ``Renderer/toneMappingMode``.
    public var toneMappingMode: RendererToneMappingMode?
    /// Whether the renderer should measure GPU wall time for this still render and report it via
    /// ``RenderedImage/gpuTimeSeconds``. Default off: leaving it disabled keeps behavior and output
    /// unchanged and reports `nil` stats. Backends that cannot measure GPU time report `nil` even when
    /// this is `true`.
    public var collectStats: Bool
    /// Optional exact shader-frame time for a raster offscreen render. `nil` uses the renderer's live
    /// accumulated clock. A finite override makes dynamic numeric/golden sequences deterministic without
    /// sleeping or mutating the live clock; path-traced stills currently ignore it.
    public var shaderTimeOverride: Float?
    /// Whether a raster still first finishes the light the renderer gathers over frames: the scene lightmap's bake
    /// and the probe volume's pending cycles. On by default, for a still a person asked for. A picture taken while
    /// editing (a document's thumbnail) turns it off and draws with what they hold, as the viewport does, without
    /// waiting for a bake.
    public var settlesGatheredLight: Bool

    /// Creates offscreen render options.
    public init(
        supersampleFactor: Int = 1,
        includesPostProcessing: Bool = false,
        includesViewportOverlays: Bool = false,
        honorsReducedResolutionMaterials: Bool = false,
        toneMappingMode: RendererToneMappingMode? = nil,
        collectStats: Bool = false,
        shaderTimeOverride: Float? = nil,
        settlesGatheredLight: Bool = true
    ) {
        self.supersampleFactor = max(1, min(supersampleFactor, 4))
        self.includesPostProcessing = includesPostProcessing
        self.includesViewportOverlays = includesViewportOverlays
        self.honorsReducedResolutionMaterials = honorsReducedResolutionMaterials
        self.toneMappingMode = toneMappingMode
        self.collectStats = collectStats
        self.shaderTimeOverride = shaderTimeOverride.flatMap { $0.isFinite ? $0 : nil }
        self.settlesGatheredLight = settlesGatheredLight
    }
}

/// Progress reported between path-tracer still samples by the progressive still API
/// (``Renderer/renderPathTracerImage(scene:camera:size:options:onSampleProgress:)``).
///
/// The renderer accumulates one sample per GPU command buffer and reports this value from the calling
/// (main) actor after each sample lands, so a host can drive a determinate progress bar (sample N of M)
/// and cancel between samples.
public struct PathTracerStillProgress: Equatable, Sendable {
    /// Accumulated samples so far. Inside a progress callback this is `>= 1` — the sample that just
    /// landed.
    public var sampleCount: Int
    /// Target sample count the budget converges to, for a determinate fraction. `nil` for
    /// ``RendererSamplingBudget/timeBudget(milliseconds:)``, which stops by wall-clock rather than a
    /// sample count, so hosts should show indeterminate progress in that case.
    public var targetSamples: Int?

    /// Creates a progress value.
    public init(sampleCount: Int, targetSamples: Int?) {
        self.sampleCount = sampleCount
        self.targetSamples = targetSamples
    }

    /// Completion fraction in `0...1` when a ``targetSamples`` is known, else `nil` (indeterminate).
    public var fraction: Double? {
        guard let targetSamples, targetSamples > 0 else { return nil }
        return min(1, max(0, Double(sampleCount) / Double(targetSamples)))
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
/// below, so a backend (or a test stub) only needs to provide the core lifecycle and frame entry
/// points. Native surface attachment and native-resource conveniences belong to backend-specific
/// protocols rather than this portable facade.
@MainActor
public protocol Renderer: AnyObject {
    /// Whether realtime raster rendering should draw meshes in wireframe.
    var isWireframeModeEnabled: Bool { get set }
    /// Current high-level renderer mode.
    var renderMode: RendererMode { get set }
    /// Backend preference for path-tracer output.
    var pathTracerBackend: RayTracingBackend { get set }
    /// Longest-side cap for interactive path-tracer output.
    var pathTracerMaximumDimension: Int { get set }
    /// MSAA sample count for the **realtime raster** viewport. Runtime-settable: assigning it clamps to
    /// the nearest device-supported value in `{1, 2, 4}` and reconfigures the MSAA pipelines/targets
    /// live (a resize-style reconfigure). The offscreen still (`renderImage`) path is unaffected — it is
    /// always single-sample + supersampled. `4` (the default where supported) matches historical output.
    /// A default (fixed `1`, no-op) is provided, so only backends with MSAA need to override.
    var rasterSampleCount: Int { get set }
    /// Anti-aliasing technique for the realtime raster viewport: `.msaa(n)` (default, the
    /// historical pipeline) or `.temporal` (TAA — single-sample + projection jitter + history
    /// resolve; replaces MSAA while on). Setting `.msaa(n)` also routes the sample count through
    /// ``rasterSampleCount``. The offscreen still path ignores both. A default (fixed `.msaa(1)`,
    /// no-op) is provided, so only backends with an anti-aliasing path need to override.
    var antiAliasing: RendererAntiAliasingSettings { get set }
    /// Raster global-illumination approximations (Raster GI lane): today screen-space diffuse GI
    /// (``RendererGlobalIlluminationSettings/screenSpaceGI``, default off; requires
    /// ``RendererAntiAliasingMode/temporal``). The offscreen still path ignores it. A default
    /// (all-off, no-op) is provided, so only backends with a raster GI path need to override.
    var globalIllumination: RendererGlobalIlluminationSettings { get set }
    /// Screen-space reflections for the realtime raster viewport (Raster GI lane R1), applied in the
    /// raster post pass. Default off; the offscreen still path ignores it. A default (all-off, no-op)
    /// is provided, so only backends with an SSR path need to override.
    var screenSpaceReflection: RendererScreenSpaceReflectionSettings { get set }
    /// Realtime-raster render scale in `0.5...1`. When `< 1` the opaque/forward and raster post passes
    /// render at `scale × native` and upscale to the drawable; editor chrome (grid/gizmo/selection/
    /// overlays/handles) still draws at full drawable resolution on top. `1` (default) is byte-identical
    /// to native rendering. The offscreen still path always renders full-resolution and ignores this.
    /// A default (fixed `1`, no-op) is provided, so only backends with a render-scale path need to override.
    var rasterResolutionScale: Float { get set }
    /// Quality settings for path-tracer output.
    var pathTracerSettings: RendererPathTracerSettings { get set }
    /// Current debug visualization mode.
    var debugViewMode: RendererDebugViewMode { get set }
    /// The selected quality tier, or `nil` for custom settings. Concrete renderers should apply
    /// the preset's complete ``RendererQualitySettings`` when this is assigned.
    var qualityPreset: RendererQualityPreset? { get set }
    /// Exposure value used by post processing/tone mapping.
    var exposure: Float { get set }
    /// Tone-mapping operator.
    var toneMappingMode: RendererToneMappingMode { get set }
    /// When the realtime raster path defers exposure + tone mapping to the post composite and runs the
    /// scene-colour pipeline in scene-referred HDR (see ``RendererHDROrderingMode``). Default
    /// ``RendererHDROrderingMode/temporalOnly`` keeps the historical display-referred pipeline for
    /// every non-TAA frame. A default (fixed `.temporalOnly`, no-op) is provided, so only backends
    /// with an HDR scene-colour path need to override.
    var hdrOrdering: RendererHDROrderingMode { get set }
    /// Dither the final write into an 8-bit render target with a static (non-temporal) ordered noise
    /// pattern of ±half a quantisation step.
    ///
    /// A smooth gradient (a specular lobe, a bloom halo, a sky ramp) quantised straight to 8 bit turns
    /// into visible flat plateaus separated by hard 1-LSB edges — concentric rings around a highlight,
    /// horizontal bands across a sky. Offsetting each pixel by a sub-step amount before the store
    /// breaks the plateaus into a fine interleaved pattern that reads as the underlying gradient.
    /// The pattern is deterministic (no frame index), so stills and repeated renders of the same frame
    /// are bit-identical. Default `false` is byte-identical to the undithered store. A default (fixed
    /// `false`, no-op) is provided, so only backends with a post/downsample stage need to override.
    var outputDithering: Bool { get set }
    /// Shadow-map settings.
    var shadowSettings: RendererShadowSettings { get set }
    /// Forces every shadow-casting light onto one shadow technique, ignoring each light's authored
    /// ``LightComponent/shadowTechnique``. `nil` (the default) honours the per-light choice and is
    /// byte-identical to the historical path.
    ///
    /// Shadow technique is authored per light, so an all-lights "ray-traced vs shadow maps"
    /// comparison would otherwise mean editing every light in the scene and undoing it afterwards.
    /// This is a **renderer-level, non-authored** override for that comparison: it is deliberately
    /// not part of ``RendererShadowSettings``, because that value is serialized into `.ascene` and a
    /// comparison toggle must never reach a document. Forcing ``LightShadowTechnique/rayTraced``
    /// still respects the renderer's ray-tracing support and per-frame RT-shadow budgets — a light
    /// that cannot get a ray-traced layer falls back to its shadow map exactly as an authored
    /// `.rayTraced` light does.
    ///
    /// A default (fixed `nil`, no-op) is provided, so only backends with more than one shadow
    /// technique need to override it.
    var shadowTechniqueOverride: LightShadowTechnique? { get set }
    /// Realtime raster specular anti-aliasing. Backends that do not shade raster specular can ignore it.
    var specularAntialiasing: RendererSpecularAntialiasingSettings { get set }
    /// Realtime raster foreground mesh layer settings.
    var foregroundLayer: RendererForegroundLayerSettings { get set }
    /// Planetary atmospheric scattering settings.
    var atmosphere: RendererAtmosphereSettings { get set }
    /// Light-source visual (disc + glare) for the primary directional light.
    var lightVisual: RendererLightVisualSettings { get set }
    /// Volumetric media settings.
    var volumetric: RendererVolumetricSettings { get set }
    /// Atmospheric distance fog settings.
    var fog: RendererFogSettings { get set }
    /// Live raster bloom settings.
    var bloom: RendererBloomSettings { get set }
    /// Final-image color grading and vignette settings.
    var colorGrading: RendererColorGradeSettings { get set }
    /// Live raster screen-space ambient occlusion settings.
    var ambientOcclusion: RendererAmbientOcclusionSettings { get set }
    /// Optional viewport grid overlay settings.
    var viewportGrid: RendererViewportGridSettings? { get set }
    /// Optional viewport overlay/chrome settings.
    var viewportOverlays: RendererViewportOverlaySettings? { get set }
    /// Optional manipulation-handle set drawn as screen-space editor chrome (see ``HandleSet``).
    var handles: HandleSet? { get set }
    /// Optional object outline settings.
    var objectOutlines: RendererObjectOutlineSettings? { get set }
    /// Optional object highlight settings (see ``RendererObjectHighlightSettings``).
    var objectHighlights: RendererObjectHighlightSettings? { get set }
    /// Active file-backed environment reference, if one was supplied through the portable API.
    var environmentReference: RendererEnvironmentReference? { get }
    /// Preparation state for environment IBL resources.
    var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState { get }
    /// Environment lighting intensity multiplier.
    var environmentIntensity: Float { get set }
    /// `true` while the renderer is preparing background resources whose completion should be
    /// picked up by another frame, even in on-demand hosts.
    var hasPendingRenderResources: Bool { get }
    /// `true` while the renderer still wants additional frames even though scene inputs are
    /// unchanged — e.g. a progressive path-traced image still accumulating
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
    /// Requests per-pass GPU timing when the backend can attribute it correctly. Default `false`.
    /// Metal currently reports no breakdown even when requested; timestamps between asynchronous
    /// encoders were not valid attribution. An empty ``RendererStats/passTimingsMilliseconds`` means
    /// unavailable. This compatibility setting does not enable sampling overhead on Metal.
    var collectsPassTimings: Bool { get set }
    /// The latest per-frame diagnostics (see ``RendererStats``).
    var stats: RendererStats { get }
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
    /// Reuse shadow maps across frames (static-shadow caching): a light's map while it and the shadow
    /// casters are unchanged, and a directional cascade's texels while the camera moves. A default
    /// (off, no-op) is provided.
    var cacheStaticShadows: Bool { get set }

    /// Updates render targets for a new drawable size (in pixels).
    func updateDrawableSize(to size: CGSize)
    /// Drops cached GPU resources (mesh buffers, textures); call when switching scenes.
    func clearResourceCache()
    /// Starts loading, decoding and uploading `request`'s resources away from the frame path and
    /// returns a ticket whose ``ResourcePreparationTicket/value`` returns once they are complete on
    /// the GPU and published to the renderer's cache. Attach the content
    /// after that, and its first frame does no load or upload work. Decode runs on bounded background
    /// work; uploads use their own command queue. A default (for renderers that load on first use)
    /// returns an already-prepared ticket.
    ///
    /// - Performance: Returns immediately; the calling actor only builds the ticket. Cheap to call for
    ///   resources that are already resident (they are pinned, not reloaded).
    func prepareResources(for request: ResourcePreparationRequest,
                          priority: ResourcePreparationPriority) -> ResourcePreparationTicket
    /// What a frame does with a static texture or mesh that is not prepared. Defaults to
    /// ``UnpreparedResourcePolicy/loadSynchronously`` (byte-identical to a renderer without preparation).
    var unpreparedResourcePolicy: UnpreparedResourcePolicy { get set }
    /// Releases everything the renderer holds for good — GPU resource caches, transient pass state, and
    /// any bound view — in preparation for the renderer being deallocated (document/window close). After
    /// this the renderer must not be used again. A default drops the resource caches; view-backed
    /// renderers override to also detach the view. Idempotent.
    func teardown()
    /// Loads or clears a file-backed environment through the active backend's asset boundary.
    func setEnvironment(_ reference: RendererEnvironmentReference?) throws
    /// Renders `scene` through its active camera into the attached view.
    func render(scene: Scene)
    /// Renders `scene`, overriding the camera with `cameraOverride` (e.g. the editor viewport camera).
    func render(scene: Scene, cameraOverride: Node?)
    /// Renders `scene` and invokes `completion` after the frame's renderer stats are ready, with
    /// what the call actually did (``RenderFrameOutcome``): hosts must not treat a `.coalesced` or
    /// `.skipped` tick as a presented frame (the viewport FPS readout counted coalesced ticks and
    /// showed the display-link rate instead of the real frame rate).
    ///
    /// Metal calls completion exactly once on the main actor after CPU bookkeeping and all frame
    /// GPU commands complete. Skipped calls may complete synchronously. Encoding stats can be
    /// available earlier with `gpuCompletionPending == true`; `.failed` never counts as presentation.
    /// With concurrent submissions, `stats` may already describe a newer pending frame.
    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping (RenderFrameOutcome) -> Void)

    /// Renders `scene` from `camera` to an offscreen RGBA8 image at `size`,
    /// supersampled by `supersampleFactor` and box-downsampled, with no editor
    /// chrome (grid/overlays/selection). Returns `nil` if the backend cannot
    /// produce the image. Does not require an attached view.
    ///
    /// - Performance: A supersampled still render — potentially expensive for large sizes or factors.
    ///   Call it off the live render path (e.g. for export/thumbnails), not every frame.
    /// The main actor is free while the GPU renders: live frames go on, and the scene and the renderer may
    /// change. The scene and the renderer's settings are read when the still encodes, which is before
    /// this call suspends unless another still of this renderer is under way; stills take turns. So change
    /// a setting for one still and put it back only after the call returns, on a renderer that presents
    /// no view meanwhile.
    ///
    /// - Note: `async` since the render-actor migration; migration: add `await` at the call site.
    func renderImage(scene: Scene, camera: Node, size: CGSize, supersampleFactor: Int) async -> RenderedImage?
    /// Renders `scene` from `camera` to an offscreen RGBA8 image with explicit still-render options.
    ///
    /// `RenderImageOptions.includesPostProcessing` opts into the shared post stack for visual QA/beauty
    /// parity: the raster path runs the live raster post pass, and the path-tracer still
    /// runs the **same** bloom + color-grade + vignette composite over its accumulated HDR frame instead
    /// of tone-mapping raw. The legacy `supersampleFactor` overload keeps the historical no-post output
    /// by default, so existing callers and goldens are byte-identical.
    ///
    /// - Note: `async` since the render-actor migration; migration: add `await` at the call site.
    func renderImage(scene: Scene, camera: Node, size: CGSize, options: RenderImageOptions) async -> RenderedImage?

    /// Renders a **progressive** path-traced still from `camera`, accumulating to the sampling budget
    /// one sample per GPU command buffer and reporting progress between samples so a host can show a
    /// determinate progress bar and cancel mid-render.
    ///
    /// This is the sliced/progressive analog of ``renderImage(scene:camera:size:options:)`` for
    /// ``RendererMode/pathTracer``. It produces byte-identical output to the one-shot `renderImage`
    /// call at the same budget/scene (same seeds, sample order, convergence clock, and
    /// hardware→compute fallback) — the only addition is the per-sample seam.
    ///
    /// - Parameters:
    ///   - options: still-render options. ``RenderImageOptions/supersampleFactor``,
    ///     ``RenderImageOptions/toneMappingMode``, and ``RenderImageOptions/includesPostProcessing``
    ///     (the shared bloom + color-grade + vignette beauty stack over the accumulated
    ///     HDR frame; off by default, so the still is byte-identical) apply to the path-tracer path;
    ///     overlays are raster-only. The sample budget/bounces come from the renderer's
    ///     ``Renderer/pathTracerSettings``.
    ///   - onSampleProgress: invoked on the calling (main) actor **after each sample lands**, with the
    ///     accumulated ``PathTracerStillProgress``. Return `true` to keep accumulating, or `false` to
    ///     cancel: cancellation stops before the next sample and returns the current-accumulation image
    ///     (a noisier but valid partial), or `nil` if not even one sample completed. Pass `nil` to run
    ///     to the budget without a callback (equivalent to `renderImage` for the PT path).
    /// - Returns: the accumulated image, or `nil` if the backend cannot produce one. For a non-path-
    ///   tracer ``Renderer/renderMode`` this falls back to ``renderImage(scene:camera:size:options:)``
    ///   and never invokes `onSampleProgress` (raster stills are a single submission).
    /// - Performance: potentially expensive (it runs to the sampling budget). UI hosts should prefer
    ///   ``beginPathTracerStillRender(scene:camera:size:options:)`` and drive the loop themselves with a
    ///   real suspension point between samples — do **not** pump the run loop from inside
    ///   `onSampleProgress` (nested pumping re-enters application lifecycle event handling).
    /// - Note: `async` since the render-actor migration (the still runs off the main thread);
    ///   `onSampleProgress` is invoked on the main actor between samples. Migration: add `await`.
    func renderPathTracerImage(
        scene: Scene,
        camera: Node,
        size: CGSize,
        options: RenderImageOptions,
        onSampleProgress: (@MainActor (PathTracerStillProgress) -> Bool)?
    ) async -> RenderedImage?

    /// Begins a **caller-driven** progressive path-tracer still and returns its handle, or `nil` when
    /// the renderer/backend cannot path-trace (or ``renderMode`` is not ``RendererMode/pathTracer``).
    ///
    /// This is the primary progressive form: the caller owns the loop, so a UI host can put a real
    /// suspension point (`await Task.yield()`) between samples instead of pumping the run loop from
    /// inside a callback — nested run-loop pumping re-enters application lifecycle event handling and
    /// is not safe in general. ``renderPathTracerImage(scene:camera:size:options:onSampleProgress:)``
    /// is a convenience wrapper over this handle for non-UI callers.
    ///
    /// The scene/camera state is snapshotted at `begin`; each ``PathTracerStillRender/accumulateSample()``
    /// submits one sample (one command buffer, one GPU wait) with semantics identical to the one-shot
    /// still (seeds, order, convergence clock, hardware→compute fallback, safety cap).
    /// - Note: `async` since the render-actor migration — the returned handle's accessors hop to the
    ///   engine's render actor. Migration: add `await`.
    func beginPathTracerStillRender(
        scene: Scene,
        camera: Node,
        size: CGSize,
        options: RenderImageOptions
    ) async -> PathTracerStillRender?
}

/// A progressive path-tracer still render in flight (see
/// ``Renderer/beginPathTracerStillRender(scene:camera:size:options:)``): the caller drives one GPU
/// sample per ``accumulateSample()`` and may read a valid (partial) image at any point — enabling
/// determinate progress, mid-render cancellation, and real `await` suspension points between samples.
/// - Note: The accessors are `async` because the backend path-tracer session is isolated to the
///   engine's render actor (off the main thread). Callers `await` each one; a natural suspension point
///   between samples (e.g. `await Task.yield()`) keeps the UI responsive during a long still. This is
///   the counterpart to `renderImage` becoming `async` in the render-actor migration.
public final class PathTracerStillRender: Sendable {
    private let wantsMore: @Sendable () async -> Bool
    private let progressProvider: @Sendable () async -> PathTracerStillProgress
    private let accumulate: @Sendable () async -> Bool
    private let imageMaker: @Sendable () async -> RenderedImage?
    private let failureProvider: @Sendable () async -> RenderFailure?

    /// Creates a handle from backend closures that hop to the render actor.
    public init(
        wantsMoreSamples: @escaping @Sendable () async -> Bool,
        progress: @escaping @Sendable () async -> PathTracerStillProgress,
        accumulateSample: @escaping @Sendable () async -> Bool,
        failure: @escaping @Sendable () async -> RenderFailure? = { nil },
        makeImage: @escaping @Sendable () async -> RenderedImage?
    ) {
        self.wantsMore = wantsMoreSamples
        self.progressProvider = progress
        self.accumulate = accumulateSample
        self.failureProvider = failure
        self.imageMaker = makeImage
    }

    /// Whether the sampling budget wants another sample (safety-capped).
    public var wantsMoreSamples: Bool { get async { await wantsMore() } }
    /// Progress after the most recent sample (`fraction` is `nil` for `.timeBudget` budgets).
    public var progress: PathTracerStillProgress { get async { await progressProvider() } }
    /// The terminal sample/readback/cancellation cause, or nil while the session remains valid.
    public var failure: RenderFailure? { get async { await failureProvider() } }
    /// Accumulates one sample. Returns false on failure or task cancellation. A failed Metal session
    /// is terminal: it cannot continue or return its potentially damaged accumulation.
    public func accumulateSample() async -> Bool { await accumulate() }
    /// Reads back the current accumulation: a valid partial before the budget completes, the final
    /// image after; nil before the first sample, after any failure, or on task cancellation.
    public func makeImage() async -> RenderedImage? { await imageMaker() }
}

public extension Renderer {
    /// Applies scene-authored look controls to renderer state before viewport/still rendering.
    ///
    /// `includesPostProcessing == false` applies the *neutral* look subset instead of the authored
    /// exposure/tone-map/bloom/grade: the live path's post composite is structural (it tonemaps the
    /// HDR scene color and cannot be skipped), so "post off" means "no look applied" — matching what
    /// a still without post opts out of. AO, volumetrics, fog, and shadow settings are scene
    /// lighting, not look, and always apply.
    ///
    /// The authored tone map is one look for both paths: it lands on ``toneMappingMode`` (raster) and
    /// on ``RendererPathTracerSettings/pathTracerDisplayTransform`` (path tracer), so a scene that
    /// asks for `none` is resolved linearly by both. Without this the path tracer kept its engine
    /// default (ACES) while the raster path honoured the scene, and the two renders of one scene
    /// differed by a filmic curve — read as "the path tracer is more saturated". Hosts that never
    /// apply scene settings keep the engine default, and a per-still override still wins.
    func applySceneRenderSettings(_ settings: SceneRenderSettings) {
        let sanitized = settings.sanitized()
        if sanitized.includesPostProcessing {
            exposure = sanitized.exposure
            toneMappingMode = sanitized.toneMappingMode
            bloom = sanitized.bloom
            colorGrading = sanitized.colorGrading
        } else {
            exposure = 0
            toneMappingMode = .none
            bloom = RendererBloomSettings(isEnabled: false)
            colorGrading = RendererColorGradeSettings(isEnabled: false)
        }
        pathTracerSettings.pathTracerDisplayTransform = toneMappingMode
        ambientOcclusion = sanitized.ambientOcclusion
        globalIllumination = sanitized.globalIllumination
        screenSpaceReflection = sanitized.screenSpaceReflection
        volumetric = sanitized.volumetric
        fog = sanitized.fog
        shadowSettings = sanitized.shadow
        // Only an authored value reaches the renderer: a scene that does not say leaves the host's
        // anti-aliasing alone, exactly as every archive written before the field existed did.
        if let antiAliasing = sanitized.antiAliasing {
            self.antiAliasing = antiAliasing
        }
    }

    /// Default teardown drops the GPU resource caches. View-backed renderers override to also detach the
    /// bound view and release transient pass state.
    func teardown() {
        clearResourceCache()
    }

    /// Default completion render path for synchronous renderers.
    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping (RenderFrameOutcome) -> Void) {
        render(scene: scene, cameraOverride: cameraOverride)
        completion(.presented)
    }

    /// Default offscreen image rendering is unsupported.
    func renderImage(scene: Scene, camera: Node, size: CGSize, supersampleFactor: Int) async -> RenderedImage? {
        await renderImage(
            scene: scene,
            camera: camera,
            size: size,
            options: RenderImageOptions(supersampleFactor: supersampleFactor)
        )
    }

    /// Default offscreen image rendering is unsupported.
    func renderImage(scene: Scene, camera: Node, size: CGSize, options: RenderImageOptions) async -> RenderedImage? {
        nil
    }

    /// Default progressive path-tracer still: no per-sample seam — render in one shot via
    /// ``renderImage(scene:camera:size:options:)``. Backends with a progressive path-tracer (e.g.
    /// ``MetalRenderer``) override this to accumulate per sample and invoke `onSampleProgress`.
    func renderPathTracerImage(
        scene: Scene,
        camera: Node,
        size: CGSize,
        options: RenderImageOptions,
        onSampleProgress: (@MainActor (PathTracerStillProgress) -> Bool)?
    ) async -> RenderedImage? {
        await renderImage(scene: scene, camera: camera, size: size, options: options)
    }

    /// Default: no progressive path-tracer still — backends without one return `nil` and callers fall
    /// back to the one-shot ``renderImage(scene:camera:size:options:)``.
    func beginPathTracerStillRender(
        scene: Scene,
        camera: Node,
        size: CGSize,
        options: RenderImageOptions
    ) async -> PathTracerStillRender? {
        nil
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
    /// Default renderer mode for simple/stub renderers.
    var renderMode: RendererMode {
        get { .realtime }
        set {}
    }

    /// Default path-tracing backend preference for simple/stub renderers.
    var pathTracerBackend: RayTracingBackend {
        get { .automatic }
        set {}
    }

    /// Default path-tracer size cap for simple/stub renderers.
    var pathTracerMaximumDimension: Int {
        get { 720 }
        set {}
    }

    /// Default: single-sample raster (no MSAA). Backends with an MSAA path override this with a stored
    /// property that clamps to the device-supported set and reconfigures pipelines/targets.
    var rasterSampleCount: Int {
        get { 1 }
        set {}
    }

    /// Default: single-sample, no temporal AA. Backends with an anti-aliasing path override this
    /// with a stored property that reconfigures the live pipeline.
    var antiAliasing: RendererAntiAliasingSettings {
        get { RendererAntiAliasingSettings(mode: .msaa(1)) }
        set {}
    }

    /// Default: no raster GI approximations. Backends with a raster GI path override this with a
    /// stored property.
    var globalIllumination: RendererGlobalIlluminationSettings {
        get { RendererGlobalIlluminationSettings() }
        set {}
    }

    /// Default: no screen-space reflections. Backends with an SSR path override this with a stored
    /// property.
    var screenSpaceReflection: RendererScreenSpaceReflectionSettings {
        get { RendererScreenSpaceReflectionSettings() }
        set {}
    }

    /// Default: full-resolution raster (no render scale). Backends with a render-scale path override
    /// this with a stored property clamped to `0.5...1`.
    var rasterResolutionScale: Float {
        get { 1 }
        set {}
    }

    /// Default path-tracer settings for simple/stub renderers.
    var pathTracerSettings: RendererPathTracerSettings {
        get { RendererPathTracerSettings() }
        set {}
    }

    /// Default debug view for simple/stub renderers.
    var debugViewMode: RendererDebugViewMode {
        get { .shaded }
        set {}
    }

    /// Default quality preset for simple/stub renderers.
    var qualityPreset: RendererQualityPreset? {
        get { nil }
        set {}
    }

    /// Default exposure for simple/stub renderers.
    var exposure: Float {
        get { 0 }
        set {}
    }

    /// Default tone mapper for simple/stub renderers.
    var toneMappingMode: RendererToneMappingMode {
        get { .none }
        set {}
    }

    /// Default: honour each light's authored shadow technique. Backends with more than one shadow
    /// technique override this with a stored property.
    var shadowTechniqueOverride: LightShadowTechnique? {
        get { nil }
        set {}
    }

    /// Default: HDR ordering only where the temporal pipeline requires it (the historical gate).
    /// Backends with an HDR scene-colour path override this with a stored property.
    var hdrOrdering: RendererHDROrderingMode {
        get { .temporalOnly }
        set {}
    }

    /// Default: no output dithering. Backends with a post/downsample stage override this with a
    /// stored property.
    var outputDithering: Bool {
        get { false }
        set {}
    }

    /// Default disabled shadow settings for simple/stub renderers.
    var shadowSettings: RendererShadowSettings {
        get { RendererShadowSettings(isEnabled: false) }
        set {}
    }

    /// Default specular anti-aliasing settings for simple/stub renderers.
    var specularAntialiasing: RendererSpecularAntialiasingSettings {
        get { RendererSpecularAntialiasingSettings() }
        set {}
    }

    /// Default foreground layer settings for simple/stub renderers.
    var foregroundLayer: RendererForegroundLayerSettings {
        get { RendererForegroundLayerSettings() }
        set {}
    }

    /// Default disabled atmosphere settings for simple/stub renderers.
    var atmosphere: RendererAtmosphereSettings {
        get { RendererAtmosphereSettings() }
        set {}
    }

    /// Default disabled light-visual settings for simple/stub renderers.
    var lightVisual: RendererLightVisualSettings {
        get { RendererLightVisualSettings() }
        set {}
    }

    /// Default disabled volumetric settings for simple/stub renderers.
    var volumetric: RendererVolumetricSettings {
        get { RendererVolumetricSettings() }
        set {}
    }

    /// Default disabled fog settings for simple/stub renderers.
    var fog: RendererFogSettings {
        get { RendererFogSettings() }
        set {}
    }

    /// Default bloom settings for simple/stub renderers.
    var bloom: RendererBloomSettings {
        get { RendererBloomSettings() }
        set {}
    }

    /// Default color-grading settings for simple/stub renderers.
    var colorGrading: RendererColorGradeSettings {
        get { RendererColorGradeSettings() }
        set {}
    }

    /// Default ambient-occlusion settings for simple/stub renderers.
    var ambientOcclusion: RendererAmbientOcclusionSettings {
        get { RendererAmbientOcclusionSettings() }
        set {}
    }

    /// Default viewport grid settings for simple/stub renderers.
    var viewportGrid: RendererViewportGridSettings? {
        get { nil }
        set {}
    }

    /// Default viewport overlay settings for simple/stub renderers.
    var viewportOverlays: RendererViewportOverlaySettings? {
        get { nil }
        set {}
    }

    /// Default manipulation-handle set for simple/stub renderers.
    var handles: HandleSet? {
        get { nil }
        set {}
    }

    /// Default object outline settings for simple/stub renderers.
    var objectOutlines: RendererObjectOutlineSettings? {
        get { nil }
        set {}
    }

    /// Default object highlight settings for simple/stub renderers.
    var objectHighlights: RendererObjectHighlightSettings? {
        get { nil }
        set {}
    }

    /// Default environment reference for simple/stub renderers.
    var environmentReference: RendererEnvironmentReference? { nil }

    /// Default environment IBL preparation state for simple/stub renderers.
    var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState {
        environmentReference == nil ? .none : .ready
    }

    /// Default environment lighting intensity for simple/stub renderers.
    var environmentIntensity: Float {
        get { 1 }
        set {}
    }

    /// Default pending-resource state for simple/stub renderers.
    var hasPendingRenderResources: Bool { false }

    /// Default continuous-rendering keepalive state for simple/stub renderers.
    var wantsContinuousRendering: Bool { false }

    /// Default detailed-stats toggle for simple/stub renderers.
    var collectsDetailedStats: Bool {
        get { false }
        set {}
    }

    /// Default per-pass GPU timing toggle for simple/stub renderers (off, no-op): backends without a
    /// counter-sampling path never populate ``RendererStats/passTimingsMilliseconds``.
    var collectsPassTimings: Bool {
        get { false }
        set {}
    }

    /// Default stats snapshot for simple/stub renderers.
    var stats: RendererStats { RendererStats() }

    /// Default resource cache clear is a no-op.
    func clearResourceCache() {}

    /// Default: nothing to prepare ahead; the renderer loads on first use, so the ticket is prepared.
    func prepareResources(for request: ResourcePreparationRequest,
                          priority: ResourcePreparationPriority) -> ResourcePreparationTicket {
        .alreadyPrepared(priority: priority)
    }

    /// ``prepareResources(for:priority:)`` at ``ResourcePreparationPriority/normal``.
    func prepareResources(for request: ResourcePreparationRequest) -> ResourcePreparationTicket {
        prepareResources(for: request, priority: .normal)
    }

    /// Default: renderers without off-frame preparation always load synchronously.
    var unpreparedResourcePolicy: UnpreparedResourcePolicy {
        get { .loadSynchronously }
        set {}
    }

    /// Default environment reference setter is a no-op for simple/stub renderers.
    func setEnvironment(_ reference: RendererEnvironmentReference?) throws {}

    /// Default camera-override render path falls back to the scene's active camera.
    func render(scene: Scene, cameraOverride: Node?) {
        render(scene: scene)
    }

    /// Applies a quality preset in full: both ``RendererShadowSettings`` and the path-tracer
    /// settings. This is the backend-neutral convenience for hosts that want one-call preset setup.
    func applyQualityPreset(_ preset: RendererQualityPreset) {
        let settings = preset.settings
        qualityPreset = preset
        shadowSettings = settings.shadowSettings
    }
}
