import Foundation

/// Scene-authored final-image look controls.
///
/// These settings are intentionally separate from transient render-output choices such as still
/// resolution or path-tracer sample count. They describe how the scene wants to be viewed: exposure,
/// tone mapping, and the beauty post stack used by viewport-compatible still renders.
public struct SceneRenderSettings: Sendable, Equatable {
    /// Whether hosts should run the shared post stack for beauty/preview stills by default.
    public var includesPostProcessing: Bool
    /// Exposure value in EV. Clamped to a finite range so bad scene files cannot poison renderer state.
    public var exposure: Float
    /// Tone-mapping operator used by raster stills and as an explicit override for path-traced stills.
    public var toneMappingMode: RendererToneMappingMode
    /// Bloom parameters for bright emissive and HDR highlights.
    public var bloom: RendererBloomSettings
    /// Color grading and vignette controls.
    public var colorGrading: RendererColorGradeSettings
    /// Screen-space contact shadowing in the raster post stack.
    public var ambientOcclusion: RendererAmbientOcclusionSettings
    /// Raster global-illumination approximations authored for the scene — today screen-space diffuse
    /// GI. Default off, and screen-space GI additionally requires the temporal AA path at render
    /// time (a per-viewport display choice), so a scene that never authored it stays byte-identical.
    public var globalIllumination: RendererGlobalIlluminationSettings
    /// Screen-space reflections in the raster post stack. Default off, so scenes that never
    /// authored it stay byte-identical.
    public var screenSpaceReflection: RendererScreenSpaceReflectionSettings
    /// Participating media / volumetric scattering the scene's lighting was authored against
    /// (light shafts, haze). Default disabled — matching the renderer default, so scenes that never
    /// authored volumetrics stay byte-identical.
    public var volumetric: RendererVolumetricSettings
    /// Atmospheric distance fog. Default disabled.
    public var fog: RendererFogSettings
    /// Shadow-map quality/strength the scene's lighting was authored against (e.g. hard-light
    /// scenes want `strength` 1.0 instead of the preview-friendly 0.85 default). The renderer's
    /// init-time budgets (point/spot slice counts) are unaffected by applying these.
    public var shadow: RendererShadowSettings

    /// Creates sanitized scene render settings.
    public init(
        includesPostProcessing: Bool = true,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        bloom: RendererBloomSettings = RendererBloomSettings(),
        colorGrading: RendererColorGradeSettings = RendererColorGradeSettings(),
        ambientOcclusion: RendererAmbientOcclusionSettings = RendererAmbientOcclusionSettings(),
        globalIllumination: RendererGlobalIlluminationSettings = RendererGlobalIlluminationSettings(),
        screenSpaceReflection: RendererScreenSpaceReflectionSettings = RendererScreenSpaceReflectionSettings(),
        volumetric: RendererVolumetricSettings = RendererVolumetricSettings(),
        fog: RendererFogSettings = RendererFogSettings(),
        shadow: RendererShadowSettings = RendererShadowSettings()
    ) {
        self.includesPostProcessing = includesPostProcessing
        self.exposure = Self.sanitizedExposure(exposure)
        self.toneMappingMode = toneMappingMode
        self.bloom = bloom.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
        self.globalIllumination = globalIllumination.sanitized()
        self.screenSpaceReflection = screenSpaceReflection.sanitized()
        self.volumetric = volumetric
        self.fog = fog
        self.shadow = shadow
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> SceneRenderSettings {
        SceneRenderSettings(
            includesPostProcessing: includesPostProcessing,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            bloom: bloom,
            colorGrading: colorGrading,
            ambientOcclusion: ambientOcclusion,
            globalIllumination: globalIllumination,
            screenSpaceReflection: screenSpaceReflection,
            volumetric: volumetric,
            fog: fog,
            shadow: shadow
        )
    }

    private static func sanitizedExposure(_ value: Float) -> Float {
        guard value.isFinite else { return 0 }
        return max(-16, min(16, value))
    }
}

extension SceneRenderSettings: RenderSettingsProviding {
    public static let renderSettingsSchema = RenderSettingsSchema<Self>(
        title: "Render Settings",
        namespace: "scene.render",
        nodes: [
            .infer("includesPostProcessing", \.includesPostProcessing, title: "Post"),
            .infer("exposure", \.exposure, title: "Exposure", min: -16, max: 16, step: 0.05),
            .infer("toneMappingMode", \.toneMappingMode, title: "Tone Map"),
            .infer("bloom", \.bloom),
            .infer("colorGrading", \.colorGrading),
            .infer("ambientOcclusion", \.ambientOcclusion),
            .infer("globalIllumination", \.globalIllumination),
            .infer("screenSpaceReflection", \.screenSpaceReflection),
            .infer("volumetric", \.volumetric),
            .infer("fog", \.fog),
            .infer("shadow", \.shadow)
        ]
    )
}
