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
    /// The anti-aliasing the scene was authored for, or `nil` when the scene does not say — the
    /// renderer then keeps whatever its host configured (every archive written before this field
    /// existed). Authored because a screen-space effect can depend on it: screen-space GI only runs
    /// under ``RendererAntiAliasingMode/temporal``, so a scene that turns SSGI on must be able to ask
    /// for the temporal path.
    public var antiAliasing: RendererAntiAliasingSettings?

    /// Creates sanitized scene render settings.
    ///
    /// Every nested settings group is sanitized here, not just the post-stack ones: the stored
    /// properties are `var`s, so a host that mutates one in place (the Inspector writes through the
    /// render-settings schema) can leave a value the group's own `init` would have rejected.
    /// ``Scene/renderSettings`` re-sanitizes on assignment, which is what makes that write path
    /// converge instead of drifting until the next `.ascene` load.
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
        shadow: RendererShadowSettings = RendererShadowSettings(),
        antiAliasing: RendererAntiAliasingSettings? = nil
    ) {
        self.includesPostProcessing = includesPostProcessing
        self.exposure = Self.sanitizedExposure(exposure)
        self.toneMappingMode = toneMappingMode
        self.bloom = bloom.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
        self.globalIllumination = globalIllumination.sanitized()
        self.screenSpaceReflection = screenSpaceReflection.sanitized()
        self.volumetric = volumetric.sanitized()
        self.fog = fog.sanitized()
        self.shadow = shadow.sanitized()
        self.antiAliasing = antiAliasing?.sanitized()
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
            shadow: shadow,
            antiAliasing: antiAliasing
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
            .infer("shadow", \.shadow),
            .setting(RenderSettingDescriptor(
                metadata: RenderSettingMetadata(
                    id: "antiAliasing",
                    title: "Anti-Aliasing",
                    help: "The anti-aliasing the scene is authored for. Screen-space GI needs Temporal. Renderer Default is the engine default, or the host's own choice when it set one."
                ),
                isVisible: { _ in true },
                control: .choice(RenderSettingChoiceValue(
                    options: SceneAntiAliasingChoice.allCases.enumerated().map {
                        RenderSettingChoiceOption(id: $0.offset, title: $0.element.renderSettingTitle)
                    },
                    selectedIndex: { root in
                        SceneAntiAliasingChoice.allCases.firstIndex(of: SceneAntiAliasingChoice(root.antiAliasing)) ?? 0
                    },
                    setSelectedIndex: { root, index in
                        guard SceneAntiAliasingChoice.allCases.indices.contains(index) else { return }
                        root.antiAliasing = SceneAntiAliasingChoice.allCases[index].settings(keeping: root.antiAliasing)
                    }
                ))
            ))
        ]
    )
}

/// The Inspector's view of ``SceneRenderSettings/antiAliasing``: the optional collapsed to the
/// choices a scene can author, plus "Renderer Default" for `nil`.
public enum SceneAntiAliasingChoice: String, CaseIterable, Equatable, Sendable, RenderSettingChoice {
    case rendererDefault
    case off
    case msaa2
    case msaa4
    case temporal

    public init(_ settings: RendererAntiAliasingSettings?) {
        guard let settings else { self = .rendererDefault; return }
        switch settings.mode {
        case .msaa(let samples):
            self = samples <= 1 ? .off : (samples == 2 ? .msaa2 : .msaa4)
        case .temporal:
            self = .temporal
        }
    }

    /// The settings this choice authors, keeping the temporal tuning of `current` when there is one.
    public func settings(keeping current: RendererAntiAliasingSettings?) -> RendererAntiAliasingSettings? {
        let base = current ?? RendererAntiAliasingSettings()
        switch self {
        case .rendererDefault: return nil
        case .off: return RendererAntiAliasingSettings(mode: .msaa(1), temporalFeedback: base.temporalFeedback, temporalCameraTeleportDistance: base.temporalCameraTeleportDistance)
        case .msaa2: return RendererAntiAliasingSettings(mode: .msaa(2), temporalFeedback: base.temporalFeedback, temporalCameraTeleportDistance: base.temporalCameraTeleportDistance)
        case .msaa4: return RendererAntiAliasingSettings(mode: .msaa(4), temporalFeedback: base.temporalFeedback, temporalCameraTeleportDistance: base.temporalCameraTeleportDistance)
        case .temporal: return RendererAntiAliasingSettings(mode: .temporal, temporalFeedback: base.temporalFeedback, temporalCameraTeleportDistance: base.temporalCameraTeleportDistance)
        }
    }

    public var renderSettingTitle: String {
        switch self {
        case .rendererDefault:
            // Names what "default" resolves to, so the card never hides what renders.
            switch RendererAntiAliasingSettings().mode {
            case .msaa(let samples): return samples > 1 ? "Renderer Default (MSAA \(samples)×)" : "Renderer Default (Off)"
            case .temporal: return "Renderer Default (Temporal)"
            }
        case .off: return "Off"
        case .msaa2: return "MSAA 2×"
        case .msaa4: return "MSAA 4×"
        case .temporal: return "Temporal"
        }
    }
}
