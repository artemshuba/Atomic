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

    /// Creates sanitized scene render settings.
    public init(
        includesPostProcessing: Bool = true,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        bloom: RendererBloomSettings = RendererBloomSettings(),
        colorGrading: RendererColorGradeSettings = RendererColorGradeSettings(),
        ambientOcclusion: RendererAmbientOcclusionSettings = RendererAmbientOcclusionSettings()
    ) {
        self.includesPostProcessing = includesPostProcessing
        self.exposure = Self.sanitizedExposure(exposure)
        self.toneMappingMode = toneMappingMode
        self.bloom = bloom.sanitized()
        self.colorGrading = colorGrading.sanitized()
        self.ambientOcclusion = ambientOcclusion.sanitized()
    }

    /// Returns a sanitized copy of these settings.
    public func sanitized() -> SceneRenderSettings {
        SceneRenderSettings(
            includesPostProcessing: includesPostProcessing,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            bloom: bloom,
            colorGrading: colorGrading,
            ambientOcclusion: ambientOcclusion
        )
    }

    private static func sanitizedExposure(_ value: Float) -> Float {
        guard value.isFinite else { return 0 }
        return max(-16, min(16, value))
    }
}

