import Foundation

/// Value-typed raster look / effect settings extracted from the `MetalRenderer` god-object.
///
/// Pure `Sendable` data with no behaviour of its own: the historical *assign-time sanitize* is
/// preserved by the sanitizing public forwarders on `MetalRenderer` (`renderer.fog`, `renderer.bloom`,
/// …), which keep the exact public API and internal read sites unchanged. Grouping these lets the
/// renderer treat its look state as one snapshotable value rather than a scatter of stored properties.
struct RendererLookSettings: Sendable {
    /// Atmospheric distance fog applied in the forward pass (also affects raster stills).
    var fog = RendererFogSettings()
    /// Participating media / volumetric light scattering.
    var volumetric = RendererVolumetricSettings()
    /// Planetary atmospheric scattering (Rayleigh/Mie).
    var atmosphere = RendererAtmosphereSettings()
    /// Light-source visual (disc + glare) for the primary directional light.
    var lightVisual = RendererLightVisualSettings()
    /// Live raster bloom controls.
    var bloom = RendererBloomSettings()
    /// Final-image color grading applied in the raster post pass.
    var colorGrading = RendererColorGradeSettings()
    /// Live raster screen-space ambient occlusion.
    var ambientOcclusion = RendererAmbientOcclusionSettings()
    /// Realtime raster specular anti-aliasing.
    var specularAntialiasing = RendererSpecularAntialiasingSettings()
}
