import MetalKit
import simd

extension MetalRenderer {
    /// Rewrites every shadow-casting light's technique to ``shadowTechniqueOverride``, if one is set.
    ///
    /// Called once per collected raster submission, before any consumer inspects `shadowTechnique`.
    /// With no override (the default) this returns without touching the submission, so the array is
    /// never copied and the frame stays byte-identical. Non-casting lights are left alone: forcing a
    /// technique onto a light that casts no shadow would not change the image but would make the
    /// RT-shadow budget count lights that never trace.
    func applyShadowTechniqueOverride(to submission: inout SceneRenderSubmission) {
        guard let shadowTechniqueOverride else { return }
        for index in submission.lights.indices
        where submission.lights[index].castsShadows
            && submission.lights[index].shadowTechnique != shadowTechniqueOverride {
            submission.lights[index].shadowTechnique = shadowTechniqueOverride
        }
    }

    /// Whether the surface atlas traces the sky (`RendererInteriorDaylightSettings.tracesSkyOnSurfaces`): it needs
    /// the ray-traced scene even with no ray-traced light.
    var tracesSkyOnSurfaces: Bool {
        shadowSettings.isEnabled && shadowSettings.allowsRayTracedShadows
            && shadowSettings.cachesRayTracedShadowsOnSurfaces && shadowSettings.interiorDaylight.tracesSkyOnSurfaces
            && device.supportsRaytracing
    }

    /// Whether the surface atlas needs more frames: it is being prepared or traced, or its layers are easing in.
    var isSurfaceShadowAtlasChanging: Bool {
        stats.surfaceShadowBakePending || stats.surfaceShadowMapWeight > 0
            || (stats.surfaceSkyWeight > 0 && stats.surfaceSkyWeight < 1) || stats.oldRoomLightShare > 0
    }

    /// Seconds between the refreshes the view draws at, or a 120 Hz display's without a view.
    var displayInterval: CFTimeInterval {
        let fallbackRate = 120
        let rate = view?.preferredFramesPerSecond ?? fallbackRate
        return 1 / Double(rate > 0 ? rate : fallbackRate)
    }

    func planRayTracedShadows(lights: [RenderLight], settings: RendererShadowSettings) -> RasterRTShadowPlan {
        RasterRTShadowPlan.make(lights: lights, settings: settings, supportsRayTracing: device.supportsRaytracing)
    }
}
