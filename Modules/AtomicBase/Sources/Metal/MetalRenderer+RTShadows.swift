import Metal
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

    func planRayTracedShadows(lights: [RenderLight], settings: RendererShadowSettings) -> RasterRTShadowPlan {
        RasterRTShadowPlan.make(lights: lights, settings: settings, supportsRayTracing: device.supportsRaytracing)
    }
}
