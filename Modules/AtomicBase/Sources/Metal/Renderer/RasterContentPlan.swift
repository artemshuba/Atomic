import Metal

/// Frozen content decisions shared by live graph and offscreen raster. GPU objects in environment
/// bindings are immutable readers for this frame; pass scratch storage lives in the injected bundle.
@MainActor
struct RasterContentPlan {
    let snapshot: RenderFrameSnapshot
    let shadowFrame: MetalShadowFrame
    let shadowStage: RasterShadowStagePlan
    let rayTracedShadows: RasterRTShadowPlan
    let environment: MetalForwardRenderPass.EnvironmentBindings
    let options: MetalForwardRenderPass.RenderOptions

    init(snapshot: RenderFrameSnapshot, shadowFrame: MetalShadowFrame,
         shadowStage: RasterShadowStagePlan, supportsRayTracing: Bool,
         environment: MetalForwardRenderPass.EnvironmentBindings) {
        self.snapshot = snapshot
        self.shadowFrame = shadowFrame
        self.shadowStage = shadowStage
        self.rayTracedShadows = .make(lights: snapshot.lights,
            settings: snapshot.settings.shadowSettings, supportsRayTracing: supportsRayTracing)
        self.environment = environment
        self.options = RasterPassBundle.forwardRenderOptions(from: snapshot.settings)
    }
}

/// Shadow assignment and policy are complete before encoding; only pass output textures/matrices vary.
struct RasterShadowStagePlan {
    let settings: RendererShadowSettings
    let pointLights: [MetalPointShadowPass.Light]
    let spotLights: [MetalSpotShadowPass.Light]
    let pointShadowSlices: [Int]
    let spotShadowSlices: [Int]
    let spotShadowNormalOffset: Float
    let spotShadowAreaRadii: SIMD4<Float>
    let needsShadowMeshes: Bool
    let cacheStaticShadows: Bool
    /// Whether the directional cascades keep the texels they drew on the previous frame
    /// (`DirectionalShadowCache`); the frame's shadow frame must then have been made with `wraps`.
    var reusesCascadeTexels = false
}
