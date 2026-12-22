import Metal

/// Explicit pass/cache owners captured before graph assembly. References are CPU-exclusive to
/// the render worker, not independently thread-safe; scalar configuration is a per-frame frozen value.
@MainActor
struct RasterPassBundle {
    let shadowPass: MetalShadowPass
    let pointShadowPass: MetalPointShadowPass
    let spotShadowPass: MetalSpotShadowPass
    let skyOcclusionPass: MetalSkyOcclusionPass
    let probeVolumePass: MetalProbeVolumePass
    let lightmapPass: MetalLightmapPass
    let selectionOutlinePass: MetalSelectionOutlinePass
    let selectionWirePass: MetalSelectionWirePass
    let viewportOverlayPass: MetalViewportOverlayPass
    let screenSpaceReflectionPass: MetalScreenSpaceReflectionPass
    let pathTracerCoordinator: MetalPathTracerCoordinator
    let rtShadowPass: MetalRTShadowPass?
    let forwardPass: MetalForwardRenderPass
    let hiZPyramidPass: MetalHiZPyramidPass
    let hiZVisibilityPass: MetalHiZVisibilityPass
    let hiZCullingCoordinator: MetalHiZCullingCoordinator
    let velocityPass: MetalVelocityPass
    let temporalAAPass: MetalTemporalAAPass
    let rasterTemporalUpscaler: MetalRasterTemporalUpscaler
    let ssgiPass: MetalScreenSpaceGIPass
    let ambientOcclusionPass: MetalAmbientOcclusionPass?
    let volumetricPass: MetalVolumetricPass?
    let reducedResolutionCompositePass: MetalReducedResolutionCompositePass?
    let rasterPostProcessPass: MetalRasterPostProcessPass
    let particlePass: MetalParticlePass
    let environmentCoordinator: MetalEnvironmentCoordinator
    let rasterTargets: RasterTargetSet
    let resourceCache: MetalResourceCache
    let graphTransientPool: MetalTransientTexturePool

    // Frozen configuration; no callback can re-read mutable host state.
    let sampleCount: Int
    let useGPULightTiling: Bool
    let configuration: RenderConfiguration
    let screenSpaceReflection: RendererScreenSpaceReflectionSettings
    let forwardDepthOnlyPipeline: MTLRenderPipelineState?
    /// Alpha-tested companion to ``forwardDepthOnlyPipeline``: masked casters draw through it so the
    /// prepass does not write depth across their holes.
    let forwardDepthOnlyCutoutPipeline: MTLRenderPipelineState?
}
