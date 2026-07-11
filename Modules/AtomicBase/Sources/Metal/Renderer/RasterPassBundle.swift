import Metal

/// The renderer-owned raster passes + caches the frame-graph assembler needs, bundled for injection
/// into ``MetalFrameGraphBuilder``.
///
/// This is the dependency-injection surface that lets the ~1225-line frame-graph node bodies move out
/// of `MetalRenderer` **without de-privatizing each collaborator**: the renderer builds this bundle
/// from its own private members (via the internal `rasterPasses` accessor) and hands it to the builder,
/// which reads the passes through the bundle instead of reaching back into private renderer state.
/// Optional members mirror the passes configured lazily (`nil` until `configure`).
@MainActor
struct RasterPassBundle {
    let forwardPass: MetalForwardRenderPass
    let hiZPyramidPass: MetalHiZPyramidPass
    let hiZVisibilityPass: MetalHiZVisibilityPass
    let hiZCullingCoordinator: MetalHiZCullingCoordinator
    let velocityPass: MetalVelocityPass
    let temporalAAPass: MetalTemporalAAPass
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
    let passTimingSampler: MetalPassTimingSampler?

    // Per-frame renderer state the node bodies read (bundled so the mover needs no `renderer.` prefix
    // on bare scalar/label-ambiguous uses; the renderer builds these from its own private members).
    let sampleCount: Int
    let useGPULightTiling: Bool
    let collectsPassTimings: Bool
    let configuration: RenderConfiguration
    let screenSpaceReflection: RendererScreenSpaceReflectionSettings
    let gpuPassTiming: MetalGPUPassTimingStore
    let forwardDepthOnlyPipeline: MTLRenderPipelineState?
}
