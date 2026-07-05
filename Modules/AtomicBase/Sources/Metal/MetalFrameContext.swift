import Metal

/// Frame-scoped mutable state that the realtime raster frame graph's pass closures share.
///
/// `MetalRenderer.renderFrame` builds one of these per live frame after planning and passes it
/// `inout` into the render-graph pass closures (shadows → forward → post → chrome). It gathers the
/// values those closures previously captured as ~20 ad-hoc locals: the graph-owned transient
/// textures resolved after compile, the forward bindings/uniforms the shadows node produces for the
/// colour nodes, and the running `pipelineFailure`/`frameStats` a pass may set. Grouping them here
/// removes the closure-capture wall and makes the later builder/pacer extraction
/// mechanical.
///
/// - Important: This is a `@MainActor`, single-frame value; it is not `Sendable` and must not
///   outlive the frame that built it. The worker path mutates it inside the synchronous encode
///   slice on the main-owned frame instance, exactly as the previous captured locals were mutated.
@MainActor
struct MetalFrameContext {
    // MARK: Frame result state

    /// The first pipeline/encoding failure a pass hit this frame, or `nil` while the frame is healthy.
    /// Pass closures short-circuit on a non-`nil` value; the finish path maps it onto the frame status.
    var pipelineFailure: RendererFrameStatus?

    // MARK: Forward bindings (produced by the shadows node, consumed by the colour nodes)

    /// Environment (IBL/sky) bindings for the forward + transparent + SSR + foreground nodes. Assigned
    /// by the shadows node — which the graph orders first — before any colour node runs.
    var forwardEnvironment: MetalForwardRenderPass.EnvironmentBindings!
    /// Shadow-map bindings + slice tables for the colour nodes. Assigned by the shadows node.
    var forwardShadows: MetalForwardRenderPass.ShadowBindings!
    /// Resolved forward render options for the colour nodes. Assigned by the shadows node.
    var forwardOptions: MetalForwardRenderPass.RenderOptions!
    /// Per-frame GPU uniforms (spot view-projections depend on shadow output). Assigned by the shadows
    /// node, then read — and locally mutated for a single encode — by the colour nodes.
    var frameUniforms: GPUFrameUniforms!

    // MARK: Graph-owned transient textures (resolved from the pool after compile)

    /// HDR scene-colour target the forward/transparent/SSR nodes write and post reads (`nil` when the
    /// frame writes the drawable directly without an HDR intermediate).
    var sceneColor: MTLTexture?
    /// Reduced-size drawable-format post output under raster render scale, upscaled to the drawable.
    var scaledPostOutput: MTLTexture?
    /// Shader-read copy of the scene colour for refraction sampling (refraction-split frames).
    var refraction: MTLTexture?
    /// Reduced-resolution transparent colour target, composited back into `sceneColor`.
    var reducedColor: MTLTexture?
    /// Reduced-resolution transparent depth target, sampled by the depth-aware composite.
    var reducedDepth: MTLTexture?
    /// Reduced-resolution volumetric scattering target, composited into `sceneColor`.
    var volumetricScatter: MTLTexture?
    /// Marched device depth for the volumetric depth-aware upsample.
    var volumetricDepth: MTLTexture?
    /// Reduced-resolution SSAO factor, upsampled by the post composite.
    var ambientOcclusion: MTLTexture?

    /// GPU-built per-tile light lists for the full-resolution grid, computed once in the forward node
    /// and reused by the transparent/foreground nodes. `nil` → CPU tiling.
    var lightTiles: MetalForwardRenderPass.ForwardLightTileBindings?
    /// Weighted-OIT accumulation/revealage targets bound by the transparent node and read by post.
    var oitTargets: MetalRasterPostProcessPass.WeightedOITTargets?
}
