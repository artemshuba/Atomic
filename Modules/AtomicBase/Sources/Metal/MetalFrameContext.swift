import Metal

/// Heap box for the per-frame ``RendererStats`` the graph pass closures accumulate.
///
/// The realtime frame graph's pass closures mutate the frame's stats (draw counts, per-stage flags,
/// timings). Before the graph builder was extracted, those closures lived inside `renderFrame` and shared
/// the function-local `var frameStats` via Swift's escaping-var capture. Now that graph assembly moved
/// into ``MetalFrameGraphBuilder`` and submission into ``MetalFramePacer`` — separate types whose
/// closures cannot capture a caller's `inout` — the mutable stats live in this reference box, shared by
/// the renderer (which seeds and finalizes it), the builder's node closures (which accumulate into it),
/// and the pacer (which reads its `frameStatus` when deciding present/commit).
///
/// - Important: `@MainActor`; single-frame. The box is written on the main actor before submission and,
///   for async frames, on the worker during encoding — never concurrently (the worker runs strictly
///   after the main-actor build returns, and the completion hop reads it back on main).
@MainActor
final class MetalFrameStatsBox {
    var stats: RendererStats

    init(_ stats: RendererStats) {
        self.stats = stats
    }
}

/// Frame-scoped mutable state that the realtime raster frame graph's pass closures share.
///
/// `MetalRenderer.renderFrame` builds one of these per live frame after planning and passes it
/// into the render-graph pass closures (shadows → forward → post → chrome). It gathers the values
/// those closures previously captured as ~20 ad-hoc locals: the graph-owned transient textures
/// resolved after compile, the forward bindings/uniforms the shadows node produces for the colour
/// nodes, the late-bound drawable, and the running `pipelineFailure` a pass may set. Grouping them
/// here removes the closure-capture wall.
///
/// It is a **reference type**: the graph pass closures that mutate it live in
/// ``MetalFrameGraphBuilder``'s node methods, which are escaping and so cannot capture a caller's
/// `inout` value — a shared class instance gives every node the same mutable frame state, and the
/// pacer binds ``drawableTexture`` on it just before execution.
///
/// - Important: This is a `@MainActor`, single-frame object; it is not `Sendable` and must not
///   outlive the frame that built it. The worker path mutates it inside the synchronous encode
///   slice on the main-owned frame instance, exactly as the previous captured locals were mutated.
@MainActor
final class MetalFrameContext {
    /// Optional completion-fenced GPU tile readback, owned by this submission only.
    var lightTilingObservation: MetalLightTilingObservation?

    // MARK: Frame result state

    /// The first pipeline/encoding failure a pass hit this frame, or `nil` while the frame is healthy.
    /// Pass closures short-circuit on a non-`nil` value; the finish path maps it onto the frame status.
    var pipelineFailure: RendererFrameStatus? = nil

    // MARK: Late-bound drawable

    /// The presentable colour texture the drawable-writing graph nodes (post/upscale/foreground/chrome)
    /// render into, plus the drawable to present. Bound by ``MetalFramePacer`` immediately before the
    /// graph executes — late enough that the drawable is acquired only once every earlier stage
    /// (collect/snapshot/prepare/plan/build) has succeeded, per Apple's late-acquisition guidance.
    /// The graph nodes read `drawableTexture` instead of capturing a drawable, so the
    /// builder is drawable-agnostic and the pacer alone owns acquisition. Both are `nil` until the pacer
    /// binds them; a node that runs before binding is a programmer error.
    var drawableTexture: MTLTexture? = nil

    // MARK: Forward bindings (produced by the shadows node, consumed by the colour nodes)

    /// Environment (IBL/sky) bindings for the forward + transparent + SSR + foreground nodes. Assigned
    /// by the shadows node — which the graph orders first — before any colour node runs.
    var forwardEnvironment: MetalForwardRenderPass.EnvironmentBindings! = nil
    /// Shadow-map bindings + slice tables for the colour nodes. Assigned by the shadows node.
    var forwardShadows: MetalForwardRenderPass.ShadowBindings! = nil
    /// Resolved forward render options for the colour nodes. Assigned by the shadows node.
    var forwardOptions: MetalForwardRenderPass.RenderOptions! = nil
    /// Per-frame GPU uniforms (spot view-projections depend on shadow output). Assigned by the shadows
    /// node, then read — and locally mutated for a single encode — by the colour nodes.
    var frameUniforms: GPUFrameUniforms! = nil

    // MARK: Graph-owned transient textures (resolved from the pool after compile)

    /// HDR scene-colour target the forward/transparent/SSR nodes write and post reads (`nil` when the
    /// frame writes the drawable directly without an HDR intermediate).
    var sceneColor: MTLTexture? = nil
    /// The scene color as drawn, before the temporal resolve took its place in ``sceneColor``: what a temporal upscale
    /// is made of. `nil` in every other frame.
    var unresolvedSceneColor: MTLTexture? = nil
    /// The post output that is upscaled to the drawable: reduced under raster render scale, in the drawable's format, or
    /// in linear half floats for a temporal upscale, which full resolution has too.
    var scaledPostOutput: MTLTexture? = nil
    /// Shader-read copy of the scene colour for refraction sampling (refraction-split frames).
    var refraction: MTLTexture? = nil
    /// Reduced-resolution transparent colour target, composited back into `sceneColor`.
    var reducedColor: MTLTexture? = nil
    /// Reduced-resolution transparent depth target, sampled by the depth-aware composite.
    var reducedDepth: MTLTexture? = nil
    /// Reduced-resolution volumetric scattering target, composited into `sceneColor`.
    var volumetricScatter: MTLTexture? = nil
    /// Marched device depth for the volumetric depth-aware upsample.
    var volumetricDepth: MTLTexture? = nil
    /// Dedicated AO factor (reduced-resolution estimate and/or denoise input), read by the post
    /// composite unless a denoised copy exists.
    var ambientOcclusion: MTLTexture? = nil
    /// Temporally accumulated AO factor (TAA frames); feeds the denoise/composite instead of the
    /// raw estimate so the animated dither converges on the scalar signal.
    var ambientOcclusionTemporal: MTLTexture? = nil
    /// Depth-aware-blurred AO factor (`denoiseStrength > 0`); the composite prefers it over the
    /// raw estimate.
    var ambientOcclusionDenoised: MTLTexture? = nil
    /// Ray-traced-shadow plan for this frame (which lights trace + mask-layer assignment), built by
    /// the shadows node and consumed by the `rtShadows` node. Inactive → the frame keeps shadow maps.
    var rtShadowPlan: RasterRTShadowPlan = .inactive

    /// GPU-built per-tile light lists for the full-resolution grid, computed once in the forward node
    /// and reused by the transparent/foreground nodes. `nil` → CPU tiling.
    var lightTiles: MetalForwardRenderPass.ForwardLightTileBindings? = nil
    /// Weighted-OIT accumulation/revealage targets bound by the transparent node and read by post.
    var oitTargets: MetalRasterPostProcessPass.WeightedOITTargets? = nil
    /// HDR ordering: `true` once the `oitCompose` node folded the weighted-OIT layer into the
    /// HDR scene color (before the TAA resolve); the post composite then skips its own OIT compose
    /// so the transparent layer is not applied twice. Stays `false` on the display-referred path
    /// and when the compose pass could not encode (post then composes OIT classically).
    var oitComposedIntoScene = false
}
