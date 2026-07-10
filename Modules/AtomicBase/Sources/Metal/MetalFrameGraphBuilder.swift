import Metal
import simd

/// Compiles the realtime-raster colour pipeline into an executable `RenderGraph` for one live frame.
///
/// This is the R-plan step-3 extraction of the former inline render-graph "closure wall" from
/// `MetalRenderer.renderFrame`. It takes the per-frame planning inputs the renderer prepared
/// (``FrameGraphInputs``) plus the shared per-frame ``MetalFrameContext``, declares the colour
/// pipeline's transients, adds each render-graph node through a named method (`addShadowsPass`,
/// `addForwardPass`, `addHiZPasses`, `addVolumetricsPasses`, `addTransparentPass`,
/// `addReducedResolutionPasses`, `addAmbientOcclusionPass`, `addPostPasses`, `addForegroundPass`,
/// `addChromePasses`), compiles the graph, and resolves the pool-allocated transients back into the
/// context. The result — ``CompiledFrameGraph`` — hands the caller (``MetalFramePacer``) an
/// `execute` closure plus the completion-handler wiring for GPU pass timing.
///
/// This move is behaviour-preserving: every node body is byte-for-byte the code that ran inline, and
/// the graph's declared read/write edges (hence the compiled pass order) are unchanged. The one
/// structural change the extraction enables is that the drawable-writing nodes read
/// ``MetalFrameContext/drawableTexture`` instead of capturing a drawable directly, so the builder is
/// drawable-agnostic and the pacer alone owns drawable acquisition (late-acquisition support).
///
/// - Important: `@MainActor`, single-frame. The builder captures live renderer/pass state through an
///   `unowned` renderer reference; it must not outlive `renderFrame`. `build(context:)` mutates the
///   `inout` context in place, exactly as the former inline closures mutated their captured locals.
@MainActor
struct MetalFrameGraphBuilder {
    /// Per-frame planning inputs the renderer prepares before graph construction.
    ///
    /// These are the locals the former inline closure wall captured: the frozen frame snapshot, the
    /// worker frame plan booleans, the resolved MSAA/render-scale sizes and depth targets, and the
    /// shadow-stage plan. Bundling them keeps the builder's `build` free of renderer plumbing.
    struct FrameGraphInputs {
        let commandBuffer: MTLCommandBuffer
        let renderPassDescriptor: MTLRenderPassDescriptor
        let rasterFrameSnapshot: RenderFrameSnapshot
        let submission: SceneRenderSubmission
        let shadowFrame: MetalShadowFrame
        let shadowStage: MetalRenderer.ShadowStagePlan
        let viewProjectionMatrix: Matrix4x4
        let vp: simd_float4x4
        let cameraPosition: Vector3
        let frameSlot: Int
        let drawableSize: CGSize

        // Plan flags / capabilities
        let sceneColorActive: Bool
        let usesRefractionSplit: Bool
        let usesWeightedOIT: Bool
        let useMSAA: Bool
        let sampleCount: Int
        let runsHiZPyramid: Bool
        let runsHiZVisibility: Bool

        // Hi-Z decision
        let hiZCullingSignature: MetalHiZVisibilityCullingSignature?
        let hiZCulledObjectIDs: Set<UInt64>?
        let hiZDepthSource: MTLTexture?

        // Render-scale / sizing
        let usesRasterRenderScale: Bool
        let renderWidth: Int
        let renderHeight: Int
        let renderViewportSize: CGSize
        let chromeDepthTexture: MTLTexture?
        let postForwardDepth: MTLTexture?
        let forwardPipeline: MTLRenderPipelineState

        // TAA
        /// Whether this frame runs the velocity + TAA resolve nodes. Implies `useMSAA == false`
        /// and `sceneColorActive == true` (TAA replaces MSAA and resolves the scene-color
        /// intermediate). `viewProjectionMatrix`/`vp` carry the *jittered* projection when active.
        let taaActive: Bool
        /// History blend factor (``RendererAntiAliasingSettings/temporalFeedback``).
        let taaFeedback: Float
        /// Temporal dither frame shared by every screen-space dither that TAA history should
        /// average out (GTAO's `aoTechniqueParams.w`, the volumetric march's animated gradient
        /// noise): the TAA frame index (wrapped) while TAA is active, 0 otherwise — without
        /// history an animated pattern would just shimmer, so TAA-off keeps the deterministic one.
        let temporalDitherFrame: Float
        /// The frame's unjittered view-projection — the velocity pass reprojects with it so
        /// motion vectors stay jitter-free (PT/MetalFX convention).
        let unjitteredViewProjectionMatrix: Matrix4x4

        // HDR ordering
        /// Whether this frame runs the scene-color pipeline in scene-referred HDR: the scene-color
        /// (and refraction) transients use ``MetalRenderer/hdrSceneColorFormat``, the forward/sky/
        /// particle writers defer exposure + tone mapping (`viewTransformOptions` frame-uniform
        /// flag), weighted OIT composes into the HDR scene color before the TAA resolve, and the
        /// post composite applies the view transform at the end. `forwardPipeline` then carries the
        /// format-matched HDR variant. Implies `taaActive` today (SSGI joins later); `false` keeps
        /// the display-referred pipeline byte-identical.
        let hdrOrderingActive: Bool
        /// Whether this frame runs the screen-space GI chain: the `ssgi` graph node
        /// gathers from the TAA-resolved HDR scene color after the `taa` node, and the forward
        /// pass injects *last* frame's accumulated output (texture 24 + `ssgiOptions`). Implies
        /// `taaActive && hdrOrderingActive`; `false` adds no passes/bindings — byte-identical.
        let ssgiActive: Bool
    }

    /// The compiled, ready-to-execute frame graph plus its execution wiring.
    struct CompiledFrameGraph {
        let graph: RenderGraph
        let plan: RenderGraph.CompiledPlan
        /// Runs the graph (with optional per-pass GPU timing sampling). Call after the pacer has bound
        /// ``MetalFrameContext/drawableTexture`` and uploaded any pending mesh buffers.
        let execute: () -> Void
    }

    unowned let renderer: MetalRenderer
    let inputs: FrameGraphInputs

    // MARK: Build

    /// Constructs and compiles the frame graph, resolving transients into `context`.
    ///
    /// Returns `nil` if the transient pool cannot satisfy the compiled plan or the graph fails to
    /// compile; in that case `statsBox.stats.frameStatus` / `context.pipelineFailure` carries the reason.
    func build(context: MetalFrameContext, statsBox: MetalFrameStatsBox) -> CompiledFrameGraph? {
        renderer.assembleFrameGraph(inputs: inputs, context: context, statsBox: statsBox)
    }
}
