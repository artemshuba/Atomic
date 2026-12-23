import Metal
import simd

/// Builds a single-frame raster graph from frozen planning values and explicitly owned services.
/// Node closures retain no mutable renderer or authoring submission. The render worker provides exclusive CPU
/// encoding; the pacer owns late drawable binding and the completion policy publishes GPU results.
@MainActor
struct MetalFrameGraphBuilder {
    /// Per-frame planning inputs the renderer prepares before graph construction.
    ///
    /// These are the locals the former inline closure wall captured: the frozen frame snapshot, the
    /// worker frame plan booleans, the resolved MSAA/render-scale sizes and depth targets, and the
    /// shadow-stage plan. Bundling them keeps the builder's `build` free of renderer plumbing.
    /// What a temporal upscale takes besides the frame's own textures.
    struct TemporalUpscale {
        /// How far the projection moved the picture, pixels.
        let jitter: SIMD2<Float>
        /// The size the view is drawn at while it rests, pixels.
        let restingWidth: Int
        let restingHeight: Int
    }

    struct FrameGraphInputs {
        let incrementalShadows: Bool
        /// Seconds between the display's refreshes, which the surface atlas's traces keep a frame within.
        let displayInterval: CFTimeInterval
        /// Whether the camera moves (``CameraMotion``).
        let isCameraMoving: Bool
        let commandBuffer: MTLCommandBuffer
        let renderPassDescriptor: MTLRenderPassDescriptor
        let content: RasterContentPlan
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
        /// The frame's resolution over that of the same view at rest: below 1 while a busy view moves
        /// (``MetalRenderer/adaptsRasterResolution``).
        let restingResolutionShare: Float
        let chromeDepthTexture: MTLTexture?
        let postForwardDepth: MTLTexture?
        let forwardPipeline: MTLRenderPipelineState

        // TAA
        /// Whether this frame runs the velocity + TAA resolve nodes. Implies `useMSAA == false`
        /// and `sceneColorActive == true` (TAA replaces MSAA and resolves the scene-color
        /// intermediate). `viewProjectionMatrix`/`vp` carry the *jittered* projection when active.
        let taaActive: Bool
        /// Set in a frame MetalFX rebuilds at full size (``MetalRasterTemporalUpscaler``).
        let temporalUpscale: TemporalUpscale?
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
        /// Whether the post composite dithers its final store by ±half a quantisation step
        /// (``MetalRenderer/outputDithering``). Only meaningful when the composite's target is an
        /// sRGB 8-bit texture — the node resolves the amplitude from the actual target format, so a
        /// float target (the HDR offscreen path) stays undithered even with this set. `false` (the
        /// default) is byte-identical.
        let outputDithering: Bool
        /// Whether this frame runs the screen-space GI chain: the `ssgi` graph node
        /// gathers from the TAA-resolved HDR scene color after the `taa` node, and the forward
        /// pass injects *last* frame's accumulated output (texture 26 + `ssgiOptions`). Implies
        /// `taaActive && hdrOrderingActive`; `false` adds no passes/bindings — byte-identical.
        let ssgiActive: Bool
        /// Whether opaque draws may use pipelines specialized to the frame's features. `false` for
        /// accumulated stills, which must not depend on when a background build lands.
        let specializesOpaqueShading: Bool
    }

    /// The compiled, ready-to-execute frame graph plus its execution wiring.
    struct CompiledFrameGraph {
        let graph: RenderGraph
        let plan: RenderGraph.CompiledPlan
        /// Runs the graph (with optional per-pass GPU timing sampling). Call after the pacer has bound
        /// ``MetalFrameContext/drawableTexture`` and uploaded any pending mesh buffers.
        let execute: () -> Void
    }

    let passes: RasterPassBundle
    let inputs: FrameGraphInputs

    // MARK: Build

    /// Constructs and compiles the frame graph, resolving transients into `context`.
    ///
    /// Returns `nil` if the transient pool cannot satisfy the compiled plan or the graph fails to
    /// compile; in that case `statsBox.stats.frameStatus` / `context.pipelineFailure` carries the reason.
    func build(context: MetalFrameContext, statsBox: MetalFrameStatsBox) -> CompiledFrameGraph? {
        let forwardPass = passes.forwardPass
        let hiZPyramidPass = passes.hiZPyramidPass
        let hiZVisibilityPass = passes.hiZVisibilityPass
        let hiZCullingCoordinator = passes.hiZCullingCoordinator
        let velocityPass = passes.velocityPass
        let temporalAAPass = passes.temporalAAPass
        let ssgiPass = passes.ssgiPass
        let ambientOcclusionPass = passes.ambientOcclusionPass
        let volumetricPass = passes.volumetricPass
        let reducedResolutionCompositePass = passes.reducedResolutionCompositePass
        let rasterPostProcessPass = passes.rasterPostProcessPass
        let particlePass = passes.particlePass
        let environmentCoordinator = passes.environmentCoordinator
        let rasterTargets = passes.rasterTargets
        let resourceCache = passes.resourceCache
        let graphTransientPool = passes.graphTransientPool
        let sampleCount = passes.sampleCount
        let useGPULightTiling = passes.useGPULightTiling
        let configuration = passes.configuration
        let screenSpaceReflection = passes.screenSpaceReflection
        let forwardDepthOnlyPipeline = passes.forwardDepthOnlyPipeline
        let forwardDepthOnlyCutoutPipeline = passes.forwardDepthOnlyCutoutPipeline
        // Alias the frame-planning inputs back to the local names the moved node bodies use, so the
        // relocated graph code stays byte-identical to its former inline form.
        let cmd = inputs.commandBuffer
        let rpd = inputs.renderPassDescriptor
        let rasterFrameSnapshot = inputs.content.snapshot
        let shadowFrame = inputs.content.shadowFrame
        let viewProjectionMatrix = inputs.viewProjectionMatrix
        let vp = inputs.vp
        let cameraPosition = inputs.cameraPosition
        let frameSlot = inputs.frameSlot
        let drawableSize = inputs.drawableSize
        let sceneColorActive = inputs.sceneColorActive
        let usesRefractionSplit = inputs.usesRefractionSplit
        let usesWeightedOIT = inputs.usesWeightedOIT
        let useMSAA = inputs.useMSAA
        let runsHiZPyramid = inputs.runsHiZPyramid
        let runsHiZVisibility = inputs.runsHiZVisibility
        let hiZCullingSignature = inputs.hiZCullingSignature
        let hiZCulledObjectIDs = inputs.hiZCulledObjectIDs
        let hiZDepthSource = inputs.hiZDepthSource
        let usesRasterRenderScale = inputs.usesRasterRenderScale
        let renderWidth = inputs.renderWidth
        let renderHeight = inputs.renderHeight
        let renderViewportSize = inputs.renderViewportSize
        let chromeDepthTexture = inputs.chromeDepthTexture
        let postForwardDepth = inputs.postForwardDepth
        let forwardPipeline = inputs.forwardPipeline
        let temporalDitherFrame = inputs.temporalDitherFrame
                let graph = RenderGraph()
        let drawableResource = graph.importResource("drawable")
        // The scene+post colour pipeline runs at the render (reduced) size; every graph transient
        // (scene colour, refraction, OIT, SSR, volumetrics, reduced-res shells) derives from these, so
        // sizing them here scales the whole raster pipeline. Equals the drawable size at full scale.
        let graphWidth = renderWidth
        let graphHeight = renderHeight
        let drawsForegroundLayer = MetalRenderer.hasForegroundLayerItems(in: rasterFrameSnapshot)
        let foregroundForwardPass = forwardPass
        let foregroundPipeline = drawsForegroundLayer ? foregroundForwardPass.singleSamplePipeline : nil
        let foregroundTransparentPipeline = drawsForegroundLayer
            ? foregroundForwardPass.transparentPipelineForRenderPass(useMSAA: false)
            : nil
        let foregroundDepthTexture = drawsForegroundLayer
            ? rasterTargets.updateForegroundDepthTexture(to: drawableSize)
            : nil
        func transientDescriptor(_ format: MTLPixelFormat, _ usage: MTLTextureUsage) -> RenderGraph.RenderGraphTextureDescriptor {
            RenderGraph.RenderGraphTextureDescriptor(
                width: graphWidth,
                height: graphHeight,
                format: format.rawValue,
                usage: usage.rawValue
            )
        }
        // Declare the colour pipeline's intermediate targets as graph transients (realised from the
        // pool after compile). Refraction is a shader-read copy of the scene colour; the weighted-OIT
        // accumulation/revealage targets are written by the transparent pass and read by post.
        // HDR ordering: while active, the scene color (and its refraction copy — a blit, so the
        // formats must match) is the scene-referred HDR transient; the display-referred path keeps
        // the drawable format byte-identical.
        let hdrOrderingActive = inputs.hdrOrderingActive
        let sceneColorFormat = hdrOrderingActive ? MetalRenderer.hdrSceneColorFormat : configuration.metalColorPixelFormat
        /// The forward encoder's raster sample count — the one every pipeline bound into the forward
        /// pass must match. `> 1` only under MSAA; with ``RendererHDROrderingMode/always`` that is now
        /// combinable with HDR ordering, so the format-matched variants are keyed on it too.
        let forwardSampleCount = useMSAA ? sampleCount : 1
        let sceneColorResource: RenderGraph.ResourceHandle? = sceneColorActive
            ? graph.declareTransient("sceneColor", descriptor: transientDescriptor(sceneColorFormat, [.renderTarget, .shaderRead]))
            : nil
        // Render scale: the post pass writes into this reduced-size drawable-format target (instead of
        // straight to the drawable), which a final upscale pass magnifies to the full-resolution drawable.
        // Declared at the reduced graph size; `nil` at full scale (post writes the drawable directly), unless MetalFX
        // makes the full picture there too.
        let upscalesPostOutput = usesRasterRenderScale || inputs.temporalUpscale != nil
        let scaledPostFormat = inputs.temporalUpscale == nil
            ? configuration.metalColorPixelFormat : MetalRasterTemporalUpscaler.colorFormat
        let scaledPostOutputResource: RenderGraph.ResourceHandle? = upscalesPostOutput
            ? graph.declareTransient("rasterScaledColor", descriptor: transientDescriptor(scaledPostFormat, [.renderTarget, .shaderRead]))
            : nil
        let refractionResource: RenderGraph.ResourceHandle? = usesRefractionSplit
            ? graph.declareTransient("refractionSource", descriptor: transientDescriptor(sceneColorFormat, [.shaderRead]))
            : nil
        let oitAccumulationResource: RenderGraph.ResourceHandle? = usesWeightedOIT
            ? graph.declareTransient("oitAccumulation", descriptor: transientDescriptor(.rgba16Float, [.renderTarget, .shaderRead]))
            : nil
        let oitRevealageResource: RenderGraph.ResourceHandle? = usesWeightedOIT
            ? graph.declareTransient("oitRevealage", descriptor: transientDescriptor(.r8Unorm, [.renderTarget, .shaderRead]))
            : nil
        // Transparent shells flagged for reduced resolution render into a smaller HDR target, then
        // composite back into scene color. Requires the HDR scene-color path (post ready).
        let reducedScale = sceneColorActive
            ? forwardPass.reducedResolutionScale(in: rasterFrameSnapshot)
            : nil
        let reducedUpsampleFilter = reducedScale != nil
            ? forwardPass.reducedResolutionUpsampleFilter(in: rasterFrameSnapshot)
            : .bilinear
        let usesReducedResolution = reducedScale != nil && reducedResolutionCompositePass != nil
        let reducedWidth = max(1, Int((Float(graphWidth) * (reducedScale ?? 1)).rounded()))
        let reducedHeight = max(1, Int((Float(graphHeight) * (reducedScale ?? 1)).rounded()))
        let reducedColorResource: RenderGraph.ResourceHandle? = usesReducedResolution
            ? graph.declareTransient("reducedResolutionColor", descriptor: RenderGraph.RenderGraphTextureDescriptor(
                width: reducedWidth, height: reducedHeight, format: MTLPixelFormat.rgba16Float.rawValue,
                usage: MTLTextureUsage([.renderTarget, .shaderRead]).rawValue))
            : nil
        // Opaque geometry is re-rasterized into this side depth at the reduced grid before the
        // reduced transparent layer. The layer then loads it read-only, preserving ordinary forward
        // occlusion even though color is evaluated in a separate side target. Keep it shader-readable
        // because the shared composite shader declares a source-depth input (the generic material path
        // currently resolves to bilinear and does not sample it).
        let reducedDepthResource: RenderGraph.ResourceHandle? = usesReducedResolution
            ? graph.declareTransient("reducedResolutionDepth", descriptor: RenderGraph.RenderGraphTextureDescriptor(
                width: reducedWidth, height: reducedHeight, format: MTLPixelFormat.depth32Float.rawValue,
                usage: MTLTextureUsage([.renderTarget, .shaderRead]).rawValue))
            : nil
        // Deferred reduced-resolution volumetrics: the medium is marched in its own pass at
        // `volumetric.resolutionScale × native` against the resolved opaque depth, then composited
        // source-over into scene color before the transparent pass/SSR/post. Requires the HDR
        // scene-color path and a shader-readable resolved depth; otherwise the frame keeps the
        // inline in-fragment march (same integral, native-res cost). Debug views bypass the
        // deferred pass because the inline path never fogs them.
        let volumetricSettings = rasterFrameSnapshot.settings.volumetric
        let usesDeferredVolumetrics = volumetricSettings.isEnabled
            && sceneColorActive
            && volumetricPass != nil
            && reducedResolutionCompositePass != nil
            && rasterFrameSnapshot.settings.debugViewMode.usesShadedPipeline
            && postForwardDepth?.usage.contains(.shaderRead) == true
        let volumetricWidth = max(1, Int((Float(graphWidth) * volumetricSettings.resolutionScale).rounded()))
        let volumetricHeight = max(1, Int((Float(graphHeight) * volumetricSettings.resolutionScale).rounded()))
        let volumetricScatterResource: RenderGraph.ResourceHandle? = usesDeferredVolumetrics
            ? graph.declareTransient("volumetricScatter", descriptor: RenderGraph.RenderGraphTextureDescriptor(
                width: volumetricWidth, height: volumetricHeight, format: MTLPixelFormat.rgba16Float.rawValue,
                usage: MTLTextureUsage([.renderTarget, .shaderRead]).rawValue))
            : nil
        // Marched device depth for the depth-aware upsample, written as a second color attachment
        // (the fullscreen march has no depth attachment of its own).
        let volumetricDepthResource: RenderGraph.ResourceHandle? = usesDeferredVolumetrics
            ? graph.declareTransient("volumetricDepth", descriptor: RenderGraph.RenderGraphTextureDescriptor(
                width: volumetricWidth, height: volumetricHeight, format: MTLPixelFormat.r32Float.rawValue,
                usage: MTLTextureUsage([.renderTarget, .shaderRead]).rawValue))
            : nil
        // Reduced-resolution SSAO: the estimator runs in its own pass at
        // `ambientOcclusion.resolutionScale × native` against the resolved opaque depth, and the post
        // composite reconstructs the full-resolution factor with a depth-aware bilateral upsample.
        // Requires the HDR scene-color path (post pass) and a shader-readable resolved depth;
        // otherwise the frame keeps the inline full-resolution estimate. Debug views bypass it (the
        // inline estimator already no-ops there). At `resolutionScale == 1` the reduced pass is
        // skipped entirely, so the historical full-resolution path is byte-for-byte unchanged.
        let ambientOcclusionSettings = rasterFrameSnapshot.settings.ambientOcclusion
        // The dedicated AO pass runs for a reduced-resolution estimate, for the denoise filter
        // (which needs a texture to blur, even at resolutionScale == 1), or for the temporal
        // accumulation under TAA (the animated dither needs converging on the scalar AO signal —
        // the color-space TAA clamp downstream rejects its swings on grazing regions as shimmer).
        // With none of the three, the composite keeps the inline full-resolution estimate — the
        // historical byte-identical path (TAA-off frames never take the temporal branch).
        let usesDedicatedAO = ambientOcclusionSettings.isEnabled
            && (ambientOcclusionSettings.usesReducedResolution
                || ambientOcclusionSettings.usesDenoise
                || inputs.taaActive)
            && sceneColorActive
            && ambientOcclusionPass != nil
            && rasterFrameSnapshot.settings.debugViewMode.usesShadedPipeline
            && postForwardDepth?.usage.contains(.shaderRead) == true
        let aoDenoiseActive = usesDedicatedAO && ambientOcclusionSettings.usesDenoise
        let aoTemporalActive = usesDedicatedAO && inputs.taaActive
        if !aoTemporalActive {
            // TAA toggled off (or AO inactive this frame): stale history must not blend into the
            // next temporal frame.
            ambientOcclusionPass?.resetHistory()
        }
        // As many texels as in the view at rest, whatever the frame's own resolution: fewer would spread the occlusion
        // wider, and it would come and go each time the resolution changes.
        let aoScale = min(ambientOcclusionSettings.resolutionScale / inputs.restingResolutionShare, 1)
        let aoRestingShare = aoScale * inputs.restingResolutionShare / ambientOcclusionSettings.resolutionScale
        let aoWidth = max(1, Int((Float(graphWidth) * aoScale).rounded()))
        let aoHeight = max(1, Int((Float(graphHeight) * aoScale).rounded()))
        let aoTextureDescriptor = RenderGraph.RenderGraphTextureDescriptor(
            width: aoWidth, height: aoHeight, format: MTLPixelFormat.r16Float.rawValue,
            usage: MTLTextureUsage([.shaderRead, .shaderWrite]).rawValue)
        let ambientOcclusionResource: RenderGraph.ResourceHandle? = usesDedicatedAO
            ? graph.declareTransient("ambientOcclusion", descriptor: aoTextureDescriptor)
            : nil
        let ambientOcclusionTemporalResource: RenderGraph.ResourceHandle? = aoTemporalActive
            ? graph.declareTransient("ambientOcclusionTemporal", descriptor: aoTextureDescriptor)
            : nil
        let ambientOcclusionDenoisedResource: RenderGraph.ResourceHandle? = aoDenoiseActive
            ? graph.declareTransient("ambientOcclusionDenoised", descriptor: aoTextureDescriptor)
            : nil
        // Declared here (not inside the TAA block) so the AO temporal pass can order itself after
        // the velocity writer; the TAA/velocity passes reuse this handle.
        let velocityMotionResource: RenderGraph.ResourceHandle? = inputs.taaActive
            ? graph.declareTransient("velocityMotion")
            : nil
        let forwardTarget = sceneColorResource ?? drawableResource
        // Abstract dependency marker: the shadows node "writes" the shadow maps, the forward node
        // "reads" them, so the graph orders shadows first. (Shadow maps are persistent pass-owned
        // caches, not pooled transients, so this resource carries no descriptor.)
        let shadowMapsResource = graph.declareTransient("shadowMaps")
        // Abstract dependency marker for the forward depth attachment. The depth texture itself is
        // persistent/renderer-owned (or MTKView-owned), but Hi-Z must be ordered immediately after the
        // forward pass instead of depending on the colour target, which transparent/post/chrome also
        // mutate later in the graph.
        let forwardDepthResource = graph.declareTransient("forwardDepth")
        let worldColorCompleteResource = graph.declareTransient("worldColorComplete")
        let foregroundCompleteResource = drawsForegroundLayer
            ? graph.declareTransient("foregroundComplete")
            : nil

        // Frame uniforms depend on shadow output (spot view-projections), so the shadows node
        // builds the bindings + uniforms after rendering shadows. Declared uninitialised here only
        // so the colour nodes can capture them; the shadows node — which the graph orders first —
        // assigns them before any colour node runs, so there is no throwaway pre-computation.
        // Ray-traced shadows (Hybrid RT-on-raster): plan which lights trace this frame. Inactive
        // (no `.rayTraced` light / unsupported device / master-off) keeps the shadow-map path, so the
        // default frame is byte-identical. The mask itself is traced by the `rtShadows` node below.
        let rtShadowMaskResource = graph.declareTransient("rtShadowMask")
        graph.addPass("shadows", writes: [shadowMapsResource]) {
            guard context.pipelineFailure == nil else { return }
            context.forwardShadows = passes.encodeShadows(plan: inputs.content, live: inputs.incrementalShadows,
                frameSlot: frameSlot, commandBuffer: cmd, stats: &statsBox.stats)
            context.rtShadowPlan = inputs.content.rayTracedShadows
            context.forwardEnvironment = inputs.content.environment
            context.forwardOptions = inputs.content.options
            context.forwardOptions.easesRoomLight = inputs.incrementalShadows
                && rasterFrameSnapshot.settings.shadowSettings.fadesSurfaceShadows
            context.frameUniforms = forwardPass.makeFrameUniforms(
                snapshot: rasterFrameSnapshot, viewProjection: vp, cameraPosition: cameraPosition,
                time: rasterFrameSnapshot.time,
                shadowFrame: shadowFrame, environment: context.forwardEnvironment,
                shadows: context.forwardShadows, options: context.forwardOptions
            )
            statsBox.stats.oldRoomLightShare = forwardPass.oldRoomLightShare
            if hdrOrderingActive {
                // HDR ordering: every world-content writer that shares these frame uniforms
                // (forward, sky, particles, section-cut caps, transparents) emits scene-referred
                // linear HDR; the post composite applies exposure + tone mapping at the end.
                //
                // `yz` publish *which* transform the composite will apply (exposure stops, tone-map
                // mode), so a host fragment that authors an exposure-invariant display-referred look
                // can invert it and survive the deferral unchanged — see
                // `atomic_invert_view_transform` in AtomicShaderMaterial.h. The stock writers never
                // read these lanes: `apply_view_transform` returns as soon as it sees `x >= 0.5`, and
                // the inline path reads exposure/mode from `rendererOptions`.
                context.frameUniforms.viewTransformOptions = SIMD4<Float>(
                    1,
                    rasterFrameSnapshot.settings.exposure,
                    Float(rasterFrameSnapshot.settings.toneMappingMode.rawValue),
                    0
                )
            }
            // AO darkens only indirect light: opaque forward draws store its share in the scene colour's alpha.
            context.frameUniforms.viewTransformOptions.w = rasterFrameSnapshot.settings.ambientOcclusion
                .gpuWritesIndirectShare
            // Animated dither: slide the volumetric march's and the shadow PCF rotation's
            // gradient-noise patterns per frame so the TAA history averages them out (a static
            // pattern converges to the same noise — the viewport shimmer). Zero when TAA is off,
            // keeping TAA-off frames byte-identical.
            context.frameUniforms.volumetricRender.y = inputs.temporalDitherFrame
            // SSGI injection: bind *last* frame's accumulated bounce (the `ssgi` node writes
            // this frame's output after the TAA resolve, for the next frame). No output yet
            // (first frame, post-invalidation) leaves the flag zero — ambient/IBL only.
            if inputs.ssgiActive, let injection = ssgiPass.injectionTexture {
                context.forwardEnvironment.ssgiTexture = injection
                context.forwardEnvironment.ssgiDirectionTexture = ssgiPass.directionTexture
                context.frameUniforms.ssgiOptions = SIMD4<Float>(
                    1,
                    rasterFrameSnapshot.settings.globalIllumination.screenSpaceGI.intensity,
                    1 / Float(max(graphWidth, 1)),
                    1 / Float(max(graphHeight, 1))
                )
            }
        }

        // RT shadow mask: an early depth prepass + a compute trace/denoise through the shared TLAS,
        // ordered before forward (writes the mask the forward node reads). Skipped entirely when the
        // plan is inactive. On a per-frame failure (no accel structure / depth) the frame safely keeps
        // the shadow-map path (mask layers stay -1, mask stays a placeholder).
        graph.addPass("rtShadows", reads: [shadowMapsResource], writes: [rtShadowMaskResource]) {
            guard context.pipelineFailure == nil, context.rtShadowPlan.isActive else { return }
            guard let result = passes.encodeRayTracedShadowMask(
                plan: context.rtShadowPlan,
                incremental: inputs.incrementalShadows,
                snapshot: rasterFrameSnapshot,
                environment: context.forwardEnvironment,
                shadows: context.forwardShadows,
                options: context.forwardOptions,
                viewProjection: vp,
                width: graphWidth,
                height: graphHeight,
                frameSlot: frameSlot,
                displayInterval: inputs.displayInterval,
                isCameraMoving: inputs.isCameraMoving,
                commandBuffer: cmd,
                stats: &statsBox.stats
            ) else {
                // Fallback: drop RT for this frame so forward samples shadow maps instead.
                context.forwardShadows.rtShadowLayers = []
                context.frameUniforms.rtShadowOptions = .zero
                return
            }
            context.forwardShadows.rtShadowMaskTexture = result.mask
            context.forwardShadows.rtShadowCharts = result.charts
            context.frameUniforms.rtShadowOptions = SIMD4<Float>(1, Float(result.layerCount), result.charts == nil ? 0 : 1,
                                                               statsBox.stats.surfaceShadowMapWeight)
            if let regions = result.regions {
                regions.write(to: &context.frameUniforms, lights: context.rtShadowPlan.lights)
            } else {
                SurfaceShadowRegions.clear(&context.frameUniforms)
            }
            // The sky's layer stands without the lights' while theirs are traced: the maps shade them.
            if result.layerCount == 0 { context.forwardShadows.rtShadowLayers = [] }
            context.frameUniforms.setSkyLayer(result.skyLayer, weight: result.skyWeight)
            statsBox.stats.rayTracedShadowLightCount = result.layerCount
        }

        // Injected reflections: a trace before the forward pass, which weighs the result by each surface's
        // lobes. They reflect the last frame's resolved HDR color, so they need that chain. The trace reads
        // the reflection surface the velocity pass draws alongside motion, so the scene is not drawn again
        // for it; a frame without the velocity pass draws a prepass of its own instead.
        let injectsReflections = screenSpaceReflection.isEnabled && screenSpaceReflection.replacesEnvironment
            && inputs.taaActive && hdrOrderingActive
            && rasterFrameSnapshot.hasSurfaceSmoother(than: screenSpaceReflection.maxRoughness)
        let reflectionResource = injectsReflections ? graph.declareTransient("reflectionInjection") : nil
        // The velocity pass runs inside the scene-color chain below, whenever TAA does.
        let reflectionSurfaceResource = injectsReflections && sceneColorResource != nil && velocityMotionResource != nil
            ? graph.declareTransient("reflectionSurface") : nil
        if let reflectionResource {
            let reflectionReads = [shadowMapsResource] + [reflectionSurfaceResource].compactMap { $0 }
            graph.addPass("reflections", reads: reflectionReads, writes: [reflectionResource]) {
                guard context.pipelineFailure == nil else { return }
                let reflections: MTLTexture?
                if reflectionSurfaceResource != nil,
                   let surface = velocityPass.reflectionSurfaceTexture,
                   let depth = velocityPass.depthTexture {
                    reflections = passes.encodeInjectedReflections(
                        surface: surface,
                        depth: depth,
                        frameWidth: graphWidth,
                        frameHeight: graphHeight,
                        viewProjection: inputs.unjitteredViewProjectionMatrix,
                        cameraPosition: cameraPosition,
                        ditherFrame: temporalDitherFrame,
                        commandBuffer: cmd)
                } else {
                    reflections = passes.encodeInjectedReflections(
                        snapshot: rasterFrameSnapshot,
                        frameUniforms: context.frameUniforms,
                        frameWidth: graphWidth,
                        frameHeight: graphHeight,
                        viewProjection: viewProjectionMatrix,
                        cameraPosition: cameraPosition,
                        ditherFrame: temporalDitherFrame,
                        environment: context.forwardEnvironment,
                        shadows: context.forwardShadows,
                        options: context.forwardOptions,
                        frameSlot: frameSlot,
                        commandBuffer: cmd,
                        stats: &statsBox.stats)
                }
                guard let reflections else { return }
                context.forwardEnvironment.reflectionTexture = reflections
                context.frameUniforms.reflectionOptions = SIMD4<Float>(
                    1,
                    screenSpaceReflection.maxRoughness,
                    1 / Float(max(graphWidth, 1)),
                    1 / Float(max(graphHeight, 1))
                )
            }
        }

        let forwardWrites = [forwardTarget, forwardDepthResource]
            + (sceneColorResource == nil ? [worldColorCompleteResource] : [])
        let forwardReads = [shadowMapsResource, rtShadowMaskResource] + [reflectionResource].compactMap { $0 }
        graph.addPass("forward", reads: forwardReads, writes: forwardWrites) {
            guard context.pipelineFailure == nil else { return }
            // GPU light tiling (opt-in): build the per-tile light lists via a compute pass on cmd
            // before the forward render encoder; the transparent node reuses the same bindings.
            if useGPULightTiling, context.lightTiles == nil {
                context.lightTiles = forwardPass.computeForwardLightTilesGPU(
                    snapshot: rasterFrameSnapshot,
                    viewProjection: vp,
                    viewportSize: renderViewportSize,
                    frameSlot: frameSlot,
                    commandBuffer: cmd,
                    overflowObservation: context.lightTilingObservation
                )
                statsBox.stats.usedGPULightTiling = context.lightTiles != nil
            }
            if sceneColorActive {
                guard let graphSceneColor = context.sceneColor else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                // Retarget the colour attachment from the classic post-pass texture (bound during
                // prep) to the graph-owned transient, keeping the same MSAA resolve/store policy.
                if useMSAA {
                    rpd.colorAttachments[0].storeAction = .multisampleResolve
                    rpd.colorAttachments[0].resolveTexture = graphSceneColor
                } else {
                    rpd.colorAttachments[0].texture = graphSceneColor
                    rpd.colorAttachments[0].resolveTexture = nil
                    rpd.colorAttachments[0].storeAction = .store
                }
            }
            guard let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
                context.pipelineFailure = .failedRenderEncoding
                return
            }
            forwardPass.drawSkyIfNeeded(
                sceneEnvironment: rasterFrameSnapshot.environment,
                environment: context.forwardEnvironment,
                frameUniforms: context.frameUniforms,
                viewProjection: viewProjectionMatrix,
                cameraPosition: cameraPosition,
                lights: rasterFrameSnapshot.lights,
                atmosphere: rasterFrameSnapshot.settings.atmosphere,
                atmosphereTransmittanceLUT: environmentCoordinator.transmittanceLUT,
                encoder: enc,
                targetColorFormat: hdrOrderingActive ? sceneColorFormat : nil,
                sampleCount: forwardSampleCount
            )
            // context.frameUniforms is an IUO assigned by the shadows node; take a local for the
            // inout call, then write it back so the transparent node sees this pass's mutations.
            var forwardFrameU = context.frameUniforms!
            // Deferred volumetrics own the medium for opaque pixels — zero the inline flag for this
            // encode only. The write-back below restores it so the transparent pass still marches
            // inline for the medium in front of transparent surfaces.
            if usesDeferredVolumetrics {
                forwardFrameU.volumetricParams.x = 0
            }
            // HDR ordering: every pipeline binding into the HDR scene color needs a variant matched
            // to both its format and this pass's sample count (the passed-in `forwardPipeline` already
            // is one). Under MSAA the HDR attachment is multisampled, so `forwardSampleCount > 1`.
            let inlineTransparentPipeline = hdrOrderingActive
                ? forwardPass.reducedTargetTransparentPipeline(
                    colorFormat: sceneColorFormat, sampleCount: forwardSampleCount)
                : forwardPass.transparentPipelineForRenderPass(useMSAA: useMSAA)
            forwardPass.encodeForwardPass(
                snapshot: rasterFrameSnapshot,
                frameUniforms: &forwardFrameU,
                pipeline: forwardPipeline,
                transparentPipeline: inlineTransparentPipeline,
                viewportSize: renderViewportSize,
                drawsViewportGrid: true,
                environment: context.forwardEnvironment,
                shadows: context.forwardShadows,
                options: context.forwardOptions,
                encoder: enc,
                commandBuffer: cmd,
                stats: &statsBox.stats,
                frameSlot: frameSlot,
                layerMode: usesRefractionSplit ? .opaqueOnly : .all,
                precomputedTileBindings: context.lightTiles,
                hiZCulledObjectIDs: hiZCulledObjectIDs,
                sampleCount: forwardSampleCount,
                targetColorFormat: hdrOrderingActive ? sceneColorFormat : nil,
                specializesOpaqueShading: inputs.specializesOpaqueShading
            )
            forwardFrameU.volumetricParams = context.frameUniforms.volumetricParams
            context.frameUniforms = forwardFrameU
            // Light-source visual: disc + HDR glare for the primary directional light, drawn after
            // opaque + sky so scene geometry occludes it, before bloom/tone mapping so the glare blooms.
            forwardPass.drawLightVisualIfNeeded(
                settings: rasterFrameSnapshot.settings.lightVisual,
                lights: rasterFrameSnapshot.lights,
                viewProjection: viewProjectionMatrix,
                cameraForward: rasterFrameSnapshot.camera.forward,
                encoder: enc,
                targetColorFormat: hdrOrderingActive ? sceneColorFormat : nil,
                sampleCount: forwardSampleCount
            )
            let particlesEncoded = particlePass.encode(
                batches: rasterFrameSnapshot.particleBatches,
                frameUniforms: forwardFrameU,
                cameraRight: rasterFrameSnapshot.camera.right,
                cameraUp: rasterFrameSnapshot.camera.up,
                colorFormat: sceneColorFormat,
                depthFormat: .depth32Float,
                sampleCount: forwardSampleCount,
                resourceCache: resourceCache,
                stats: &statsBox.stats,
                encoder: enc
            )
            enc.endEncoding()
            if !particlesEncoded { context.pipelineFailure = .failedRenderEncoding }
        }

        // Hi-Z: build the max-depth pyramid from the opaque scene depth after the forward pass and
        // before post/chrome. The logical `hizPyramid`
        // resource carries ordering intent. Under MSAA this uses the renderer-owned
        // shader-readable depth target above, preserving all samples for a conservative max resolve.
        if runsHiZPyramid, let hizDepth = hiZDepthSource {
            // Imported (not transient): the pyramid is a pass-owned persistent target, and importing
            // it marks hizBuild as a graph output so the compiler never culls it as a dead pass when
            // the pyramid is built without classification.
            let hizPyramidResource = graph.importResource("hizPyramid")
            graph.addPass("hizBuild", reads: [forwardDepthResource], writes: [hizPyramidResource]) {
                guard context.pipelineFailure == nil else { return }
                hiZPyramidPass.build(source: hizDepth, commandBuffer: cmd)
                statsBox.stats.hizPyramidWidth = hiZPyramidPass.width
                statsBox.stats.hizPyramidHeight = hiZPyramidPass.height
                statsBox.stats.hizPyramidMipCount = hiZPyramidPass.mipCount
            }

            if runsHiZVisibility {
                // Classify each frustum-visible render item against the pyramid (visible /
                // occluded / unknown) on the GPU. Ordered after hizBuild (reads the pyramid);
                // imported output so the compiler keeps it. This only runs when culling consumes
                // previous-frame visibility; standalone pyramid builds stay cheap otherwise.
                let hizVisibilityResource = graph.importResource("hizVisibility")
                graph.addPass("hizVisibility", reads: [hizPyramidResource], writes: [hizVisibilityResource]) {
                    guard context.pipelineFailure == nil, let pyramid = hiZPyramidPass.pyramidTexture else { return }
                    let projector = ScreenSpaceProjector(
                        viewProjectionMatrix: viewProjectionMatrix,
                        width: hiZPyramidPass.width, height: hiZPyramidPass.height)
                    hiZCullingCoordinator.classifyAndRecord(
                        snapshot: rasterFrameSnapshot,
                        projector: projector,
                        visibilityPass: hiZVisibilityPass,
                        pyramid: pyramid,
                        mip0Width: hiZPyramidPass.width,
                        mip0Height: hiZPyramidPass.height,
                        mipCount: hiZPyramidPass.mipCount,
                        frameSlot: frameSlot,
                        signature: hiZCullingSignature,
                        commandBuffer: cmd)
                    statsBox.stats.hizVisibleCount = Int(hiZVisibilityPass.lastCounts.visible)
                    statsBox.stats.hizOccludedCount = Int(hiZVisibilityPass.lastCounts.occluded)
                    statsBox.stats.hizUnknownCount = Int(hiZVisibilityPass.lastCounts.unknown)
                }
            }
        }

        // Deferred volumetrics: march the medium at reduced resolution against the resolved opaque
        // depth, then composite source-over into scene color. Added before the transparent pass so
        // the refraction copy / OIT composite see a volumetric-correct background; transparent
        // fragments keep the inline march for the medium in front of them.
        if usesDeferredVolumetrics,
           let volumetricScatterResource,
           let volumetricDepthResource,
           let sceneColorResource,
           let volumetricFullDepth = postForwardDepth {
            graph.addPass("volumetrics", reads: [shadowMapsResource, forwardDepthResource], writes: [volumetricScatterResource, volumetricDepthResource]) {
                guard context.pipelineFailure == nil else { return }
                guard let volumetricPass,
                      let graphVolumetricScatter = context.volumetricScatter,
                      let graphVolumetricDepth = context.volumetricDepth,
                      let lightBuffer = forwardPass.makeVolumetricLightBuffer(
                          snapshot: rasterFrameSnapshot,
                          shadows: context.forwardShadows,
                          frameSlot: frameSlot,
                          stats: &statsBox.stats
                      ) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                volumetricPass.encode(
                    sceneDepth: volumetricFullDepth,
                    directionalShadowTexture: context.forwardShadows.directionalDepthTexture,
                    pointShadowCubeArray: context.forwardShadows.pointShadowCubeArray,
                    spotShadowDepthArray: context.forwardShadows.spotShadowDepthArray,
                    lightBuffer: lightBuffer,
                    frameUniforms: context.frameUniforms,
                    inverseViewProjection: viewProjectionMatrix.inverse.metalSIMD,
                    colorTarget: graphVolumetricScatter,
                    depthTarget: graphVolumetricDepth,
                    commandBuffer: cmd
                )
                statsBox.stats.usedDeferredVolumetrics = true
            }
            graph.addPass("volumetricComposite", reads: [volumetricScatterResource, volumetricDepthResource], writes: [sceneColorResource]) {
                guard context.pipelineFailure == nil else { return }
                guard let graphVolumetricScatter = context.volumetricScatter,
                      let graphVolumetricDepth = context.volumetricDepth,
                      let graphSceneColor = context.sceneColor else { return }
                reducedResolutionCompositePass?.encode(
                    source: graphVolumetricScatter,
                    sourceDepth: graphVolumetricDepth,
                    fullDepth: volumetricFullDepth,
                    target: graphSceneColor,
                    filter: volumetricSettings.upsampleFilter,
                    depthSigma: 0.01,
                    commandBuffer: cmd
                )
            }
        }

        if usesRefractionSplit,
           let sceneColorResource,
           let refractionResource {
            let transparentWrites = [sceneColorResource, refractionResource]
                + [oitAccumulationResource, oitRevealageResource].compactMap { $0 }
            graph.addPass("transparent", reads: [sceneColorResource], writes: transparentWrites) {
                guard context.pipelineFailure == nil else { return }
                // Additive surfaces cannot go into the OIT targets: draw them into the scene colour
                // first, so the refraction source sees them and the OIT composite dims them behind
                // transparent surfaces in front.
                if usesWeightedOIT, forwardPass.hasRasterAdditiveMainItems(in: rasterFrameSnapshot) {
                    guard let graphSceneColor = context.sceneColor,
                          let postForwardDepth,
                          let additivePipeline = hdrOrderingActive
                              ? forwardPass.reducedTargetTransparentPipeline(colorFormat: sceneColorFormat)
                              : forwardPass.transparentPipelineForRenderPass(useMSAA: false),
                          let additiveEncoder = cmd.makeRenderCommandEncoder(
                              descriptor: RasterPassBundle.makeDrawableLoadRenderPassDescriptor(
                                  drawableTexture: graphSceneColor,
                                  depthTexture: postForwardDepth)) else {
                        context.pipelineFailure = .failedRenderEncoding
                        return
                    }
                    var additiveFrameU = context.frameUniforms!
                    forwardPass.encodeForwardPass(
                        snapshot: rasterFrameSnapshot,
                        frameUniforms: &additiveFrameU,
                        pipeline: additivePipeline,
                        transparentPipeline: additivePipeline,
                        viewportSize: renderViewportSize,
                        drawsViewportGrid: false,
                        separateReducedResolution: usesReducedResolution,
                        environment: context.forwardEnvironment,
                        shadows: context.forwardShadows,
                        options: context.forwardOptions,
                        encoder: additiveEncoder,
                        commandBuffer: cmd,
                        stats: &statsBox.stats,
                        frameSlot: frameSlot,
                        layerMode: .additiveOnly,
                        refractionTexture: nil,
                        precomputedTileBindings: context.lightTiles,
                        sampleCount: 1,
                        targetColorFormat: hdrOrderingActive ? sceneColorFormat : nil
                    )
                    additiveEncoder.endEncoding()
                }
                guard let graphSceneColor = context.sceneColor,
                let graphRefraction = context.refraction,
                rasterPostProcessPass.copySceneColorToRefractionSource(
                    sceneColorTexture: graphSceneColor,
                    refractionSourceTexture: graphRefraction,
                    commandBuffer: cmd
                ),
                // HDR ordering: the non-OIT transparent path renders into the HDR scene color, so
                // both the base and transparent binds need format-matched variants. The weighted-OIT
                // path renders into its own fixed-format accumulation/revealage targets, so its
                // pipeline is format-independent and unchanged.
                let singleSamplePipeline = hdrOrderingActive
                    ? forwardPass.formatMatchedOpaquePipeline(colorFormat: sceneColorFormat)
                    : forwardPass.singleSamplePipeline,
                let postForwardDepth,
                let transparentPipeline = usesWeightedOIT
                    ? forwardPass.transparentWeightedOITPipelineForRenderPass()
                    : (hdrOrderingActive
                        ? forwardPass.reducedTargetTransparentPipeline(colorFormat: sceneColorFormat)
                        : forwardPass.transparentPipelineForRenderPass(useMSAA: false)) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }

                // Shader materials that read the opaque depth (texture 32) get a copy of it: the pass
                // keeps the depth attached, so they cannot sample the attachment itself.
                let sceneDepth = forwardPass.transparentShaderMaterialsReadSceneDepth(
                    in: rasterFrameSnapshot, usesWeightedOIT: usesWeightedOIT,
                    colorFormat: hdrOrderingActive && !usesWeightedOIT ? sceneColorFormat : nil)
                    ? forwardPass.copySceneDepthForShaderMaterials(postForwardDepth, commandBuffer: cmd)
                    : nil

                let transparentDescriptor: MTLRenderPassDescriptor
                if usesWeightedOIT, let graphOITTargets = context.oitTargets {
                    transparentDescriptor = rasterPostProcessPass.makeWeightedOITRenderPassDescriptor(
                        targets: graphOITTargets,
                        depthTexture: postForwardDepth
                    )
                } else {
                    transparentDescriptor = RasterPassBundle.makeDrawableLoadRenderPassDescriptor(
                        drawableTexture: graphSceneColor,
                        depthTexture: postForwardDepth
                    )
                }
                guard let transparentEncoder = cmd.makeRenderCommandEncoder(descriptor: transparentDescriptor) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }

                var transparentFrameU = context.frameUniforms!
                statsBox.stats.usedWeightedOIT = usesWeightedOIT
                forwardPass.encodeForwardPass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &transparentFrameU,
                    pipeline: usesWeightedOIT ? transparentPipeline : singleSamplePipeline,
                    transparentPipeline: transparentPipeline,
                    viewportSize: renderViewportSize,
                    drawsViewportGrid: false,
                    separateReducedResolution: usesReducedResolution,
                    environment: context.forwardEnvironment,
                    shadows: context.forwardShadows,
                    options: context.forwardOptions,
                    encoder: transparentEncoder,
                    commandBuffer: cmd,
                    stats: &statsBox.stats,
                    frameSlot: frameSlot,
                    layerMode: .transparentOnly,
                    refractionTexture: context.refraction,
                    sceneDepthTexture: sceneDepth,
                    precomputedTileBindings: context.lightTiles,
                    sampleCount: 1,
                    usesWeightedOIT: usesWeightedOIT,
                    targetColorFormat: hdrOrderingActive && !usesWeightedOIT ? sceneColorFormat : nil
                )
                context.frameUniforms = transparentFrameU
                transparentEncoder.endEncoding()
            }
        }

        // Populate reduced-grid opaque depth, draw reduced-resolution-flagged shells into the
        // smaller HDR target, then composite source-over into scene color before SSR/post/tone-map.
        // Re-rasterizing opaque depth is required: clearing a private side depth lets shells behind
        // foreground geometry overlay it during composite.
        if usesReducedResolution,
           let reducedColorResource,
           let reducedDepthResource,
           let sceneColorResource {
            graph.addPass(
                "reducedResolutionOpaqueDepth",
                reads: [forwardDepthResource],
                writes: [reducedDepthResource]
            ) {
                guard context.pipelineFailure == nil else { return }
                guard let graphReducedDepth = context.reducedDepth,
                      let forwardDepthOnlyPipeline else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                let depthDescriptor = MTLRenderPassDescriptor()
                depthDescriptor.depthAttachment.texture = graphReducedDepth
                depthDescriptor.depthAttachment.loadAction = .clear
                depthDescriptor.depthAttachment.storeAction = .store
                depthDescriptor.depthAttachment.clearDepth = 1.0
                guard let depthEncoder = cmd.makeRenderCommandEncoder(descriptor: depthDescriptor) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                var reducedDepthFrameU = context.frameUniforms!
                forwardPass.encodeDepthPrepass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &reducedDepthFrameU,
                    pipeline: forwardDepthOnlyPipeline,
                    cutoutPipeline: forwardDepthOnlyCutoutPipeline,
                    viewportSize: CGSize(width: reducedWidth, height: reducedHeight),
                    encoder: depthEncoder,
                    stats: &statsBox.stats,
                    frameSlot: frameSlot
                )
                depthEncoder.endEncoding()
            }
            graph.addPass("reducedResolutionTransparent",
                          reads: [reducedDepthResource],
                          writes: [reducedColorResource]) {
                guard context.pipelineFailure == nil else { return }
                guard let graphReducedColor = context.reducedColor,
                      let graphReducedDepth = context.reducedDepth,
                      let transparentPipeline = forwardPass.transparentPipelineForRenderPass(useMSAA: false) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                // Light tiling for the reduced pass: fragment coordinates here are reduced-space, so
                // the full-resolution bindings (context.lightTiles) would index the wrong tiles. Bin the
                // lights over the reduced grid instead (encoded on cmd before the render encoder),
                // into the dedicated reduced-grid buffers so this frame slot's full-resolution
                // bindings stay immutable. nil -> encodeForwardPass CPU-bins on the same reduced ring.
                let reducedLightTiles = useGPULightTiling
                    ? forwardPass.computeReducedResolutionLightTilesGPU(
                        snapshot: rasterFrameSnapshot,
                        viewProjection: vp,
                        viewportSize: CGSize(width: reducedWidth, height: reducedHeight),
                        frameSlot: frameSlot,
                        commandBuffer: cmd,
                        overflowObservation: context.lightTilingObservation
                    )
                    : nil
                let rpd = MTLRenderPassDescriptor()
                rpd.colorAttachments[0].texture = graphReducedColor
                rpd.colorAttachments[0].loadAction = .clear
                rpd.colorAttachments[0].storeAction = .store
                rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
                rpd.depthAttachment.texture = graphReducedDepth
                rpd.depthAttachment.loadAction = .load
                // Generic ShaderMaterial reduction is effectively bilinear, so its composite never
                // samples side depth and the attachment needs no store. Keep this conditional as the
                // safety invariant if a future path supplies a complete depth-aware contract.
                rpd.depthAttachment.storeAction = reducedUpsampleFilter == .depthAware ? .store : .dontCare
                guard let reducedEncoder = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                var reducedFrameU = context.frameUniforms!
                // The reduced side target is HDR (RGBA16Float), a different pixel format than
                // the drawable `transparentPipeline` was built for. Hand the target's actual format to
                // the forward pass so it binds format-matching stock and registered-material pipelines
                // (avoids a Metal pipeline/framebuffer format mismatch). Derived from the texture, not
                // hardcoded, so the target format is the single source of truth.
                forwardPass.encodeForwardPass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &reducedFrameU,
                    pipeline: transparentPipeline,
                    transparentPipeline: transparentPipeline,
                    viewportSize: CGSize(width: reducedWidth, height: reducedHeight),
                    drawsViewportGrid: false,
                    separateReducedResolution: true,
                    environment: context.forwardEnvironment,
                    shadows: context.forwardShadows,
                    options: context.forwardOptions,
                    encoder: reducedEncoder,
                    commandBuffer: cmd,
                    stats: &statsBox.stats,
                    frameSlot: frameSlot,
                    layerMode: .reducedResolutionOnly,
                    refractionTexture: nil,
                    precomputedTileBindings: reducedLightTiles,
                    sampleCount: 1,
                    usesWeightedOIT: false,
                    targetColorFormat: graphReducedColor.pixelFormat
                )
                reducedEncoder.endEncoding()
            }
            graph.addPass("reducedResolutionComposite", reads: [reducedColorResource], writes: [sceneColorResource]) {
                guard context.pipelineFailure == nil else { return }
                guard let graphReducedColor = context.reducedColor,
                      let graphReducedDepth = context.reducedDepth,
                      let graphSceneColor = context.sceneColor else { return }
                reducedResolutionCompositePass?.encode(
                    source: graphReducedColor,
                    sourceDepth: graphReducedDepth,
                    fullDepth: graphReducedDepth,
                    target: graphSceneColor,
                    filter: reducedUpsampleFilter,
                    depthSigma: 0.01,
                    commandBuffer: cmd
                )
            }
        }

        // Dedicated AO, one node and one compute encoder: the estimate at
        // `ambientOcclusion.resolutionScale × native` against the resolved opaque depth, then on TAA
        // frames the temporal accumulation (reprojected through the velocity target), then the
        // optional denoise on the most stable signal there is. The post composite reads the last
        // stage's factor and upsamples it, so it must be ordered before the post pass (the read
        // edges below enforce that).
        if usesDedicatedAO,
           let ambientOcclusionResource,
           let aoFullDepth = postForwardDepth {
            let usesReducedResolution = ambientOcclusionSettings.usesReducedResolution
            let aoReads = [forwardDepthResource] + (aoTemporalActive ? [velocityMotionResource].compactMap { $0 } : [])
            let aoWrites = [ambientOcclusionResource, ambientOcclusionTemporalResource,
                            ambientOcclusionDenoisedResource].compactMap { $0 }
            graph.addPass("ambientOcclusion", reads: aoReads, writes: aoWrites) {
                guard context.pipelineFailure == nil else { return }
                guard let ambientOcclusionPass,
                      let graphAmbientOcclusion = context.ambientOcclusion,
                      var encoder = ambientOcclusionPass.makeEncoder(commandBuffer: cmd) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                let projection = rasterFrameSnapshot.camera.projectionMatrix
                var aoUniforms = GPURasterPostUniforms(
                    tintAndSaturation: SIMD4<Float>(1, 1, 1, 1),
                    gradeParams: SIMD4<Float>(0, 1, 0, 0),
                    aoParams: ambientOcclusionSettings.gpuParams,
                    bloomParams: .zero,
                    bloomOptions: .zero,
                    aoWorldParams: ambientOcclusionSettings.gpuWorldParams(projectionMatrix: projection),
                    aoDepthParams: ambientOcclusionSettings.gpuDepthParams(projectionMatrix: projection),
                    aoTechniqueParams: ambientOcclusionSettings.gpuTechniqueParams(
                        temporalFrame: temporalDitherFrame)
                )
                aoUniforms.aoUpsampleParams.x = inputs.restingResolutionShare
                ambientOcclusionPass.encode(
                    sceneDepth: aoFullDepth,
                    target: graphAmbientOcclusion,
                    postUniforms: aoUniforms,
                    encoder: encoder
                )
                statsBox.stats.usedReducedResolutionAmbientOcclusion = usesReducedResolution

                // Missing motion target (first frame edge) or history → the raw estimate stands in
                // for the accumulated one, so the composite never reads an unwritten transient. Written
                // as direct statements, not an Optional.map closure: a closure formed inside this
                // @MainActor-typed graph closure reifies MainActor isolation, and the stdlib's dynamic
                // check then aborts on the render worker (dispatch_assert_queue_fail — editor crash
                // on scene open).
                var denoiseSource = graphAmbientOcclusion
                if aoTemporalActive, let graphTemporal = context.ambientOcclusionTemporal {
                    var accumulated = false
                    if let motion = velocityPass.motionTexture {
                        accumulated = ambientOcclusionPass.encodeTemporal(
                            current: graphAmbientOcclusion,
                            motion: motion,
                            target: graphTemporal,
                            feedback: 0.9,
                            postUniforms: aoUniforms,
                            encoder: encoder
                        )
                    }
                    if !accumulated {
                        encoder.endEncoding()
                        if let blit = cmd.makeBlitCommandEncoder() {
                            blit.label = "AO Temporal Fallback Copy"
                            blit.copy(from: graphAmbientOcclusion, to: graphTemporal)
                            blit.endEncoding()
                        }
                        guard let reopened = ambientOcclusionPass.makeEncoder(commandBuffer: cmd) else {
                            context.pipelineFailure = .failedRenderEncoding
                            return
                        }
                        encoder = reopened
                    }
                    denoiseSource = graphTemporal
                }

                if aoDenoiseActive, let graphDenoised = context.ambientOcclusionDenoised {
                    aoUniforms.aoUpsampleParams = ambientOcclusionSettings.gpuDenoiseParams
                    aoUniforms.aoUpsampleParams.x = aoRestingShare
                    aoUniforms.aoUpsampleParams.w = inputs.restingResolutionShare
                    ambientOcclusionPass.encodeDenoise(
                        source: denoiseSource,
                        sceneDepth: aoFullDepth,
                        target: graphDenoised,
                        postUniforms: aoUniforms,
                        encoder: encoder
                    )
                }
                encoder.endEncoding()
            }
        }

        if let sceneColorResource {
            let rasterPostDepthTexture = postForwardDepth?.usage.contains(.shaderRead) == true
                ? postForwardDepth
                : nil
            if screenSpaceReflection.isEnabled, !screenSpaceReflection.replacesEnvironment {
                // Reflect the resolved opaque scene color before post/bloom. RMW of the scene-color
                // resource orders this after the forward/transparent writers and before the post read.
                // With TAA active and stabilization on, the node also reads the velocity target
                // (ordering it after the velocity pass) so the march's contribution accumulates over
                // the reprojected history before compositing.
                let ssrTemporalActive = inputs.taaActive
                    && screenSpaceReflection.isTemporalStabilizationEnabled
                let ssrReads: [RenderGraph.ResourceHandle]
                if ssrTemporalActive, let velocityMotionResource {
                    ssrReads = [sceneColorResource, velocityMotionResource]
                } else {
                    ssrReads = [sceneColorResource]
                }
                graph.addPass("ssr", reads: ssrReads, writes: [sceneColorResource]) {
                    guard context.pipelineFailure == nil, let graphSceneColor = context.sceneColor else { return }
                    var ssrFrameUniforms = context.frameUniforms!
                    passes.encodeScreenSpaceReflections(
                        snapshot: rasterFrameSnapshot,
                        frameUniforms: &ssrFrameUniforms,
                        colorTexture: graphSceneColor,
                        width: graphWidth,
                        height: graphHeight,
                        viewProjection: viewProjectionMatrix,
                        cameraPosition: cameraPosition,
                        environment: context.forwardEnvironment,
                        shadows: context.forwardShadows,
                        options: context.forwardOptions,
                        frameSlot: frameSlot,
                        commandBuffer: cmd,
                        stats: &statsBox.stats,
                        motion: ssrTemporalActive ? velocityPass.motionTexture : nil,
                        temporalFeedback: inputs.taaFeedback)
                }
            }

            // Weighted-OIT HDR compose (HDR ordering): fold the transparent layer into the HDR
            // scene color *before* the TAA resolve — transparents get temporal history, and the
            // compose happens in scene-referred HDR ahead of the deferred tone map (closing the
            // "OIT composites after the resolve" residual on this path). Declared after SSR so
            // reflections keep sampling the opaque-only scene color, matching the classic order.
            // On success the post composite must skip its own OIT compose (`oitComposedIntoScene`);
            // on failure the frame falls back to the classic in-composite compose, still correct.
            if hdrOrderingActive, usesWeightedOIT,
               let oitAccumulationResource, let oitRevealageResource {
                graph.addPass("oitCompose", reads: [oitAccumulationResource, oitRevealageResource, sceneColorResource], writes: [sceneColorResource]) {
                    guard context.pipelineFailure == nil,
                          let graphSceneColor = context.sceneColor,
                          let graphOITTargets = context.oitTargets else { return }
                    context.oitComposedIntoScene = rasterPostProcessPass.encodeWeightedOITCompose(
                        targets: graphOITTargets,
                        into: graphSceneColor,
                        commandBuffer: cmd
                    )
                }
            }

            // This frame's SSGI output, when the gather runs: the post composite reads its hit
            // confidence to hand occlusion over from AO (see the post node below).
            var ssgiOutputForPost: RenderGraph.ResourceHandle?

            // TAA: velocity target + temporal resolve, after every world-content
            // writer (forward/transparent/volumetrics/SSR/OIT-compose) and before post. The
            // resolve output (the new history) *becomes* the frame's scene color for the post
            // chain — no copy. With HDR ordering active the resolve runs on scene-referred HDR
            // (luminance-weighted blend) and weighted OIT was composed into the scene color above;
            // without it (display-referred fallback) OIT still composites in the post pass and
            // bypasses the resolve. Both passes write renderer-owned render targets — never uploads.
            if inputs.taaActive, let velocityMotionResource {
                // Abstract dependency token (declared with the AO resources): orders taa — and the
                // AO temporal accumulation — after the velocity writer.
                let velocityWrites = [velocityMotionResource] + [reflectionSurfaceResource].compactMap { $0 }
                graph.addPass("velocity", writes: velocityWrites) {
                    guard context.pipelineFailure == nil else { return }
                    let opaqueItems = forwardPass.velocityOpaqueItems(in: rasterFrameSnapshot)
                    velocityPass.encode(
                        items: opaqueItems,
                        // `coldIndex` indexes the owning store, so the unfiltered cold array is the
                        // right companion for the filtered hot subset above.
                        cold: rasterFrameSnapshot.visibleItems.cold,
                        clipPlane: rasterFrameSnapshot.clipPlane,
                        viewProjection: inputs.unjitteredViewProjectionMatrix,
                        width: graphWidth,
                        height: graphHeight,
                        resourceCache: resourceCache,
                        hiZCulledObjectIDs: inputs.hiZCulledObjectIDs,
                        frameSlot: frameSlot,
                        usesInstancing: rasterFrameSnapshot.settings.usesInstancedMeshDrawing,
                        // The SSGI gather hemispheres around these instead of depth-rebuilt normals.
                        writesNormals: inputs.ssgiActive,
                        writesReflections: reflectionSurfaceResource != nil,
                        commandBuffer: cmd,
                        stats: &statsBox.stats
                    )
                }
                graph.addPass("taa", reads: [sceneColorResource, velocityMotionResource], writes: [sceneColorResource]) {
                    guard context.pipelineFailure == nil, let graphSceneColor = context.sceneColor else { return }
                    guard let motion = velocityPass.motionTexture,
                          let motionDepth = velocityPass.depthTexture,
                          let resolved = temporalAAPass.encode(
                              sceneColor: graphSceneColor,
                              motion: motion,
                              motionDepth: motionDepth,
                              width: graphWidth,
                              height: graphHeight,
                              feedback: inputs.taaFeedback,
                              hdrResolve: hdrOrderingActive,
                              passesAlpha: rasterFrameSnapshot.settings.ambientOcclusion.isEnabled,
                              commandBuffer: cmd
                          ) else {
                        // No resolve this frame (allocation failure): post reads the unresolved
                        // scene color — a correct, just unsmoothed, frame.
                        return
                    }
                    context.sceneColor = resolved
                    // The resolved color still feeds the next frame's reflections and bounced light.
                    if let upscale = inputs.temporalUpscale, let drawableTexture = context.drawableTexture,
                       passes.rasterTemporalUpscaler.prepare(
                           for: MetalRasterTemporalUpscaler.Key(
                               inputWidth: upscale.restingWidth, inputHeight: upscale.restingHeight,
                               outputWidth: drawableTexture.width, outputHeight: drawableTexture.height,
                               depthFormat: motionDepth.pixelFormat, motionFormat: motion.pixelFormat)) {
                        context.unresolvedSceneColor = graphSceneColor
                    }
                    statsBox.stats.usedTemporalAntiAliasing = true
                }

                // Injected reflections: the resolved color is what the next frame reflects. Imported, so
                // the compiler keeps the pass though nothing reads it this frame.
                if injectsReflections {
                    let reflectionColorResource = graph.importResource("reflectionColor")
                    graph.addPass("reflectionColor", reads: [sceneColorResource], writes: [reflectionColorResource]) {
                        guard context.pipelineFailure == nil, let resolvedColor = context.sceneColor else { return }
                        passes.screenSpaceReflectionPass.keepColor(
                            resolvedColor,
                            viewProjection: inputs.unjitteredViewProjectionMatrix,
                            commandBuffer: cmd)
                    }
                }

                // SSGI: gather one-bounce diffuse GI from this frame's TAA-resolved
                // scene-referred HDR color against the velocity pass's jitter-free opaque depth,
                // accumulate temporally (own history, TAA invalidation triggers), and upsample
                // depth-aware to the full-resolution injection texture the *next* frame's forward
                // pass samples (one frame of latency — absorbed by the temporal chain; see
                // SSGI.metal). Imported resource: nothing reads the output this frame, so the
                // import keeps the compiler from culling the pass. Render targets only — never
                // uploads (the zero-upload idle assertions hold).
                if inputs.ssgiActive {
                    let ssgiOutputResource = graph.importResource("ssgiOutput")
                    ssgiOutputForPost = ssgiOutputResource
                    graph.addPass("ssgi", reads: [sceneColorResource, velocityMotionResource], writes: [ssgiOutputResource]) {
                        guard context.pipelineFailure == nil,
                              let resolvedColor = context.sceneColor,
                              let motion = velocityPass.motionTexture,
                              let depth = velocityPass.depthTexture else { return }
                        let encoded = ssgiPass.encode(
                            resolvedSceneColor: resolvedColor,
                            sceneDepth: depth,
                            sceneNormals: velocityPass.normalTexture,
                            motion: motion,
                            unjitteredViewProjection: inputs.unjitteredViewProjectionMatrix,
                            cameraPosition: cameraPosition,
                            projectionMatrix: rasterFrameSnapshot.camera.projectionMatrix,
                            width: graphWidth,
                            height: graphHeight,
                            settings: rasterFrameSnapshot.settings.globalIllumination.screenSpaceGI,
                            feedback: inputs.taaFeedback,
                            commandBuffer: cmd
                        )
                        statsBox.stats.usedScreenSpaceGI = encoded
                    }
                }
            }

            // Every AO stage's output must be declared read here even though only one handle is
            // bound: an unread write would get its producing pass culled from the plan.
            let postReads = [sceneColorResource]
                + [oitAccumulationResource, oitRevealageResource, ambientOcclusionResource,
                   ambientOcclusionTemporalResource, ambientOcclusionDenoisedResource,
                   ssgiOutputForPost].compactMap { $0 }
            // At full scale the post pass writes the drawable directly (and marks the world colour done).
            // Under render scale it writes the reduced-size drawable-format target instead, and a
            // following upscale pass magnifies it to the full-resolution drawable.
            let postWrites: [RenderGraph.ResourceHandle] = upscalesPostOutput
                ? [scaledPostOutputResource!]
                : [drawableResource, worldColorCompleteResource]
            graph.addPass("post", reads: postReads, writes: postWrites) {
                guard context.pipelineFailure == nil else { return }
                guard let graphSceneColor = context.unresolvedSceneColor ?? context.sceneColor else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                statsBox.stats.usedHDRSceneColor = hdrOrderingActive
                // The post pass writes at the render (reduced) size into the scaled target, or full size
                // into the drawable; the upscale to the drawable is a separate pass under render scale.
                let postTarget = upscalesPostOutput ? context.scaledPostOutput : context.drawableTexture
                guard let postTarget else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                // Output dithering: the composite's store into `postTarget` is this path's last
                // quantisation, so it is where the ±½-LSB offset belongs. The amplitude comes from the
                // *actual* target format, which returns 0 for anything but an sRGB 8-bit texture — so
                // an `.extendedLinear` float drawable stays undithered even with the setting on.
                let outputDitherAmplitude = inputs.outputDithering
                    ? MetalRenderer.outputDitherAmplitude(for: postTarget.pixelFormat)
                    : 0
                // SSGI occlusion handoff: with this frame's gather available, AO darkens only the
                // share of the hemisphere SSGI missed — the forward pass already replaced the hit
                // share's ambient/IBL with measured bounce, so AO there would count occlusion twice.
                let ssgiOcclusionTexture = ssgiOutputForPost != nil ? ssgiPass.injectionTexture : nil
                var aoWorldParams = rasterFrameSnapshot.settings.ambientOcclusion.gpuWorldParams(
                    projectionMatrix: rasterFrameSnapshot.camera.projectionMatrix)
                aoWorldParams.w = ssgiOcclusionTexture != nil ? 1 : 0
                let separateForeground = context.oitComposedIntoScene && ambientOcclusionSettings.isEnabled
                var depthParams = ambientOcclusionSettings.gpuDepthParams(
                    projectionMatrix: rasterFrameSnapshot.camera.projectionMatrix)
                depthParams.w = separateForeground ? 1 : 0
                // Dedicated AO texture active this frame (reduced estimate and/or denoise) → composite
                // reads/upsamples it; otherwise mode 0 keeps the inline full-resolution estimate. At
                // resolutionScale 1 the "upsample" is a texel-aligned identity read.
                var aoUpsampleParams = rasterFrameSnapshot.settings.ambientOcclusion.gpuUpsampleParams(
                    reducedActive: usesDedicatedAO)
                aoUpsampleParams.z = inputs.restingResolutionShare
                let postUniforms = GPURasterPostUniforms(
                    tintAndSaturation: rasterFrameSnapshot.settings.colorGrading.gpuTintAndSaturation,
                    gradeParams: rasterFrameSnapshot.settings.colorGrading.gpuParams,
                    aoParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuParams,
                    bloomParams: rasterFrameSnapshot.settings.bloom.gpuParams,
                    bloomOptions: rasterFrameSnapshot.settings.bloom.gpuOptions,
                    aoWorldParams: aoWorldParams,
                    aoDepthParams: depthParams,
                    aoUpsampleParams: aoUpsampleParams,
                    aoTechniqueParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuTechniqueParams(
                        temporalFrame: temporalDitherFrame),
                    // HDR ordering: the scene color is scene-referred HDR — the composite applies
                    // exposure + tone mapping at the end (after AO/bloom, before grade). `w` carries
                    // the output-dither amplitude, which is independent of the deferral: `.zero`
                    // (no deferral, no dither) keeps the classic composite byte-identical.
                    viewTransformParams: hdrOrderingActive
                        ? SIMD4<Float>(1,
                                       rasterFrameSnapshot.settings.exposure,
                                       Float(rasterFrameSnapshot.settings.toneMappingMode.rawValue),
                                       outputDitherAmplitude)
                        : SIMD4<Float>(0, 0, 0, outputDitherAmplitude),
                    // Vignette: neutral (intensity 0) by default → byte-identical.
                    vignette: rasterFrameSnapshot.settings.colorGrading.gpuVignette
                )
                // With HDR ordering, OIT was already composed into the scene color before the TAA
                // resolve. Bloom must not add the layer twice. AO still reads it to isolate the
                // opaque contribution for occlusion. The display-referred path (and
                // the fallback when the compose pass could not encode) keeps the classic compose.
                let postOITTargets = usesWeightedOIT && !context.oitComposedIntoScene
                    ? context.oitTargets
                    : nil
                let bloomTexture = rasterFrameSnapshot.settings.bloom.usesMipChain
                    ? rasterPostProcessPass.encodeBloomMipChain(
                        sceneColorTexture: graphSceneColor,
                        weightedOITTargets: postOITTargets,
                        drawableSize: CGSize(width: postTarget.width, height: postTarget.height),
                        postUniforms: postUniforms,
                        commandBuffer: cmd)
                    : nil
                if !rasterPostProcessPass.render(
                    sceneColorTexture: graphSceneColor,
                    drawableTexture: postTarget,
                    weightedOITTargets: separateForeground ? context.oitTargets : postOITTargets,
                    depthTexture: rasterPostDepthTexture,
                    bloomTexture: bloomTexture,
                    ambientOcclusionTexture: usesDedicatedAO
                        ? (aoDenoiseActive
                            ? context.ambientOcclusionDenoised
                            : (aoTemporalActive ? context.ambientOcclusionTemporal : context.ambientOcclusion))
                        : nil,
                    screenSpaceGITexture: ssgiOcclusionTexture,
                    postUniforms: postUniforms,
                    commandBuffer: cmd
                ) {
                    context.pipelineFailure = .failedRenderEncoding
                }
            }

            // Render scale: upscale the reduced post output to the full-resolution drawable. Reuses the
            // Reduced-resolution composite (bilinear, source-over into the cleared drawable), which
            // fills the whole drawable — so editor chrome (foreground + grid/gizmo/selection/overlays)
            // then draws crisp at full resolution on top. This is the single scene/chrome resolution
            // boundary: scene + post reduced, everything after it full-res.
            if let scaledPostOutputResource {
                graph.addPass("rasterScaleUpscale", reads: [scaledPostOutputResource], writes: [drawableResource, worldColorCompleteResource]) {
                    guard context.pipelineFailure == nil else { return }
                    guard let graphScaledPostOutput = context.scaledPostOutput,
                          let drawableTexture = context.drawableTexture else {
                        context.pipelineFailure = .failedRenderEncoding
                        return
                    }
                    if let upscale = inputs.temporalUpscale, context.unresolvedSceneColor != nil,
                       let motion = velocityPass.motionTexture,
                       let depth = velocityPass.depthTexture,
                       let upscaled = passes.rasterTemporalUpscaler.encode(
                           MetalRasterTemporalUpscaler.Frame(
                               color: graphScaledPostOutput, depth: depth, motion: motion, jitter: upscale.jitter),
                           commandBuffer: cmd) {
                        reducedResolutionCompositePass?.encode(
                            source: upscaled,
                            sourceDepth: upscaled,
                            fullDepth: upscaled,
                            target: drawableTexture,
                            filter: .bilinear,
                            depthSigma: 0.01,
                            clearsTarget: true,
                            ditherAmplitude: inputs.outputDithering
                                ? MetalRenderer.outputDitherAmplitude(for: drawableTexture.pixelFormat) : 0,
                            commandBuffer: cmd
                        )
                        statsBox.stats.usedTemporalRasterUpscaling = true
                        return
                    }
                    // The reduced output is opaque (alpha 1 from the post pass), so a bilinear magnify
                    // covers the whole drawable: it composites over a clear, in one pass.
                    // `.bilinear`: a plain magnify of the fully-covered reduced image (no depth edges to
                    // preserve — the whole frame is the "shell"). Depth textures are unread for bilinear.
                    reducedResolutionCompositePass?.encode(
                        source: graphScaledPostOutput,
                        sourceDepth: graphScaledPostOutput,
                        fullDepth: graphScaledPostOutput,
                        target: drawableTexture,
                        filter: .bilinear,
                        depthSigma: 0.01,
                        clearsTarget: true,
                        commandBuffer: cmd
                    )
                }
            }
        }

        // Debug buffer visualization: the frame rendered its normal shaded
        // pipeline — that is what produced the buffer — and this node replaces the presented image with
        // the selected target. Placed after the composite (and after the render-scale upscale, so it
        // always writes the full-resolution drawable) and before the foreground/chrome nodes, which stay
        // visible on top. Not added at all for shading modes, so the default frame is unchanged.
        let debugBufferView = rasterFrameSnapshot.settings.debugViewMode
        if debugBufferView.isBufferVisualization {
            graph.addPass("debugBufferView", reads: [worldColorCompleteResource], writes: [drawableResource]) {
                guard context.pipelineFailure == nil, let drawableTexture = context.drawableTexture else { return }
                let source: MTLTexture?
                switch debugBufferView {
                case .velocity: source = velocityPass.motionTexture
                case .screenSpaceGI: source = ssgiPass.injectionTexture
                case .screenSpaceReflections: source = passes.screenSpaceReflectionPass.reflectionTexture
                case .rayTracedShadowMask: source = context.forwardShadows.rtShadowMaskTexture
                default: source = nil
                }
                // No target (the inspected feature is off, or its pass did not encode) → leave the
                // composited image and report the view as unavailable, rather than presenting a shaded
                // frame the user would read as buffer contents.
                guard let source, rasterPostProcessPass.encodeDebugBufferView(
                    mode: debugBufferView,
                    source: source,
                    maxDisplayedMotionPixels: MetalRenderer.debugVelocityDisplayScalePixels,
                    drawableTexture: drawableTexture,
                    commandBuffer: cmd
                ) else {
                    statsBox.stats.unavailableDebugBufferView = debugBufferView
                    return
                }
            }
        }

        if drawsForegroundLayer, let foregroundCompleteResource {
            graph.addPass("foreground", reads: [worldColorCompleteResource], writes: [drawableResource, foregroundCompleteResource]) {
                guard context.pipelineFailure == nil else { return }
                guard let drawableTexture = context.drawableTexture else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                // HDR ordering: the foreground layer draws into the display-referred drawable
                // *after* the post tone map, so its writers must tone-map inline — clear the
                // frame-uniform deferral flag for this encode only.
                var foregroundFrameUniforms = context.frameUniforms!
                foregroundFrameUniforms.viewTransformOptions = .zero
                guard MetalRenderer.encodeForegroundLayer(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: foregroundFrameUniforms,
                    drawableTexture: drawableTexture,
                    drawableSize: drawableSize,
                    depthTexture: foregroundDepthTexture,
                    forwardPass: foregroundForwardPass,
                    pipeline: foregroundPipeline,
                    transparentPipeline: foregroundTransparentPipeline,
                    environment: context.forwardEnvironment,
                    shadows: context.forwardShadows,
                    options: context.forwardOptions,
                    precomputedTileBindings: context.lightTiles,
                    frameSlot: frameSlot,
                    commandBuffer: cmd,
                    stats: &statsBox.stats
                ) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
            }
        }

        let chromeInputResource = foregroundCompleteResource ?? worldColorCompleteResource

        // Render scale: a full-drawable-size depth-only pre-pass so editor chrome depth-tests at full
        // resolution over the upscaled scene (mirrors the path-tracer preview's chrome-depth prelude —
        // the reduced scene depth would be the wrong size for the full-res chrome attachments). Runs
        // after the upscale (reads worldColorComplete for ordering) and before editor chrome.
        //
        // It redraws the scene's geometry at the full size, so it does only what this frame's chrome
        // depth-tests: nothing for no chrome, a cleared attachment for chrome that draws on top.
        let chromeDepthUse = usesRasterRenderScale
            ? passes.editorChromeDepthUse(settings: rasterFrameSnapshot.settings)
            : .none
        var chromeDepthResource: RenderGraph.ResourceHandle?
        if chromeDepthUse != .none, let chromeDepthTexture, let forwardDepthOnlyPipeline {
            let resource = graph.declareTransient("chromeDepthPrepass")
            chromeDepthResource = resource
            graph.addPass("chromeDepthPrepass", reads: [worldColorCompleteResource], writes: [resource]) {
                guard context.pipelineFailure == nil else { return }
                let depthDescriptor = MTLRenderPassDescriptor()
                depthDescriptor.depthAttachment.texture = chromeDepthTexture
                depthDescriptor.depthAttachment.loadAction = .clear
                depthDescriptor.depthAttachment.storeAction = .store
                depthDescriptor.depthAttachment.clearDepth = 1.0
                guard let depthEncoder = cmd.makeRenderCommandEncoder(descriptor: depthDescriptor) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                if chromeDepthUse == .depthTested {
                    var depthPrepassFrameU = context.frameUniforms!
                    forwardPass.encodeDepthPrepass(
                        snapshot: rasterFrameSnapshot,
                        frameUniforms: &depthPrepassFrameU,
                        pipeline: forwardDepthOnlyPipeline,
                        cutoutPipeline: forwardDepthOnlyCutoutPipeline,
                        viewportSize: drawableSize,
                        encoder: depthEncoder,
                        stats: &statsBox.stats,
                        frameSlot: frameSlot
                    )
                }
                depthEncoder.endEncoding()
            }
        }

        // Chrome depth-tests against the full-size prepass depth under render scale (only when the
        // prepass actually ran — else draw chrome depth-less rather than against an unfilled texture),
        // otherwise the native forward depth. Foreground keeps its own full-size cleared depth either way.
        let chromeDepth = usesRasterRenderScale
            ? (chromeDepthResource != nil ? chromeDepthTexture : nil)
            : postForwardDepth
        // Order chrome after the last drawable writer (foreground → upscale/post) for colour, and after
        // the chrome-depth prepass (render scale) for its depth attachment.
        let chromeReads = [chromeInputResource] + [chromeDepthResource].compactMap { $0 }
        graph.addPass("editorChrome", reads: chromeReads, writes: [drawableResource]) {
            guard context.pipelineFailure == nil else { return }
            guard let drawableTexture = context.drawableTexture else {
                context.pipelineFailure = .failedRenderEncoding
                return
            }
            passes.encodeEditorChrome(
                snapshot: rasterFrameSnapshot,
                frameUniforms: context.frameUniforms,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableTexture: drawableTexture,
                depthTexture: chromeDepth,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                stats: &statsBox.stats
            )
        }

        // Compile first so the transient pool can realise the planned slots, then bind the
        // graph-owned intermediate textures before executing the pass closures.
        do {
            let plan = try graph.compile()
            let slotTextures = graphTransientPool.textures(for: plan.slotDescriptors)
            if !plan.slotDescriptors.isEmpty && slotTextures == nil {
                MetalRenderer.logger.error(
                    "Transient texture pool failed to allocate \(plan.slotDescriptors.count) frame intermediates"
                )
                statsBox.stats.frameStatus = .failedTransientAllocation
                return nil
            }
            func resolve(_ handle: RenderGraph.ResourceHandle?) -> MTLTexture? {
                guard let handle,
                      let slot = plan.transientSlots[handle],
                      let slotTextures,
                      slot < slotTextures.count else { return nil }
                return slotTextures[slot]
            }
            context.sceneColor = resolve(sceneColorResource)
            context.scaledPostOutput = resolve(scaledPostOutputResource)
            context.refraction = resolve(refractionResource)
            context.reducedColor = resolve(reducedColorResource)
            context.reducedDepth = resolve(reducedDepthResource)
            context.volumetricScatter = resolve(volumetricScatterResource)
            context.volumetricDepth = resolve(volumetricDepthResource)
            context.ambientOcclusion = resolve(ambientOcclusionResource)
            context.ambientOcclusionTemporal = resolve(ambientOcclusionTemporalResource)
            context.ambientOcclusionDenoised = resolve(ambientOcclusionDenoisedResource)
            if let accumulation = resolve(oitAccumulationResource),
               let revealage = resolve(oitRevealageResource) {
                context.oitTargets = MetalRasterPostProcessPass.WeightedOITTargets(
                    accumulationTexture: accumulation,
                    revealageTexture: revealage
                )
            }
            // Standalone blit timestamps cannot attribute asynchronous pass execution. Execute the
            // graph without profiling encoders; absent pass timings mean unavailable, not zero work.
            return MetalFrameGraphBuilder.CompiledFrameGraph(graph: graph, plan: plan) {
                graph.execute(plan)
            }
        } catch {
            MetalRenderer.logger.error("Render graph compile failed: \(error)")
            context.pipelineFailure = .failedRenderGraphCompile
            return nil
        }
    }
}
