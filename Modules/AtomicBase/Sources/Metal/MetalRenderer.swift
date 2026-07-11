//
//  MetalRenderer.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import MetalKit
import OSLog
import QuartzCore

/// Errors thrown while creating or configuring the Metal renderer.
public enum MetalRendererError: Error {
    case deviceInitFailed
    case functionNotFound(String)
    case invalidShaderMaterialDefinition(String)
    /// `setEnvironmentCubemap(_:sourceURL:)` was given a texture whose `textureType` is not `.typeCube`.
    case environmentTextureNotCube(MTLTextureType)
}

/// Metal-backed implementation of ``Renderer``.
///
/// `MetalRenderer` owns the GPU device, render passes, resource caches, and realtime/still render
/// entry points. Live view calls are main-actor isolated for AppKit/MetalKit compatibility; the
/// completion-based realtime path may encode supported work on the render worker.
@MainActor
public final class MetalRenderer: @MainActor Renderer {
    private static let logger = AtomicLog.logger("MetalRenderer")

    /// Whether main scene geometry should be rendered as wireframe.
    public var isWireframeModeEnabled = false
    /// Active renderer mode for live frames.
    public var renderMode: RendererMode
    /// Backend used by realistic/path-traced preview rendering.
    public var pathTracerBackend: RayTracingBackend
    private var pathTracerMaximumDimensionStorage: Int
    /// Maximum output dimension used by progressive path-traced preview rendering.
    public var pathTracerMaximumDimension: Int {
        get { pathTracerMaximumDimensionStorage }
        set {
            let sanitizedDimension = max(32, newValue)
            guard sanitizedDimension != pathTracerMaximumDimensionStorage else { return }
            pathTracerMaximumDimensionStorage = sanitizedDimension
            pathTracerCoordinator.setMaximumDimension(sanitizedDimension)
        }
    }
    /// MSAA sample count for the realtime raster viewport. Runtime-settable: assigning it clamps to the
    /// nearest device-supported value in `{1, 2, 4}` and reconfigures the MSAA pipelines/targets live (a
    /// resize-style reconfigure — the forward pass's multisample pipelines are rebuilt and the resolved
    /// depth target re-allocated). `4` (the default where supported) is byte-identical to the historical
    /// hardcoded output. The offscreen still (`renderImage`) path is unaffected — it always renders
    /// single-sample + supersampled.
    ///
    /// - Note: The getter returns the *active* (clamped) value, which may differ from a just-assigned
    ///   unsupported value. Applied on the next live frame; assigning the current value is a no-op.
    public var rasterSampleCount: Int {
        get { sampleCount }
        set { setRasterSampleCount(newValue) }
    }
    /// Realtime-raster render scale in `0.5...1`, clamped on assignment. When `< 1`, the opaque/forward
    /// and raster post passes (depth/SSAO/fog/tonemap) render into a `scale × native` HDR target that is
    /// then upscaled to the full-resolution drawable; editor chrome (grid/gizmo/selection/overlays/
    /// handles) still draws at full drawable resolution on top, so it stays crisp. `1` (default) is
    /// byte-identical to native rendering. The offscreen still (`renderImage`) path always renders
    /// full-resolution and ignores this. Takes effect on the next live frame; no pipeline rebuild.
    public var rasterResolutionScale: Float {
        get { rasterResolutionScaleStorage }
        set { rasterResolutionScaleStorage = max(0.5, min(1, newValue)) }
    }
    /// Active debug visualization mode.
    public var debugViewMode: RendererDebugViewMode
    /// Optional quality preset applied to path-tracer and shadow settings when assigned.
    public var qualityPreset: RendererQualityPreset? {
        didSet {
            guard let qualityPreset else { return }
            let settings = qualityPreset.settings
            pathTracerSettings = settings.pathTracerSettings
            shadowSettings = settings.shadowSettings
        }
    }
    /// Quality settings used by progressive path-traced preview rendering.
    public var pathTracerSettings: RendererPathTracerSettings {
        didSet {
            pathTracerSettings = pathTracerSettings.sanitized()
            pathTracerCoordinator.setQualitySettings(pathTracerSettings)
        }
    }
    /// Exposure multiplier applied during tone mapping.
    public var exposure: Float
    /// Tone mapping operator applied to rendered color.
    public var toneMappingMode: RendererToneMappingMode
    /// Raster look/effect settings grouped out of the god-object. Pure value
    /// data; the sanitizing forwarders below preserve the exact historical assign-time clamp and the
    /// public API. Internal reads (`self.fog`, `bloom`, …) resolve through those forwarders unchanged.
    private var lookSettings = RendererLookSettings()
    /// Atmospheric distance fog applied in the forward pass (also affects raster stills). Sanitized
    /// on assignment; default disabled.
    public var fog: RendererFogSettings {
        get { lookSettings.fog }
        set { lookSettings.fog = newValue.sanitized() }
    }
    /// Participating media / volumetric light scattering. Sanitized on assignment; default disabled.
    public var volumetric: RendererVolumetricSettings {
        get { lookSettings.volumetric }
        set { lookSettings.volumetric = newValue.sanitized() }
    }
    /// Planetary atmospheric scattering (Rayleigh/Mie). Sanitized on assignment; default disabled.
    public var atmosphere: RendererAtmosphereSettings {
        get { lookSettings.atmosphere }
        set { lookSettings.atmosphere = newValue.sanitized() }
    }
    /// Light-source visual (disc + glare) for the primary directional light. Sanitized on assignment;
    /// default disabled.
    public var lightVisual: RendererLightVisualSettings {
        get { lookSettings.lightVisual }
        set { lookSettings.lightVisual = newValue.sanitized() }
    }
    /// Live raster bloom controls. Sanitized on assignment; defaults preserve the historical bloom.
    public var bloom: RendererBloomSettings {
        get { lookSettings.bloom }
        set { lookSettings.bloom = newValue.sanitized() }
    }
    /// Final-image color grading applied in the raster post pass. Sanitized on assignment; default
    /// identity/disabled.
    public var colorGrading: RendererColorGradeSettings {
        get { lookSettings.colorGrading }
        set { lookSettings.colorGrading = newValue.sanitized() }
    }
    /// Live raster screen-space ambient occlusion. Sanitized on assignment; default disabled.
    public var ambientOcclusion: RendererAmbientOcclusionSettings {
        get { lookSettings.ambientOcclusion }
        set { lookSettings.ambientOcclusion = newValue.sanitized() }
    }
    /// Realtime raster specular anti-aliasing. Sanitized on assignment; default enabled.
    public var specularAntialiasing: RendererSpecularAntialiasingSettings {
        get { lookSettings.specularAntialiasing }
        set { lookSettings.specularAntialiasing = newValue.sanitized() }
    }
    /// Anti-aliasing technique for the realtime raster viewport. Sanitized on
    /// assignment. `.msaa(n)` (default `4`) keeps the historical multisampled pipeline and routes
    /// `n` through ``rasterSampleCount``; `.temporal` renders single-sample with a jittered
    /// projection and resolves against reprojected history (TAA replaces MSAA while on).
    /// Switching modes invalidates the temporal history. The offscreen still path ignores this.
    public var antiAliasing: RendererAntiAliasingSettings {
        get { antiAliasingStorage }
        set {
            let sanitized = newValue.sanitized()
            let modeChanged = sanitized.mode != antiAliasingStorage.mode
            antiAliasingStorage = sanitized
            if case .msaa(let samples) = sanitized.mode, samples != sampleCount {
                setRasterSampleCount(samples)
            }
            if modeChanged {
                invalidateTemporalAAHistory()
            }
        }
    }
    private var antiAliasingStorage: RendererAntiAliasingSettings
    /// Raster global-illumination approximations. Sanitized on assignment.
    /// ``RendererGlobalIlluminationSettings/screenSpaceGI`` gathers one-bounce diffuse GI from the
    /// TAA-resolved HDR scene color and injects it into the forward indirect-diffuse term —
    /// requires ``RendererAntiAliasingMode/temporal`` (no-op under MSAA; documented in the settings
    /// type). Default all-off keeps output byte-identical. Toggling the SSGI enable invalidates its
    /// history so a re-enable never reprojects stale bounce light. The offscreen still path
    /// ignores this.
    public var globalIllumination: RendererGlobalIlluminationSettings {
        get { globalIlluminationStorage }
        set {
            let sanitized = newValue.sanitized()
            let enableChanged = sanitized.screenSpaceGI.isEnabled != globalIlluminationStorage.screenSpaceGI.isEnabled
            globalIlluminationStorage = sanitized
            if enableChanged {
                // Deferred to frame top: calling into `ssgiPass` from this setter races a worker
                // frame that may be encoding SSGI off-main. TAA already defers the same way via
                // `taaHistoryInvalidationPending`; this closes the matching SSGI/PT inconsistency.
                ssgiHistoryInvalidationPending = true
            }
        }
    }
    private var globalIlluminationStorage = RendererGlobalIlluminationSettings()
    /// Position in the TAA jitter sequence; advances once per live raster frame while TAA is on.
    private var taaFrameIndex: UInt32 = 0
    /// Bounded convergence window for the on-demand keepalive: re-armed to
    /// ``taaSettleFrameCount`` whenever TAA history restarts converging (camera/content motion,
    /// invalidation), decremented once per rendered static frame, and reported through
    /// ``wantsContinuousRendering`` while nonzero — *genuine pending work*, never a bare
    /// in-flight flag (the on-demand idle contract).
    private var taaSettleFramesRemaining = 0
    /// Frames TAA needs to converge after a discontinuity: one full jitter cycle plus the
    /// ≈10-frame feedback time constant at the default 0.9.
    private static let taaSettleFrameCount = 12
    /// HDR ordering: the scene-color transient's format while the HDR pipeline is active
    /// (TAA/SSGI) — scene-referred linear HDR, precise enough for temporal accumulation. The
    /// display-referred path keeps `configuration.colorPixelFormat` unchanged.
    nonisolated static let hdrSceneColorFormat: MTLPixelFormat = .rgba16Float
    /// Previous frame's unjittered view-projection, for the settle logic's "did the camera move"
    /// check (compared before jitter so jitter itself never re-arms the window).
    private var taaPreviousViewProjection: Matrix4x4?
    /// Previous frame's camera position, for the teleport heuristic.
    private var taaPreviousCameraPosition: Vector3?
    /// Scene identity of the last TAA frame; a different scene object invalidates history.
    private var taaSceneIdentity: ObjectIdentifier?
    /// Whether TAA actually encoded last frame (used to invalidate history when TAA is
    /// temporarily bypassed, e.g. by a debug view, so stale history never reprojects).
    private var taaWasActiveLastFrame = false
    /// Deferred history invalidation, applied at the top of the next frame — the passes must not
    /// be mutated from a setter while a worker frame may still be encoding them.
    private var taaHistoryInvalidationPending = false
    /// Deferred SSGI-history invalidation from a `globalIllumination` enable toggle, applied at frame
    /// top for the same reason as ``taaHistoryInvalidationPending``: a setter must not touch
    /// ``ssgiPass`` while a worker frame may be encoding it off-main.
    private var ssgiHistoryInvalidationPending = false
    /// When set, the live frame path renders into this renderer-owned offscreen texture instead of a
    /// view drawable (the ``renderAccumulatedImage(scene:camera:size:frames:)`` path): the frame skips
    /// drawable acquisition, binds this texture into the drawable slots, and commits without
    /// presenting. Only ever set around synchronous frames (no worker frame in flight).
    private var accumulatedStillTarget: MTLTexture?
    /// One-shot latch for the "multiple directional lights request shadows" diagnostics warning;
    /// re-arms when the scene drops back to a single casting directional.
    private var warnedDirectionalShadowOversubscription = false

    /// Requests a raster temporal-AA history restart (velocity tracking + resolve accumulation),
    /// applied safely at the start of the next live frame.
    private func invalidateTemporalAAHistory() {
        taaHistoryInvalidationPending = true
    }

    /// Test seam: the current SSGI injection texture (last completed frame's accumulated,
    /// full-resolution bounce irradiance + confidence), or `nil` when SSGI has produced no output
    /// since the last invalidation. Not used on the render path.
    func screenSpaceGIInjectionTextureForTesting() -> MTLTexture? {
        ssgiPass.injectionTexture
    }

    /// Test seam: whether a `globalIllumination` enable toggle deferred its SSGI-history reset to the
    /// next frame top (the fixed, race-free path) instead of mutating ``ssgiPass`` from the setter.
    var ssgiHistoryInvalidationIsPendingForTesting: Bool { ssgiHistoryInvalidationPending }
    /// Realtime raster foreground mesh layer settings.
    public var foregroundLayer: RendererForegroundLayerSettings
    /// Optional shader-generated viewport grid settings.
    public var viewportGrid: RendererViewportGridSettings?
    /// Optional editor/helper overlay settings composited over the scene.
    public var viewportOverlays: RendererViewportOverlaySettings?
    /// Optional manipulation-handle set drawn as screen-space editor chrome (see ``HandleSet``). `nil`
    /// (default) draws no handles and is byte-identical to the no-handle path.
    public var handles: HandleSet?
    /// Optional selected-object outline settings.
    public var objectOutlines: RendererObjectOutlineSettings?
    /// Optional HDR environment texture. When set, it replaces the procedural sky as the background
    /// and drives environment IBL.
    ///
    /// Accepts either an **equirectangular** 2D texture (load via
    /// `TextureLoader.loadEquirectangularEnvironment`) or a 6-face **cubemap** (`.typeCube`). The kind
    /// is detected from `textureType`: a cubemap is sampled directly by view direction — crisp, with no
    /// pole/seam distortion — which is the recommended format for close, zoomable backdrops. Prefer
    /// ``setEnvironmentCubemap(_:sourceURL:)`` for the cube case so the type is validated at the call
    /// site. `rgba16Float`/`rgba32Float` sources are accepted for HDR range.
    public var environmentTexture: MTLTexture? {
        get { environmentCoordinator.environmentTexture }
        set { environmentCoordinator.environmentTexture = newValue }
    }
    /// Directory used to cache generated IBL textures for the current environment.
    public var environmentCacheDirectory: URL? {
        get { environmentCoordinator.cacheDirectory }
        set { environmentCoordinator.cacheDirectory = newValue }
    }
    public var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState {
        environmentCoordinator.preparationState
    }
    /// Intensity multiplier for environment lighting and background contribution.
    public var environmentIntensity: Float {
        get { environmentCoordinator.intensity }
        set { environmentCoordinator.intensity = newValue }
    }
    /// Screen-space reflection settings for the live raster post pipeline. Disabled by default; enabling
    /// it adds a G-buffer prepass and a ray-march reflection pass.
    ///
    /// Re-sanitized on every assignment so direct member mutation (e.g.
    /// `renderer.screenSpaceReflection.stepCount = 1_000_000`) cannot push out-of-range values into the
    /// shader. (Assigning within `didSet` does not re-trigger the observer.)
    public var screenSpaceReflection = RendererScreenSpaceReflectionSettings() {
        didSet { screenSpaceReflection = screenSpaceReflection.sanitized() }
    }
    /// Shadow-map quality and enablement settings.
    ///
    /// The local-light shadow budgets (`maxPointShadowLights`/`maxSpotShadowLights`) are init-time:
    /// the cube/spot shadow arrays and slot-assignment state were allocated at the budgets the
    /// renderer was created with (`RenderConfiguration.shadowSettings`), so assignments here keep
    /// those values (the setter normalizes the budget fields back to the active budgets).
    public var shadowSettings: RendererShadowSettings {
        didSet {
            let previousMapSize = oldValue.mapSize
            let previousSpotMapSize = oldValue.spotShadowMapSize
            var sanitized = shadowSettings.sanitized()
            sanitized.maxPointShadowLights = pointShadowPass.maxLights
            sanitized.maxSpotShadowLights = spotShadowPass.maxLights
            shadowSettings = sanitized
            if shadowSettings.mapSize != previousMapSize {
                shadowPass.updateMapSize(shadowSettings.mapSize, cascadeCount: shadowSettings.cascadeCount)
            }
            if shadowSettings.spotShadowMapSize != previousSpotMapSize {
                spotShadowPass.updateResolution(shadowSettings.spotShadowMapSize)
            }
        }
    }
    /// Whether expensive per-frame memory/cache diagnostics are collected.
    public var collectsDetailedStats = false
    /// Whether per-pass GPU timing is sampled for realtime raster frames
    /// (``RendererStats/passTimingsMilliseconds``). Assigning `true` only samples when the device
    /// actually supports timestamp counter sampling (``passTimingSampler`` is non-`nil`); otherwise it
    /// is a no-op and the buckets stay empty. Off (the default) is byte-identical to before this feature.
    public var collectsPassTimings = false
    /// Live frame statistics from the most recently published frame. Backed by
    /// ``MetalFrameStatsRecorder``, which owns the per-frame begin/skip/finalize/publish transitions.
    public var stats: RendererStats {
        get { statsRecorder.stats }
        set { statsRecorder.publish(newValue) }
    }
    private let statsRecorder = MetalFrameStatsRecorder()
    /// Internal deterministic A/B and emergency fallback switch. Captured into each immutable raster
    /// frame snapshot before worker encoding; production defaults to the instanced path.
    var usesInstancedMeshDrawing = true
    /// Test/diagnostic seam for the most recent synchronous raster still. Offscreen output does not
    /// publish the live stats row, so parity tests read its exact physical/logical draw counters here.
    private(set) var lastOffscreenRasterStats = RendererStats()
    /// Encode live raster frames on the render worker when the host uses the completion-based render
    /// entry point (e.g. `SceneRuntime`/`RenderLoop`). Direct `render(scene:)` calls remain
    /// synchronous for source-compatible host behavior. Enabled by default; disable as an escape hatch
    /// while validating off-main rendering on a host app.
    public var usesAsyncRenderWorker = true
    /// Acquire the live drawable **late** — after the frame's snapshot, resource
    /// preparation, plan, and graph build have succeeded — instead of eagerly at the top of the frame.
    /// Enabled by default: it holds the scarce CoreAnimation drawable for the shortest possible window
    /// (Apple's late-acquisition guidance), reducing main-thread stalls when the GPU falls behind. Set
    /// false to restore the pre-step-3 eager acquisition as a fallback for one release.
    ///
    /// - Note: This flag governs *when* the drawable is acquired. ``usesWorkerDrawableAcquisition``
    ///   governs *where* (main actor vs. render worker).
    public var usesLateDrawableAcquisition: Bool {
        get { framePacer.usesLateDrawableAcquisition }
        set { framePacer.usesLateDrawableAcquisition = newValue }
    }
    /// Acquire the live drawable **on the render worker** via
    /// `CAMetalLayer.nextDrawable()`, immediately before the drawable-writing passes, so it is born on
    /// the worker and never crosses a thread boundary. Enabled by default. Applies only to async live
    /// raster frames (``usesAsyncRenderWorker``) rendered with ``usesLateDrawableAcquisition`` on; the
    /// synchronous live path and the offscreen still path always acquire on the caller thread.
    ///
    /// Set false to restore main-actor acquisition (the drawable is acquired on main before the worker
    /// body runs, then presented on the worker) as a one-release fallback if a host hits a
    /// layer-thread-affinity regression on a beta OS.
    ///
    /// - Note: Worker-side acquisition is only reachable with ``usesLateDrawableAcquisition`` on; with it
    ///   off the drawable is acquired eagerly on main regardless of this flag.
    public var usesWorkerDrawableAcquisition: Bool {
        get { framePacer.usesWorkerDrawableAcquisition }
        set { framePacer.usesWorkerDrawableAcquisition = newValue }
    }
    /// Build the forward per-tile light lists on the GPU (compute) — the default — instead of on the
    /// CPU; set false to fall back to CPU tiling. Validated visually identical to the CPU path with a
    /// large CPU saving on many-light scenes (e.g. ~21 ms → ~8 ms CPU, 40 → 60 fps at 59 lights).
    /// Applies in the graph backend's forward pass.
    public var useGPULightTiling = true
    /// Frustum-cull point/spot lights whose influence range can't reach the camera frustum (skips
    /// their shading and downstream shadow work) — the default. Set false to disable. Directional
    /// lights are never culled. Culls by influence reach (range box vs frustum), not source
    /// visibility, so a light behind the camera that still lights the view is kept; only lights whose
    /// reach is entirely outside the frustum are dropped (they cannot affect any visible pixel).
    public var cullsLightsOutsideFrustum = true
    /// Drive per-frame scene collection from a persistent spatial index (rebuilt only when scene
    /// content changes) instead of walking the scene graph every frame. Identical output to the graph
    /// walk; enabled by default for realtime renderer collection.
    public var useSpatialIndex = true
    /// Test/diagnostic switch (see ``SceneRenderCollector``): when `false`, a transform-only frame
    /// rebuilds the spatial index instead of incrementally updating + refitting it. Used by
    /// `ScaleBaselineTests` for a same-session incremental-vs-rebuild A/B; production leaves it `true`.
    var incrementalIndexUpdatesEnabled = true
    /// Build the GPU Hi-Z depth pyramid each frame. Requires the render-graph backend and supports
    /// conservative previous-frame visibility culling.
    public var buildsHiZPyramid = true
    /// Previous-frame GPU Hi-Z visibility culling. Enabled by default: the renderer skips opaque
    /// main-layer draws only when the conservative safety gate proves the view, scene content,
    /// transforms, mesh revisions, and material depth policy are unchanged.
    public var usesHiZVisibilityCulling = true
    /// Reuse a point light's cube shadow map across frames while the light and the shadow casters are
    /// unchanged (static-shadow caching) — the default — instead of re-rendering it every frame; set
    /// false to disable. Validated visually identical with a large CPU saving on static many-light
    /// scenes. A moved light or caster invalidates the affected map and re-renders it.
    public var cacheStaticShadows = true
    /// Whether asynchronous render resources are still being prepared.
    public var hasPendingRenderResources: Bool {
        renderMode == .pathTracer && pathTracerCoordinator.hasPendingRenderResources
    }

    /// Whether the renderer needs another frame even if the scene is otherwise unchanged.
    ///
    /// This must reflect *genuine pending work* (progressive/RT convergence, denoise/upscale), not the
    /// mere existence of an in-flight async worker frame. `renderWorker.hasAsyncFrameInFlight` describes
    /// the frame that *just ran* — and the async completion evaluates this flag while that frame is still
    /// marked in flight (its `didFinishOnMain` clears the flag only after the completion returns). Reading
    /// it here made every completion re-arm `RenderLoop`'s continuous-render window, so an on-demand
    /// realtime viewport rendered forever at rest with `usesAsyncRenderWorker` on. The worker's
    /// one-frame-in-flight coalescing is enforced separately by `renderFrame`'s in-flight guard, so it
    /// does not need this signal to drain.
    public var wantsContinuousRendering: Bool {
        guard renderMode == .pathTracer else {
            // Realtime: TAA convergence is the one genuine realtime keepalive — a *bounded*
            // settle window (`taaSettleFramesRemaining`, re-armed only by camera/content motion
            // or a history invalidation, decremented per rendered static frame). Once converged
            // it reads zero and the on-demand viewport idles; it is never derived from an
            // in-flight worker frame (which would keep the viewport awake forever).
            return antiAliasingStorage.isTemporal && taaSettleFramesRemaining > 0
        }
        // Keep driving frames while the progressive preview is still within its sampling budget (covers
        // denoise/upscale passes too). `.fixedSamples`/`.convergeTo` stop at a sample count; `.timeBudget`
        // stops once the current convergence has run for its wall-clock budget. A sample count of 0 means
        // no preview frame was produced yet, so there is nothing to converge.
        let elapsedMilliseconds = pathTracerConvergenceStartedAt.map { (CACurrentMediaTime() - $0) * 1000 }
        return pathTracerSettings.samplingBudget.wantsMoreSamples(
            sampleCount: stats.pathTracerSampleCount,
            convergenceElapsedMilliseconds: elapsedMilliseconds
        )
    }
    nonisolated static let maxShaderLights = 8
    nonisolated static let maxRasterForwardLights = 64
    /// Half-angle (radians) of the spot-like perspective projection an `.area` light's shadow-map
    /// fallback renders from the rect center (~69°). Wide enough to shadow the softbox's main
    /// throw; the rect's full emitting hemisphere cannot fit one perspective map, so geometry
    /// outside this cone is unshadowed by the fallback (documented approximation — `.rayTraced`
    /// is the accurate soft-shadow path for area lights).
    nonisolated static let areaShadowProjectionHalfAngle: Float = 1.2

    private static let maxLights = maxRasterForwardLights

    /// Shadow-stage plan for one frame. `internal` (not `private`) so ``MetalFrameGraphBuilder`` can
    /// carry it in its per-frame inputs; the type stays module-internal.
    struct ShadowStagePlan {
        var settings: RendererShadowSettings
        var pointLights: [MetalPointShadowPass.Light]
        var spotLights: [MetalSpotShadowPass.Light]
        var pointShadowSlices: [Int]
        var spotShadowSlices: [Int]
        var spotShadowNormalOffset: Float
        var spotShadowAreaRadii: SIMD4<Float>
        var needsShadowMeshes: Bool
        var cacheStaticShadows: Bool
    }

    /// Metal device used by all renderer resources.
    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    private let configuration: RenderConfiguration
    /// MSAA sample count for the live viewport (1 = disabled). The offscreen still render
    /// stays single-sample and relies on supersampling instead.
    ///
    /// Backs the public ``rasterSampleCount``. Runtime-settable: assigning ``rasterSampleCount``
    /// clamps to the nearest device-supported value in `{1, 2, 4}` and rebuilds the MSAA
    /// pipelines/targets. Read only on the main actor (the live frame path).
    private var sampleCount: Int
    /// Backs the public ``rasterResolutionScale`` (clamped to `0.5...1`). `1` renders the raster
    /// scene+post at native resolution (byte-identical to the historical path); `< 1` renders them at
    /// `scale × native` and upscales the result to the full-resolution drawable.
    private var rasterResolutionScaleStorage: Float

    private var downsamplePipeline: MTLRenderPipelineState?
    private var reducedResolutionCompositePass: MetalReducedResolutionCompositePass?
    /// Deferred reduced-resolution volumetric raymarch; composited back through
    /// `reducedResolutionCompositePass`. `nil` until the shader library is configured.
    private var volumetricPass: MetalVolumetricPass?
    /// Reduced-resolution SSAO estimate; reconstructed to full resolution by the post composite's
    /// bilateral upsample. `nil` until the shader library is configured.
    private var ambientOcclusionPass: MetalAmbientOcclusionPass?
    /// Ray-traced shadow mask pass. `nil` until the shader library is
    /// configured or on a device without hardware ray tracing.
    var rtShadowPass: MetalRTShadowPass?
    /// RT-shadows depth prepass target (renderer-owned, resized on demand); scene depth the RT-shadow
    /// compute pass reconstructs world position from. Built only when a ray-traced shadow light exists.
    var rtShadowDepthTexture: MTLTexture?
    /// Depth-only raster pipeline that fills the chrome depth buffer with real scene-geometry depth in
    /// the path-tracer viewport, so editor chrome occludes against rasterized depth like the raster path.
    var forwardDepthOnlyPipeline: MTLRenderPipelineState?
    /// Single-sample depth resolved from the MSAA forward pass, so the post-resolve passes
    /// (selection mask/outline, wire, overlays) keep their single-sample pipelines and depth.
    private var resolvedDepthTexture: MTLTexture?
    /// Renderer-owned full-drawable-size forward colour attachment for the native (full-scale) live
    /// raster path: the MSAA colour target the forward pass renders into (its
    /// resolve target is the drawable), or — single-sample — the colour attachment when the frame writes
    /// the drawable directly (in which case the drawable is the attachment texture, so this stays `nil`).
    /// Owning it here severs the live path's dependency on `MTKView.currentRenderPassDescriptor`, which
    /// bundled this attachment with the drawable and blocked worker-side `nextDrawable()`. Reused across
    /// frames; re-allocated when the drawable size or sample count changes. The render-scale path uses
    /// ``scaledForwardColorTexture`` instead.
    private var forwardColorTexture: MTLTexture?
    /// Renderer-owned full-drawable-size forward depth attachment for the native live raster path
    /// (paired with ``forwardColorTexture``). Replaces the view's depth attachment. Reused across frames;
    /// re-allocated when the drawable size or sample count changes.
    private var forwardDepthTexture: MTLTexture?
    /// Renderer-owned MSAA colour attachment used by the forward pass when the realtime render scale is
    /// `< 1` (`rasterResolutionScale`). At full scale the view's own drawable-tied MSAA colour attachment
    /// is used, so this stays `nil`. Reused across frames; re-allocated when the reduced size changes.
    private var scaledForwardColorTexture: MTLTexture?
    /// Renderer-owned reduced-size MSAA depth attachment for the render-scale path (paired with
    /// ``scaledForwardColorTexture``). `nil` at full scale.
    private var scaledForwardDepthTexture: MTLTexture?
    /// Reduced-size single-sample depth the render-scale MSAA forward pass resolves into (the analog of
    /// ``resolvedDepthTexture`` at the reduced size). `nil` at full scale or single-sample.
    private var scaledResolvedDepthTexture: MTLTexture?
    /// Full-drawable-size single-sample depth used only by the render-scale path so editor chrome
    /// (foreground layer, selection outline/wire, overlays) depth-tests at full resolution over the
    /// upscaled scene. Filled by a full-size depth-only pre-pass; `nil` at full scale (chrome then uses
    /// the native forward depth directly). Mirrors the path-tracer preview's chrome-depth prelude.
    private var scaledChromeDepthTexture: MTLTexture?
    /// Single-sample depth used only by the foreground layer after the world image is composed.
    private var foregroundDepthTexture: MTLTexture?
    /// Shader-readable forward depth target used as the conservative Hi-Z source. Under MSAA this keeps
    /// all samples so `MetalHiZPyramidPass` can max-resolve them instead of relying on sample0 depth.
    private var hiZForwardDepthTexture: MTLTexture?
    private static let maxFramesInFlight = 3
    /// Per-frame buffer slot reserved for synchronous offscreen renders (`renderImage`). Those encode
    /// on the main actor while previously committed live frames may still be executing on the GPU, so
    /// they must not rewrite a live frame's slot; they wait for completion before returning, so a
    /// single extra slot is never rewritten while its own GPU work is in flight.
    private static let offscreenFrameSlot = maxFramesInFlight
    /// Owns the frames-in-flight throttle, drawable-acquisition timing, and the live-frame submission
    /// policy. The synchronous offscreen path bypasses it.
    private let framePacer = MetalFramePacer(maxFramesInFlight: MetalRenderer.maxFramesInFlight)

    private weak var view: MTKView?
    private var library: MTLLibrary?
    // Accumulated in `Double`: `Float` accumulation
    // jitters after hours and freezes after days. Converted to `Float` at snapshot boundaries.
    private var time: Double = 0.0
    private var lastFrameTimestamp: CFTimeInterval?
    private let sceneRenderCollector: SceneRenderCollector
    private let resourceCache: MetalResourceCache
    private let materialBinder: MetalMaterialBinder
    let forwardPass: MetalForwardRenderPass
    private let shadowPass: MetalShadowPass
    private let pointShadowPass: MetalPointShadowPass
    private let spotShadowPass: MetalSpotShadowPass
    /// Sticky per-frame owners of the point/spot shadow slices (see `MetalShadowSlotAssigner`),
    /// sized at init from the configured shadow budgets.
    private var pointShadowSlotAssigner: MetalShadowSlotAssigner
    private var spotShadowSlotAssigner: MetalShadowSlotAssigner
    /// Snapshot of the active shadow configuration, refreshed each rendered frame for host diagnostics.
    public private(set) var shadowDiagnostics = ShadowDiagnostics()
    private let selectionOutlinePass: MetalSelectionOutlinePass
    private let selectionWirePass: MetalSelectionWirePass
    private let particlePass: MetalParticlePass
    private let screenSpaceReflectionPass: MetalScreenSpaceReflectionPass
    private let velocityPass: MetalVelocityPass
    private let temporalAAPass: MetalTemporalAAPass
    private let ssgiPass: MetalScreenSpaceGIPass
    private let viewportOverlayPass: MetalViewportOverlayPass
    private let rasterPostProcessPass: MetalRasterPostProcessPass
    /// Owns environment texture identity, IBL/LUT preparation, and the scene-managed background
    /// cubemap; the public `environment*` API forwards here.
    private let environmentCoordinator: MetalEnvironmentCoordinator
    private let hiZPyramidPass: MetalHiZPyramidPass
    private let hiZVisibilityPass: MetalHiZVisibilityPass
    private let hiZCullingCoordinator = MetalHiZCullingCoordinator(
        maxFramesInFlight: MetalRenderer.maxFramesInFlight)
    private let offscreenImageRenderer: MetalOffscreenImageRenderer
    let pathTracerCoordinator: MetalPathTracerCoordinator
    private let spatialUpscaler: MetalSpatialUpscaler
    private let temporalUpscaler: MetalTemporalUpscaler
    private let pathTracerPreviewDriver: MetalPathTracerPreviewDriver
    private var frameTiming = MetalFrameTiming()
    // Prune gating (M3): renderer caches are pruned only when they can actually contain stale
    // entries — scene identity/content changed or something new was uploaded this frame — instead
    // of filtering every cache every frame.
    // Weak: a dead scene's reused heap address must not masquerade as "same scene".
    private weak var lastPrunedScene: Scene?
    private var lastPrunedSceneContentRevision: UInt64?
    /// Baselines for cache-effectiveness counters that passes expose cumulatively rather than
    /// per-frame (the selection-wire and IBL passes). `finalizeFrameStats` diffs the pass's running
    /// total against these to publish a per-frame recompute count on `RendererStats`, then advances
    /// the baseline. Passes that already take `stats: inout` (mesh cache, point/spot shadows) increment
    /// their per-frame field directly and are not diffed here.
    private var lastFeatureEdgeExtractionCount = 0
    private let gpuFrameTime = MetalGPUFrameTimeStore()
    /// Parks the most recently completed realtime-raster frame's per-pass GPU timing buckets (one frame
    /// late, resolved off-main in the completion handler); read into `stats` by `finalizeFrameStats`.
    private let gpuPassTiming = MetalGPUPassTimingStore()
    /// GPU-timestamp counter sampler for per-pass timing, or `nil` when the device does not support
    /// counter sampling at a stage boundary. Created once at init; when `nil`, `collectsPassTimings` has
    /// no effect and the pass-timing buckets stay empty.
    private let passTimingSampler: MetalPassTimingSampler?
    /// Wall-clock (CACurrentMediaTime) when the current path-traced convergence produced its first
    /// sample. Used to pace `.timeBudget`; `nil` while no convergence is in flight.
    private var pathTracerConvergenceStartedAt: CFTimeInterval?
    /// Backs the raster pipeline's intermediate targets (e.g. the scene-colour texture). The graph
    /// declares transients with descriptors; this pool realises them as `MTLTexture`s and reuses them
    /// across frames.
    private let graphTransientPool: MetalTransientTexturePool
    private let renderWorker: MetalRenderWorker
    private let frameResourcePreparer: MetalFrameResourcePreparer

    /// The realtime-raster MSAA sample counts the renderer will select among, in descending order.
    /// A requested value clamps down to the nearest of these that the device supports.
    private static let supportedRasterSampleCounts = [4, 2, 1]

    /// Clamps a requested realtime-raster MSAA sample count to the nearest device-supported value in
    /// `{1, 2, 4}` (falling back downward: an unsupported/out-of-range request picks the largest
    /// supported value `<=` the request, and never below `1`).
    private static func supportedRasterSampleCount(_ requested: Int, device: MTLDevice) -> Int {
        for candidate in supportedRasterSampleCounts
        where candidate <= requested && device.supportsTextureSampleCount(candidate) {
            return candidate
        }
        return 1
    }

    /// Creates and configures a Metal renderer.
    public init(configuration: RenderConfiguration = RenderConfiguration()) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }

        self.device = device
        self.queue = commandQueue
        self.configuration = configuration
        // Realtime raster MSAA: honor the requested `rasterSampleCount`, clamped to the nearest
        // device-supported value in {1, 2, 4}. Default `4` (universal on Apple silicon) matches the
        // historical hardcoded behavior where supported.
        self.sampleCount = Self.supportedRasterSampleCount(configuration.rasterSampleCount, device: device)
        self.rasterResolutionScaleStorage = max(0.5, min(1, configuration.rasterResolutionScale))
        // Per-pass GPU timing: create the timestamp-counter sampler once (nil when unsupported). The
        // opt-in flag defaults from the configuration; sampling still only happens when the sampler exists.
        self.passTimingSampler = MetalPassTimingSampler.make(device: device)
        self.collectsPassTimings = configuration.collectsPassTimings
        let pathTracerMaximumDimension = max(32, configuration.pathTracerMaximumDimension)
        self.renderMode = configuration.renderMode
        self.pathTracerBackend = configuration.pathTracerBackend
        self.pathTracerMaximumDimensionStorage = pathTracerMaximumDimension
        self.debugViewMode = configuration.debugViewMode
        self.qualityPreset = configuration.qualityPreset
        self.pathTracerSettings = configuration.pathTracerSettings.sanitized()
        self.exposure = configuration.exposure
        self.toneMappingMode = configuration.toneMappingMode
        self.lookSettings = RendererLookSettings(
            fog: configuration.fog.sanitized(),
            volumetric: configuration.volumetric.sanitized(),
            atmosphere: configuration.atmosphere.sanitized(),
            lightVisual: configuration.lightVisual.sanitized(),
            bloom: configuration.bloom.sanitized(),
            colorGrading: configuration.colorGrading.sanitized(),
            ambientOcclusion: configuration.ambientOcclusion.sanitized(),
            specularAntialiasing: configuration.specularAntialiasing.sanitized()
        )
        self.antiAliasingStorage = configuration.antiAliasing.sanitized()
        self.foregroundLayer = configuration.foregroundLayer
        self.viewportGrid = nil
        self.viewportOverlays = nil
        self.handles = nil
        self.objectOutlines = nil
        self.shadowSettings = configuration.shadowSettings.sanitized()
        self.sceneRenderCollector = SceneRenderCollector(maxLights: Self.maxLights)
        self.resourceCache = MetalResourceCache(device: device)
        self.graphTransientPool = MetalTransientTexturePool(device: device)
        self.renderWorker = MetalRenderWorker(maxFramesInFlight: Self.maxFramesInFlight)
        self.materialBinder = MetalMaterialBinder(resourceCache: resourceCache)
        // One slot per frame in flight, plus the dedicated slot for synchronous offscreen renders
        // (`Self.offscreenFrameSlot`), which can encode while live frames are still executing.
        self.forwardPass = MetalForwardRenderPass(
            device: device,
            materialBinder: materialBinder,
            resourceCache: resourceCache,
            frameSlotCount: Self.maxFramesInFlight + 1
        )
        self.shadowPass = MetalShadowPass(device: device)
        // The local-light shadow budgets are init-time: the cube/spot arrays and the sticky
        // slot-assigner state are allocated at the configured size and stay fixed for the
        // renderer's lifetime (live `shadowSettings` assignments keep these budgets).
        self.pointShadowPass = MetalPointShadowPass(
            device: device, maxLights: self.shadowSettings.maxPointShadowLights
        )
        self.spotShadowPass = MetalSpotShadowPass(
            device: device,
            mapSize: self.shadowSettings.spotShadowMapSize,
            maxLights: self.shadowSettings.maxSpotShadowLights
        )
        self.pointShadowSlotAssigner = MetalShadowSlotAssigner(slotCount: pointShadowPass.maxLights)
        self.spotShadowSlotAssigner = MetalShadowSlotAssigner(slotCount: spotShadowPass.maxLights)
        self.selectionOutlinePass = MetalSelectionOutlinePass(device: device)
        self.selectionWirePass = MetalSelectionWirePass(device: device)
        self.particlePass = MetalParticlePass(device: device)
        self.screenSpaceReflectionPass = MetalScreenSpaceReflectionPass(device: device)
        self.velocityPass = MetalVelocityPass(device: device)
        self.temporalAAPass = MetalTemporalAAPass(device: device)
        self.ssgiPass = MetalScreenSpaceGIPass(device: device)
        self.viewportOverlayPass = MetalViewportOverlayPass(device: device, frameSlotCount: Self.maxFramesInFlight)
        self.rasterPostProcessPass = MetalRasterPostProcessPass(device: device)
        self.environmentCoordinator = MetalEnvironmentCoordinator(device: device)
        self.hiZPyramidPass = MetalHiZPyramidPass(device: device)
        self.hiZVisibilityPass = MetalHiZVisibilityPass(device: device, frameSlotCount: Self.maxFramesInFlight)
        self.frameResourcePreparer = MetalFrameResourcePreparer(
            resourceCache: resourceCache,
            selectionWirePass: selectionWirePass
        )
        self.offscreenImageRenderer = MetalOffscreenImageRenderer(device: device, queue: commandQueue)
        self.pathTracerCoordinator = MetalPathTracerCoordinator(
            device: device,
            maximumDimension: pathTracerMaximumDimension,
            frameSlotCount: Self.maxFramesInFlight,
            qualitySettings: self.pathTracerSettings
        )
        self.spatialUpscaler = MetalSpatialUpscaler(device: device)
        self.temporalUpscaler = MetalTemporalUpscaler(device: device)
        self.pathTracerPreviewDriver = MetalPathTracerPreviewDriver(
            device: device,
            coordinator: self.pathTracerCoordinator,
            temporalUpscaler: self.temporalUpscaler,
            spatialUpscaler: self.spatialUpscaler,
            forwardPass: self.forwardPass
        )
    }

    /// Sets the HDR/environment texture and optional source URL used for IBL cache identity.
    ///
    /// The texture may be equirectangular 2D or a `.typeCube` cubemap; the kind is auto-detected from
    /// `textureType` (see ``environmentTexture``). For an explicit, validated cube entry point use
    /// ``setEnvironmentCubemap(_:sourceURL:)``.
    public func setEnvironmentTexture(_ texture: MTLTexture?, sourceURL: URL?) {
        environmentCoordinator.setEnvironmentTexture(texture, sourceURL: sourceURL)
    }

    /// Sets a 6-face cubemap as the HDR environment, validating the texture type at the call site.
    ///
    /// A cubemap is the recommended format for a close, zoomable backdrop: it is sampled directly by
    /// view direction with uniform texel density and no pole/seam distortion. The cube drives both the
    /// background sky pass and environment IBL (irradiance + prefiltered specular). `rgba16Float` or
    /// `rgba32Float` faces are accepted for HDR range.
    ///
    /// This is a thin, type-checked wrapper over ``setEnvironmentTexture(_:sourceURL:)`` (which also
    /// auto-detects cubes); prefer this overload when the caller knows it holds a cube.
    ///
    /// - Parameters:
    ///   - texture: A texture whose `textureType` is `.typeCube`.
    ///   - sourceURL: Optional source URL retained for parity with the equirect path; cube IBL is not
    ///     disk-cached yet, so it currently affects only source identity.
    /// - Throws: ``MetalRendererError/environmentTextureNotCube(_:)`` if `texture` is not a cubemap.
    public func setEnvironmentCubemap(_ texture: MTLTexture, sourceURL: URL?) throws {
        guard texture.textureType == .typeCube else {
            throw MetalRendererError.environmentTextureNotCube(texture.textureType)
        }
        setEnvironmentTexture(texture, sourceURL: sourceURL)
    }

    /// Registers a Metal fragment function for ``ShaderMaterial`` instances with a matching shader ID.
    ///
    /// Registration validates that the fragment function exists before any scene material can use it.
    /// The material itself remains renderer-neutral data; if a shader ID is not registered, or if a
    /// non-raster render path consumes it, the renderer uses the material's fallback surface.
    ///
    /// - Parameter definition: Shader ID, fragment function name, and optional host metallib.
    /// - Throws: ``MetalRendererError/functionNotFound(_:)`` when the fragment function does not
    ///   exist, or ``MetalRendererError/invalidShaderMaterialDefinition(_:)`` for malformed IDs.
    public func registerShaderMaterial(_ definition: MetalShaderMaterialDefinition) throws {
        let lib = try loadCoreResourcesIfNeeded()
        try forwardPass.registerShaderMaterial(definition, defaultLibrary: lib)
    }

    /// Removes a registered shader-material definition and cached pipelines for ``shaderID``.
    ///
    /// Existing ``ShaderMaterial`` instances with this ID keep drawing through their fallback surface
    /// until another definition is registered.
    public func unregisterShaderMaterial(shaderID: String) {
        forwardPass.unregisterShaderMaterial(shaderID: shaderID)
    }

    /// Attaches the renderer to an `MTKView` and configures view-dependent pipelines.
    public func attachTo(view: MTKView) throws {
        self.view = view

        configure(view: view)
        let lib = try loadCoreResourcesIfNeeded()
        try forwardPass.configureView(library: lib, view: view, sampleCount: sampleCount)
        try selectionOutlinePass.configure(library: lib, view: view)
        try selectionWirePass.configure(library: lib, view: view)
        try viewportOverlayPass.configure(library: lib, view: view)
    }

    /// Builds the view-independent GPU resources needed by both the live view
    /// path and the offscreen still render. Idempotent: safe to call from
    /// `attachTo` and from `renderImage` without an attached view.
    @discardableResult
    private func loadCoreResourcesIfNeeded() throws -> MTLLibrary {
        if let library {
            return library
        }

        let lib = try device.makeDefaultLibrary(bundle: .module)
        library = lib
        try forwardPass.configureCore(library: lib, configuration: configuration)
        downsamplePipeline = try MetalPipelineFactory.makeDownsamplePipelineState(
            device: device,
            library: lib,
            colorPixelFormat: configuration.colorPixelFormat
        )
        reducedResolutionCompositePass = try MetalReducedResolutionCompositePass(
            device: device,
            library: lib,
            colorPixelFormat: .rgba16Float
        )
        volumetricPass = try MetalVolumetricPass(device: device, library: lib)
        ambientOcclusionPass = try MetalAmbientOcclusionPass(device: device, library: lib)
        // Ray-traced shadows require hardware ray tracing; skip the pass entirely on unsupported
        // devices so the feature silently falls back to shadow maps.
        if device.supportsRaytracing {
            rtShadowPass = try MetalRTShadowPass(device: device, library: lib)
        }
        forwardDepthOnlyPipeline = try MetalPipelineFactory.makeForwardDepthOnlyPipelineState(
            device: device,
            library: lib
        )
        try rasterPostProcessPass.configure(library: lib, colorPixelFormat: configuration.colorPixelFormat)
        try shadowPass.configure(library: lib)
        try pointShadowPass.configure(library: lib)
        try spotShadowPass.configure(library: lib)
        try environmentCoordinator.configure(library: lib)
        particlePass.configure(library: lib)
        try screenSpaceReflectionPass.configure(library: lib, sceneColorPixelFormat: configuration.colorPixelFormat)
        try velocityPass.configure(library: lib)
        try temporalAAPass.configure(library: lib)
        try ssgiPass.configure(library: lib)
        try hiZPyramidPass.configure(library: lib)
        try hiZVisibilityPass.configure(library: lib)
        try pathTracerCoordinator.configure(library: lib)
        shadowPass.updateMapSize(shadowSettings.mapSize, cascadeCount: shadowSettings.cascadeCount)
        return lib
    }

    private func configure(view: MTKView) {
        view.device = device
        view.colorPixelFormat = configuration.colorPixelFormat
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = sampleCount
        view.clearColor = configuration.clearColor
    }

    /// Applies a runtime change to the realtime-raster MSAA sample count: clamps `requested` to the
    /// nearest device-supported value in `{1, 2, 4}`, then (if it actually changed) does a resize-style
    /// reconfigure — rebuilds the forward pass's sample-count-dependent pipelines, updates the attached
    /// view's `sampleCount`, and re-allocates the resolved single-sample depth target. No-op when the
    /// clamped value matches the active one or the core library is not configured yet (the pending value
    /// is picked up by `attachTo`). Backs ``rasterSampleCount``.
    private func setRasterSampleCount(_ requested: Int) {
        let clamped = Self.supportedRasterSampleCount(requested, device: device)
        guard clamped != sampleCount else { return }
        sampleCount = clamped
        // Rebuild the forward pass's MSAA-dependent pipelines against the new sample count. Requires the
        // library + an attached view; if either is missing, `attachTo` applies the current sampleCount.
        if let library, let view {
            view.sampleCount = clamped
            try? forwardPass.configureView(library: library, view: view, sampleCount: clamped)
            // Resolved depth is only allocated under MSAA; re-allocate at the current drawable size so
            // the post-resolve passes have a matching single-sample depth (or drop it at 1×).
            resolvedDepthTexture = nil
            updateResolvedDepthTexture(to: view.drawableSize)
            hiZForwardDepthTexture = nil
            // The native forward attachments are sample-count-dependent; drop them so the next frame
            // re-allocates against the new sample count.
            forwardColorTexture = nil
            forwardDepthTexture = nil
        }
    }

    /// Notifies the renderer that the drawable size changed.
    public func updateDrawableSize(to size: CGSize) {
        selectionOutlinePass.updateDrawableSize(to: size)
        updateResolvedDepthTexture(to: size)
        updateForegroundDepthTexture(to: size)
        hiZForwardDepthTexture = nil
        // The renderer-owned native forward attachments are sized from the drawable; drop them so they
        // re-allocate at the new size on the next full-scale frame.
        forwardColorTexture = nil
        forwardDepthTexture = nil
        // The render-scale forward targets are sized from the drawable; drop them so they re-allocate at
        // the new reduced size on the next scaled frame.
        scaledForwardColorTexture = nil
        scaledForwardDepthTexture = nil
        scaledResolvedDepthTexture = nil
        scaledChromeDepthTexture = nil
    }

    /// Allocates the single-sample depth target that the MSAA forward pass resolves into,
    /// so the post-resolve passes can depth-test against a matching single-sample texture.
    private func updateResolvedDepthTexture(to size: CGSize) {
        guard sampleCount > 1, size.width > 0, size.height > 0 else {
            resolvedDepthTexture = nil
            return
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0,
              resolvedDepthTexture?.width != width || resolvedDepthTexture?.height != height else {
            return
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        resolvedDepthTexture = device.makeTexture(descriptor: descriptor)
    }

    @discardableResult
    private func updateForegroundDepthTexture(to size: CGSize) -> MTLTexture? {
        guard size.width > 0, size.height > 0 else {
            foregroundDepthTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0,
              foregroundDepthTexture?.width != width || foregroundDepthTexture?.height != height else {
            return foregroundDepthTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget]
        foregroundDepthTexture = device.makeTexture(descriptor: descriptor)
        foregroundDepthTexture?.label = "Foreground Layer Depth"
        return foregroundDepthTexture
    }

    /// The renderer-owned forward-pass attachments the realtime render-scale path (`rasterResolutionScale
    /// < 1`) renders into: a reduced-size colour attachment, its paired depth attachment, and (under
    /// MSAA) the reduced single-sample resolved depth the post-resolve passes read.
    private struct ScaledForwardTargets {
        var color: MTLTexture
        var depth: MTLTexture
        /// The single-sample depth the post/chrome passes consume: the reduced resolved depth under MSAA,
        /// else the reduced depth attachment itself.
        var resolvedDepth: MTLTexture
    }

    /// Allocates (and caches) the reduced-size forward-pass attachments for the render-scale path at the
    /// given `width`/`height` and `sampleCount`, matching the drawable colour format. Reuses the cached
    /// textures when the size/sample count is unchanged; returns `nil` if allocation fails.
    private func scaledForwardTargets(width: Int, height: Int, sampleCount: Int) -> ScaledForwardTargets? {
        guard width > 0, height > 0 else { return nil }
        let isMSAA = sampleCount > 1
        let textureType: MTLTextureType = isMSAA ? .type2DMultisample : .type2D

        if scaledForwardColorTexture?.width != width
            || scaledForwardColorTexture?.height != height
            || scaledForwardColorTexture?.sampleCount != sampleCount {
            let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: configuration.colorPixelFormat, width: width, height: height, mipmapped: false)
            colorDescriptor.textureType = textureType
            colorDescriptor.sampleCount = sampleCount
            colorDescriptor.storageMode = .private
            colorDescriptor.usage = [.renderTarget]
            scaledForwardColorTexture = device.makeTexture(descriptor: colorDescriptor)
            scaledForwardColorTexture?.label = "Scaled Forward Color"

            let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            depthDescriptor.textureType = textureType
            depthDescriptor.sampleCount = sampleCount
            depthDescriptor.storageMode = .private
            // `.shaderRead` so the depth-aware volumetric/reduced composites and SSAO can sample it at the
            // reduced size (single-sample only; MSAA depth resolves into `scaledResolvedDepthTexture`).
            depthDescriptor.usage = isMSAA ? [.renderTarget] : [.renderTarget, .shaderRead]
            scaledForwardDepthTexture = device.makeTexture(descriptor: depthDescriptor)
            scaledForwardDepthTexture?.label = "Scaled Forward Depth"

            if isMSAA {
                let resolvedDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
                resolvedDescriptor.storageMode = .private
                resolvedDescriptor.usage = [.renderTarget, .shaderRead]
                scaledResolvedDepthTexture = device.makeTexture(descriptor: resolvedDescriptor)
                scaledResolvedDepthTexture?.label = "Scaled Forward Resolved Depth"
            } else {
                scaledResolvedDepthTexture = nil
            }
        }

        guard let color = scaledForwardColorTexture, let depth = scaledForwardDepthTexture else { return nil }
        let resolvedDepth = isMSAA ? scaledResolvedDepthTexture : depth
        guard let resolvedDepth else { return nil }
        return ScaledForwardTargets(color: color, depth: depth, resolvedDepth: resolvedDepth)
    }

    /// The renderer-owned forward attachments for the native (full-scale) live raster path.
    private struct NativeForwardTargets {
        /// The MSAA colour attachment the forward pass renders into (its resolve target is the drawable);
        /// `nil` for the single-sample path, where the drawable is the colour attachment itself.
        var color: MTLTexture?
        /// The forward depth attachment (MSAA under MSAA, single-sample otherwise).
        var depth: MTLTexture
    }

    /// Allocates (and caches) the renderer-owned forward colour + depth attachments for the native
    /// (full-scale) live raster path at the given full-drawable `width`/`height` and `sampleCount`.
    ///
    /// Owning these here replaces `MTKView.currentRenderPassDescriptor`, which bundled the view's MSAA
    /// colour + depth attachments *with* the drawable and so forced main-actor drawable acquisition. The
    /// colour attachment is allocated only under MSAA (its resolve target is the drawable, bound late);
    /// at single-sample the drawable is the colour attachment directly, so `color` is `nil`. Depth is
    /// always renderer-owned. Byte-identical to the former view-owned attachments: same pixel formats
    /// (`configuration.colorPixelFormat` / `.depth32Float`), sample count, and `.private` storage.
    ///
    /// Reuses the cached textures when size/sample count are unchanged; returns `nil` if allocation fails.
    ///
    /// - Performance: allocates only when the drawable size or sample count changes; reused every other
    ///   frame. `updateDrawableSize`/`setRasterSampleCount` drop the cache so the next frame re-allocates.
    private func nativeForwardTargets(width: Int, height: Int, sampleCount forwardSampleCount: Int) -> NativeForwardTargets? {
        guard width > 0, height > 0 else { return nil }
        let isMSAA = forwardSampleCount > 1

        // MSAA colour attachment (nil at single-sample: the drawable is the attachment directly).
        if isMSAA {
            if forwardColorTexture?.width != width
                || forwardColorTexture?.height != height
                || forwardColorTexture?.sampleCount != forwardSampleCount {
                let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: configuration.colorPixelFormat, width: width, height: height, mipmapped: false)
                colorDescriptor.textureType = .type2DMultisample
                colorDescriptor.sampleCount = forwardSampleCount
                colorDescriptor.storageMode = .private
                colorDescriptor.usage = [.renderTarget]
                forwardColorTexture = device.makeTexture(descriptor: colorDescriptor)
                forwardColorTexture?.label = "Forward Color (MSAA)"
            }
        } else {
            forwardColorTexture = nil
        }

        let textureType: MTLTextureType = isMSAA ? .type2DMultisample : .type2D
        if forwardDepthTexture?.width != width
            || forwardDepthTexture?.height != height
            || forwardDepthTexture?.sampleCount != forwardSampleCount {
            let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            depthDescriptor.textureType = textureType
            depthDescriptor.sampleCount = forwardSampleCount
            depthDescriptor.storageMode = .private
            depthDescriptor.usage = [.renderTarget, .shaderRead]
            forwardDepthTexture = device.makeTexture(descriptor: depthDescriptor)
            forwardDepthTexture?.label = "Forward Depth"
        }

        if isMSAA, forwardColorTexture == nil { return nil }
        guard let depth = forwardDepthTexture else { return nil }
        return NativeForwardTargets(color: isMSAA ? forwardColorTexture : nil, depth: depth)
    }

    /// Builds the live raster path's forward render-pass descriptor from renderer-owned attachments,
    /// with the drawable-tied slot left unbound.
    ///
    /// Replaces `MTKView.currentRenderPassDescriptor`. The descriptor is complete except for the single
    /// drawable-dependent slot — the MSAA colour `resolveTexture` (MSAA) or the colour `texture`
    /// (single-sample) — which stays `nil` here and is bound just before execution once the drawable is
    /// acquired (main or worker). This lets the whole snapshot/plan/build stage run without a drawable.
    /// Byte-identical load/store policy to the former view descriptor: colour `clear`→`store` (or
    /// `multisampleResolve` under MSAA), depth `clear`→`store`, `clearDepth` 1.0.
    private func makeLiveForwardRenderPassDescriptor(
        targets: NativeForwardTargets,
        useMSAA: Bool,
        background: SceneBackground
    ) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].clearColor = clearColor(for: background)
        if useMSAA, let color = targets.color {
            descriptor.colorAttachments[0].texture = color
            // Resolve target (the drawable) bound late.
            descriptor.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            // Colour attachment texture (the drawable) bound late.
            descriptor.colorAttachments[0].storeAction = .store
        }
        descriptor.depthAttachment.texture = targets.depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1.0
        descriptor.depthAttachment.storeAction = .store
        return descriptor
    }

    /// Allocates (and caches) the full-drawable-size single-sample depth target the render-scale path
    /// uses for editor chrome + the foreground layer, so they depth-test at full resolution over the
    /// upscaled scene. Single-sample (chrome/foreground draw single-sample). Returns `nil` on failure.
    private func scaledChromeDepthTexture(width: Int, height: Int) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        if scaledChromeDepthTexture?.width != width || scaledChromeDepthTexture?.height != height {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = [.renderTarget]
            scaledChromeDepthTexture = device.makeTexture(descriptor: descriptor)
            scaledChromeDepthTexture?.label = "Scaled Chrome Depth"
        }
        return scaledChromeDepthTexture
    }

    /// Allocates a depth target that the forward pass can render into and the Hi-Z builder can read.
    /// This is separate from `resolvedDepthTexture`: post/chrome still consume the sample0-resolved
    /// single-sample depth, while Hi-Z consumes this conservative source (MSAA max over samples).
    private func updateHiZForwardDepthTexture(matching source: MTLTexture?, sampleCount depthSampleCount: Int) -> MTLTexture? {
        guard let source, source.width > 0, source.height > 0 else {
            hiZForwardDepthTexture = nil
            return nil
        }

        let depthSampleCount = max(1, depthSampleCount)
        let textureType: MTLTextureType = depthSampleCount > 1 ? .type2DMultisample : .type2D
        if let texture = hiZForwardDepthTexture,
           texture.width == source.width,
           texture.height == source.height,
           texture.pixelFormat == source.pixelFormat,
           texture.sampleCount == depthSampleCount,
           texture.textureType == textureType {
            return texture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: source.pixelFormat,
            width: source.width,
            height: source.height,
            mipmapped: false
        )
        descriptor.textureType = textureType
        descriptor.sampleCount = depthSampleCount
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            hiZForwardDepthTexture = nil
            return nil
        }
        texture.label = depthSampleCount > 1 ? "Hi-Z Forward MSAA Depth" : "Hi-Z Forward Depth"
        hiZForwardDepthTexture = texture
        return texture
    }

    /// Releases everything the renderer holds so it can deallocate on document/window close: drops the
    /// GPU resource caches and transient pass state (via ``clearResourceCache()``), tears down the live
    /// path-tracer stack, and detaches the bound view. Idempotent — safe to call more than once, and safe
    /// on a renderer that never attached a view. After this the renderer must not be rendered again.
    ///
    /// Without this, a document's `MetalRenderer` kept its full resource cache (uploaded meshes/textures —
    /// the bulk of the retained footprint) and its path-tracer pass (the compute pipelines behind the
    /// leaked GPU compute context) alive until the renderer itself deallocated, which was blocked while
    /// the document window's runtime chain outlived the close.
    public func teardown() {
        clearResourceCache()
        pathTracerCoordinator.teardown()
        view = nil
    }

    /// Clears cached GPU resources and resets transient render state.
    public func clearResourceCache() {
        resourceCache.clear()
        pathTracerCoordinator.reset()
        spatialUpscaler.reset()
        temporalUpscaler.reset()
        rasterPostProcessPass.reset()
        ssgiPass.reset()
        selectionWirePass.clearCache()
        stats.meshBufferCacheCount = 0
        stats.meshBufferMemoryByteCount = 0
        stats.textureResourceCacheCount = 0
        stats.textureResourceMemoryByteCount = 0
        stats.texturePruneCount = 0
        stats.transientRenderMemory = RendererTransientMemoryStats()
        stats.transientRenderMemoryByteCount = 0
        stats.pathTracerWidth = 0
        stats.pathTracerHeight = 0
        stats.pathTracerSampleCount = 0
        pathTracerConvergenceStartedAt = nil
    }

    /// Prunes renderer-owned GPU caches against the frame's active sets, but only when a stale
    /// entry is actually possible: the rendered scene changed identity, its content revision moved,
    /// or this frame uploaded new mesh/texture resources (cache growth implies a possible
    /// replacement). Static frames skip the O(cache) filters entirely.
    ///
    /// Known residual: mutating a live `Material` object so it stops referencing a texture (without
    /// a component/material swap or any new upload) leaves the old texture cached until the next
    /// qualifying change. Material-as-data removes that hole.
    private func pruneRendererCachesIfNeeded(
        scene: Scene,
        submission: SceneRenderSubmission,
        stats: inout RendererStats
    ) {
        let contentRevision = scene.revisions.contentRevision
        let uploadedThisFrame = stats.meshUploadCount > 0 || stats.textureUploadCount > 0
        guard uploadedThisFrame
            || lastPrunedScene !== scene
            || lastPrunedSceneContentRevision != contentRevision else {
            return
        }

        resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs)
        resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &stats)
        selectionWirePass.pruneBufferCache(retaining: submission.activeMeshIDs)
        lastPrunedScene = scene
        lastPrunedSceneContentRevision = contentRevision
    }

    private func finalizeFrameStats(
        _ frameStats: inout RendererStats,
        previousStats: RendererStats,
        frameStart: CFTimeInterval
    ) {
        let frameEnd = CACurrentMediaTime()
        frameStats.cpuFrameTimeSeconds = frameEnd - frameStart
        if frameStats.didRenderFrame {
            let completedFramesPerSecond = gpuFrameTime.completedFramesPerSecond
            frameStats.framesPerSecond = completedFramesPerSecond > 0
                ? completedFramesPerSecond
                : previousStats.framesPerSecond
        } else {
            frameStats.framesPerSecond = previousStats.framesPerSecond
        }
        frameTiming.updateCPUFrameTimeAggregate(for: &frameStats, previousStats: previousStats, at: frameEnd)
        frameStats.gpuFrameTimeSeconds = gpuFrameTime.lastFrameSeconds
        // Per-pass GPU timing is resolved off-main in the completion handler and read back one frame late,
        // like the whole-frame GPU time. Only surfaced while a host is opted in (so disabling collection
        // stops publishing a stale breakdown, and a renderer that never opts in always reports `[]`);
        // empty when unsupported.
        frameStats.passTimingsMilliseconds = collectsPassTimings ? gpuPassTiming.lastFramePassTimings : []
        frameStats.meshBufferCacheCount = resourceCache.meshBufferCacheCount
        frameStats.textureResourceCacheCount = resourceCache.textureResourceCacheCount
        // Cache-effectiveness deltas for passes that expose cumulative totals (see `RendererStats`
        // MARK: Cache-effectiveness counters). Diff the running total against the previous frame's
        // baseline so the published counter is the per-frame recompute count; a settled static frame
        // must report 0. The point/spot shadow and mesh-cache counters increment `stats` in place
        // during the frame instead, so they need no diff here.
        let featureEdgeTotal = selectionWirePass.featureEdgeExtractionCount
        frameStats.featureEdgeExtractionCount = max(0, featureEdgeTotal - lastFeatureEdgeExtractionCount)
        lastFeatureEdgeExtractionCount = featureEdgeTotal
        frameStats.iblPrepareCount = environmentCoordinator.consumeIBLPrepareDelta()
        if collectsDetailedStats {
            frameStats.meshBufferMemoryByteCount = resourceCache.meshBufferMemoryByteCount
                + selectionWirePass.memoryByteCount
            frameStats.textureResourceMemoryByteCount = resourceCache.textureResourceMemoryByteCount()
            let pathTracerMemory = pathTracerCoordinator.transientMemory
            let transientMemory = RendererTransientMemoryStats(
                shadowByteCount: shadowPass.depthTexture?.allocatedSize ?? 0,
                selectionByteCount: selectionOutlinePass.memoryByteCount,
                pathTracerOutputTextureByteCount: pathTracerMemory.pathTracerOutputTextureByteCount,
                pathTracerAttributeTextureByteCount: pathTracerMemory.pathTracerAttributeTextureByteCount,
                pathTracerAccumulationTextureByteCount: pathTracerMemory.pathTracerAccumulationTextureByteCount,
                pathTracerAccelerationBufferByteCount: pathTracerMemory.pathTracerAccelerationBufferByteCount,
                pathTracerMetalRTAccelerationStructureByteCount: pathTracerCoordinator.metalRTAccelerationMemoryByteCount,
                pathTracerLightBufferByteCount: pathTracerMemory.pathTracerLightBufferByteCount,
                pathTracerFallbackTextureByteCount: pathTracerMemory.pathTracerFallbackTextureByteCount
            )
            frameStats.transientRenderMemory = transientMemory
            frameStats.transientRenderMemoryByteCount = transientMemory.totalByteCount
        }
        frameStats.cpuEncodeTimeSeconds = max(
            0,
            frameStats.cpuFrameTimeSeconds
                - frameStats.cpuDrawableWaitTimeSeconds
                - frameStats.cpuFrameThrottleTimeSeconds
        )
        frameStats.cpuActiveFrameTimeSeconds = max(
            0,
            frameStats.cpuMainPreparationTimeSeconds + frameStats.cpuWorkerEncodeTimeSeconds
        )
        // Track when the current path-traced convergence began so `.timeBudget` can pace by wall-clock.
        // Sample 1 is a fresh convergence (camera/scene changed → accumulation reset); 0 means no
        // preview, so there is no window to time.
        if frameStats.pathTracerSampleCount <= 1 {
            pathTracerConvergenceStartedAt = frameStats.pathTracerSampleCount == 1 ? frameEnd : nil
        }
        // Publishing is owned by `MetalFrameStatsRecorder`: `finalizeFrameStats` only
        // fills the numeric fields; the recorder's `finish`/`finishFromAsyncCompletion` publishes the
        // finalized row. The one non-token call site (the path-tracer async completion) publishes
        // explicitly right after finalizing.
    }

    /// Applies a `SceneBackground.cubemap` as the environment cubemap (skybox + IBL) via the
    /// environment coordinator: loads the cube once per `(url, encoding)` and routes it through the
    /// validated cube entry point. When the scene switches away from a cubemap the renderer loaded,
    /// the coordinator clears that environment — but never an environment set imperatively by the host.
    private func applySceneBackgroundEnvironment(_ background: SceneBackground) {
        if let resolved = environmentCoordinator.resolveSceneBackground(background) {
            try? setEnvironmentCubemap(resolved.texture, sourceURL: resolved.sourceURL)
        }
    }

    private func prepareEnvironmentIBLIfNeeded() {
        environmentCoordinator.prepareIBLIfNeeded(commandQueue: queue)
    }

    /// Internal: the atmospheric transmittance LUT for the current profile, or nil when unbuilt.
    var atmosphereTransmittanceLUT: MTLTexture? { environmentCoordinator.transmittanceLUT }

    /// Internal cache-regression counter: moving a planet or changing intensity must not increment it.
    var atmosphereLUTBuildCount: Int { environmentCoordinator.atmosphere.buildCount }

    var atmosphereViewLUTBuildCount: Int { environmentCoordinator.atmosphere.viewBuildCount }
    var atmosphereMultipleScatteringLUT: MTLTexture? { environmentCoordinator.multipleScatteringLUT }
    var atmosphereSkyViewLUT: MTLTexture? { environmentCoordinator.skyViewLUT }
    var atmosphereAerialRadianceLUT: MTLTexture? { environmentCoordinator.aerialRadianceLUT }
    var atmosphereAerialTransmittanceLUT: MTLTexture? { environmentCoordinator.aerialTransmittanceLUT }

    /// Builds the atmospheric transmittance LUT when atmosphere is enabled (revision-gated on the
    /// profile, so an unchanged profile reuses the cached LUT). Sky/scattering consumes it.
    private func prepareAtmosphereLUTIfNeeded(cameraPosition: Vector3, lights: [RenderLight]) {
        let sunDirection = lights.first(where: { $0.type == .directional })
            .map { (-$0.direction).normalized() } ?? Vector3(0, 1, 0)
        environmentCoordinator.prepareAtmosphereLUTIfNeeded(
            settings: atmosphere,
            cameraPosition: cameraPosition,
            sunDirection: sunDirection,
            commandQueue: queue)
    }

    func forwardEnvironmentBindings() -> MetalForwardRenderPass.EnvironmentBindings {
        environmentCoordinator.forwardEnvironmentBindings()
    }

    func forwardShadowBindings(
        pointShadowSlices: [Int] = [],
        spotShadowSlices: [Int] = [],
        spotShadowNormalOffset: Float = 0,
        spotShadowAreaRadii: SIMD4<Float> = .zero,
        rtShadowLayers: [Int] = [],
        rtShadowMaskTexture: MTLTexture? = nil
    ) -> MetalForwardRenderPass.ShadowBindings {
        MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: shadowPass.depthTexture,
            pointShadowCubeArray: pointShadowPass.cubeArray,
            pointShadowSlices: pointShadowSlices,
            spotShadowDepthArray: spotShadowPass.depthArray,
            spotShadowSlices: spotShadowSlices,
            spotShadowViewProjections: spotShadowPass.sliceViewProjections,
            spotShadowTexelSize: spotShadowPass.texelSize,
            spotShadowNormalOffset: spotShadowNormalOffset,
            spotShadowAreaRadii: spotShadowAreaRadii,
            rtShadowLayers: rtShadowLayers,
            rtShadowMaskTexture: rtShadowMaskTexture
        )
    }

    func forwardShadowBindings(
        for shadowStage: ShadowStagePlan,
        rtShadowLayers: [Int] = [],
        rtShadowMaskTexture: MTLTexture? = nil
    ) -> MetalForwardRenderPass.ShadowBindings {
        forwardShadowBindings(
            pointShadowSlices: shadowStage.pointShadowSlices,
            spotShadowSlices: shadowStage.spotShadowSlices,
            spotShadowNormalOffset: shadowStage.spotShadowNormalOffset,
            spotShadowAreaRadii: shadowStage.spotShadowAreaRadii,
            rtShadowLayers: rtShadowLayers,
            rtShadowMaskTexture: rtShadowMaskTexture
        )
    }

    func forwardRenderOptions() -> MetalForwardRenderPass.RenderOptions {
        forwardRenderOptions(from: forwardRenderSettingsSnapshot())
    }

    func forwardRenderOptions(from settings: RenderFrameSettingsSnapshot) -> MetalForwardRenderPass.RenderOptions {
        MetalForwardRenderPass.RenderOptions(
            debugViewMode: settings.debugViewMode,
            exposure: settings.exposure,
            toneMappingMode: settings.toneMappingMode,
            fog: settings.fog,
            volumetric: settings.volumetric,
            specularAntialiasing: settings.specularAntialiasing,
            atmosphere: settings.atmosphere,
            foregroundLayer: settings.foregroundLayer,
            shadowSettings: settings.shadowSettings,
            viewportGrid: settings.viewportGrid,
            isWireframeModeEnabled: settings.isWireframeModeEnabled,
            usesInstancedMeshDrawing: settings.usesInstancedMeshDrawing
        )
    }

    /// Encodes screen-space reflections into `colorTexture`: a G-buffer prepass (opaque normal +
    /// roughness + metallic + depth), a copy of the scene color, then a ray-march pass that additively
    /// blends reflections back in. No-op unless ``screenSpaceReflection`` is enabled. Runs after the
    /// forward pass and before foreground/post so reflections are tone-mapped and bloomed with the scene.
    private func encodeScreenSpaceReflections(
        snapshot: RenderFrameSnapshot,
        frameUniforms: inout GPUFrameUniforms,
        colorTexture: MTLTexture,
        width: Int,
        height: Int,
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        shadows: MetalForwardRenderPass.ShadowBindings,
        options: MetalForwardRenderPass.RenderOptions,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        let settings = screenSpaceReflection
        guard settings.isEnabled,
              screenSpaceReflectionPass.isReady,
              let gPipeline = screenSpaceReflectionPass.pipeline,
              let targets = screenSpaceReflectionPass.gBufferTargets(width: width, height: height),
              let colorSource = screenSpaceReflectionPass.colorSource(
                  width: width, height: height, pixelFormat: colorTexture.pixelFormat) else {
            return
        }

        // 1) G-buffer prepass: opaque geometry -> packed normal/roughness/metallic + depth.
        let gBufferDescriptor = screenSpaceReflectionPass.makeGBufferRenderPassDescriptor(
            color: targets.color, depth: targets.depth)
        if let gBufferEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: gBufferDescriptor) {
            forwardPass.encodeForwardPass(
                snapshot: snapshot,
                frameUniforms: &frameUniforms,
                pipeline: gPipeline,
                transparentPipeline: gPipeline,
                viewportSize: CGSize(width: width, height: height),
                drawsViewportGrid: false,
                environment: environment,
                shadows: shadows,
                options: options,
                encoder: gBufferEncoder,
                stats: &stats,
                frameSlot: frameSlot,
                layerMode: .opaqueOnly,
                sampleCount: 1,
                // f_gbuffer consumes only the vertex transform + MaterialUniforms — the shading
                // frame resources would all be unused-binding validation warnings here.
                bindsFragmentResources: false)
            gBufferEncoder.endEncoding()
        }

        // 2) Copy the scene color so the ray-march can sample it while blending into the same target.
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(
                from: colorTexture,
                sourceSlice: 0, sourceLevel: 0,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: width, height: height, depth: 1),
                to: colorSource,
                destinationSlice: 0, destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
        }

        // 3) Ray-march reflections, additively blended into the scene color.
        let ssrDescriptor = MTLRenderPassDescriptor()
        ssrDescriptor.colorAttachments[0].texture = colorTexture
        ssrDescriptor.colorAttachments[0].loadAction = .load
        ssrDescriptor.colorAttachments[0].storeAction = .store
        if let ssrEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: ssrDescriptor) {
            let uniforms = GPUSSRUniforms(
                viewProj: viewProjection.metalSIMD,
                invViewProj: viewProjection.inverse.metalSIMD,
                cameraPos: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1),
                params0: SIMD4<Float>(settings.intensity, settings.maxRayDistance, settings.thickness, settings.maxRoughness),
                params1: SIMD4<Float>(settings.edgeFade, Float(settings.stepCount), 0, 0))
            screenSpaceReflectionPass.encodeReflections(
                colorSource: colorSource, uniforms: uniforms, encoder: ssrEncoder)
            ssrEncoder.endEncoding()
        }
    }

    private func forwardRenderSettingsSnapshot() -> RenderFrameSettingsSnapshot {
        var settings = RenderFrameSettingsSnapshot(
            debugViewMode: debugViewMode,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            fog: fog,
            volumetric: volumetric,
            atmosphere: atmosphere,
            lightVisual: lightVisual,
            bloom: bloom,
            colorGrading: colorGrading,
            ambientOcclusion: ambientOcclusion,
            specularAntialiasing: specularAntialiasing,
            globalIllumination: globalIlluminationStorage,
            foregroundLayer: foregroundLayer,
            shadowSettings: shadowSettings,
            viewportGrid: viewportGrid,
            viewportOverlays: viewportOverlays,
            handles: handles,
            objectOutlines: objectOutlines,
            isWireframeModeEnabled: isWireframeModeEnabled
        )
        settings.usesInstancedMeshDrawing = usesInstancedMeshDrawing
        return settings
    }

    private func forwardRenderTargetSnapshot(drawableSize: CGSize) -> RenderFrameTargetSnapshot {
        RenderFrameTargetSnapshot(
            width: max(1, Int(drawableSize.width.rounded())),
            height: max(1, Int(drawableSize.height.rounded())),
            sampleCount: sampleCount,
            colorPixelFormatRawValue: configuration.colorPixelFormat.rawValue,
            depthStencilPixelFormatRawValue: MTLPixelFormat.depth32Float.rawValue
        )
    }

    /// Renders one synchronous live frame for `scene` using its active camera, if any.
    public func render(scene: Scene) {
        render(scene: scene, cameraOverride: nil)
    }

    /// Renders one synchronous live frame for `scene` using an optional camera override.
    public func render(scene: Scene, cameraOverride: Node?) {
        renderFrame(scene: scene, cameraOverride: cameraOverride, allowsAsyncWorkerSubmission: false) { _ in }
    }

    /// Renders one live frame and calls `completion` after presentation work is queued, reporting
    /// whether this call actually produced a frame (see ``RenderFrameOutcome``).
    public func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping (RenderFrameOutcome) -> Void) {
        renderFrame(scene: scene, cameraOverride: cameraOverride, allowsAsyncWorkerSubmission: true, completion: completion)
    }

    private func renderFrame(
        scene: Scene,
        cameraOverride: Node?,
        allowsAsyncWorkerSubmission: Bool,
        completion: @MainActor @escaping (RenderFrameOutcome) -> Void
    ) {
        applySceneBackgroundEnvironment(scene.environment.background)
        let usesAsyncWorkerSubmission = allowsAsyncWorkerSubmission && usesAsyncRenderWorker
        let frameStart = CACurrentMediaTime()
        // The stats recorder owns the begin/skip/finalize/publish transitions. It
        // seeds this frame's row from the last published one (advancing the index, carrying fps) and
        // hands back a lifecycle token: the `defer` finalizes+publishes unless the token opted out
        // (coalesced frame → `skipPublish`, worker-submitted frame → `deferToAsyncCompletion`).
        var (frameStats, statsRecording) = statsRecorder.begin()
        let previousStats = statsRecording.previousStats
        // What this call did, reported to `completion` for every path that finishes synchronously
        // (worker-submitted frames report `.presented` from the worker completion instead). Every
        // early exit below downgrades this before returning.
        var frameOutcome = RenderFrameOutcome.presented
        defer {
            statsRecording.finish(&frameStats) { [self] frameStats, previousStats in
                finalizeFrameStats(&frameStats, previousStats: previousStats, frameStart: frameStart)
            }
            if !statsRecording.finishedAsynchronously {
                completion(frameOutcome)
            }
        }

        guard let cameraNode = cameraOverride ?? scene.activeCamera,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            if previousStats.frameIndex.isMultiple(of: 120) {
                Self.logger.warning(
                    "Skipping frame without camera override='\(cameraOverride?.name ?? "nil")' sceneActiveCamera='\(scene.activeCamera?.name ?? "nil")'"
                )
            }
            frameStats.frameStatus = .skippedNoActiveCamera
            frameOutcome = .skipped
            return
        }

        guard forwardPass.isReady else {
            frameStats.frameStatus = .skippedRendererNotReady
            frameOutcome = .skipped
            return
        }

        guard !usesAsyncWorkerSubmission || !renderWorker.hasAsyncFrameInFlight else {
            // The render loop may tick again while the previous async frame is still encoding.
            // Coalesce that request without publishing a synthetic "not ready" frame: replacing the
            // last real stats row makes diagnostics flicker and can cause SwiftUI overlay churn.
            statsRecording.skipPublish()
            frameOutcome = .coalesced
            return
        }

        // Advance shader time by real elapsed time so it is frame-rate independent.
        if let lastFrameTimestamp {
            time += min(max(frameStart - lastFrameTimestamp, 0), 0.1)
        }
        lastFrameTimestamp = frameStart

        let viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
        let cameraPosition = cameraNode.worldPosition
        sceneRenderCollector.cullsLightsOutsideFrustum = cullsLightsOutsideFrustum
        sceneRenderCollector.useSpatialIndex = useSpatialIndex
        sceneRenderCollector.incrementalIndexUpdatesEnabled = incrementalIndexUpdatesEnabled
        // Only the path-tracer path consumes `sceneItems`; the realtime raster path draws from
        // `renderItems`, so skip building the full pre-cull set otherwise (big per-frame ARC saving).
        sceneRenderCollector.collectsSceneItems = renderMode == .pathTracer
        let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        frameStats.visitedNodeCount = submission.visitedNodeCount
        frameStats.culledMeshCount = submission.culledMeshCount
        frameStats.indexEntriesUpdatedCount = submission.indexEntriesUpdated
        frameStats.indexRebuildCount = submission.indexRebuildCount
        frameStats.indexRefitCount = submission.indexRefitCount
        frameStats.sceneVertexCount = submission.sceneVertexCount
        frameStats.sceneTriangleCount = submission.sceneTriangleCount
        frameStats.lightCount = submission.lights.count

        if renderMode == .pathTracer {
            let scheduledAsynchronously = renderPathTracerPreview(
                scene: scene,
                submission: submission,
                camera: camera,
                usesAsyncWorkerSubmission: usesAsyncWorkerSubmission,
                previousStats: previousStats,
                frameStart: frameStart,
                stats: &frameStats,
                completion: { completion(.presented) }
            )
            if scheduledAsynchronously {
                statsRecording.deferToAsyncCompletion()
            }
            return
        }

        // Wait for a frame slot BEFORE touching the drawable pool: `currentDrawable` blocks on
        // CoreAnimation's small drawable pool, and holding a drawable while also waiting on the
        // frames-in-flight throttle stacks both stalls onto the main thread and extends drawable
        // hold time (Apple guidance: acquire drawables as late as possible).
        let frameThrottleStart = CACurrentMediaTime()
        let frameSlot = framePacer.beginSlot()
        frameStats.cpuFrameThrottleTimeSeconds += CACurrentMediaTime() - frameThrottleStart

        guard let cmd = queue.makeCommandBuffer() else {
            // No command buffer: release the slot directly (drawable not yet touched).
            framePacer.abandonSlot()
            frameStats.frameStatus = .skippedDrawableUnavailable
            return
        }

        // The drawable size comes from the view, not the drawable, so the snapshot/plan/build stages
        // below need no drawable. The render-pass descriptor is now built by the renderer from its own
        // MSAA colour + depth attachments instead of
        // `MTKView.currentRenderPassDescriptor`, which bundled those attachments with the drawable and
        // forced main-actor acquisition. Only the single drawable-tied RPD slot (the MSAA resolve target,
        // or the single-sample colour texture) depends on the drawable, and it is bound late — after the
        // drawable is acquired. Under late acquisition (``MetalFramePacer/usesLateDrawableAcquisition``,
        // the default) the drawable is requested only after snapshot/plan/build succeed, so the scarce
        // drawable is held for the shortest possible window; under eager acquisition (fallback) it is
        // requested up front here.
        let drawableSize = accumulatedStillTarget
            .map { CGSize(width: $0.width, height: $0.height) }
            ?? view?.drawableSize ?? .zero
        // Worker-side acquisition: for async frames with late + worker
        // acquisition on, the drawable is born on the render worker via `CAMetalLayer.nextDrawable()`
        // (bound below), never on main — so it never crosses a thread boundary. Otherwise it is acquired
        // on the main actor via the `MTKView` (eager up front, or late just before submission).
        //
        // The **synchronous** live path (`allowsAsyncWorkerSubmission == false`, e.g. the completionless
        // `render(scene:)`, or the async worker disabled) always acquires on the caller thread: there is
        // no worker frame to acquire inside, `usesAsyncWorkerSubmission` is false, and the pacer's sync
        // branch presents from the caller thread. Acquiring on main is correct there. The offscreen
        // `renderImage` path never goes through this method (no drawable, no pacer) and is unchanged.
        let usesWorkerDrawableAcquisition = usesAsyncWorkerSubmission
            && framePacer.usesLateDrawableAcquisition
            && framePacer.usesWorkerDrawableAcquisition
        let drawableLayer = usesWorkerDrawableAcquisition ? (view?.layer as? CAMetalLayer) : nil
        // If worker acquisition was requested but the view has no `CAMetalLayer`, fall back to main-actor
        // acquisition rather than failing the frame (defensive; MTKView always backs onto one).
        let acquiresDrawableOnWorker = usesWorkerDrawableAcquisition && drawableLayer != nil
        var acquiredDrawable: (any CAMetalDrawable)?
        var cpuDrawableWaitSeconds: CFTimeInterval = 0
        func acquireDrawable() -> Bool {
            let drawableWaitStart = CACurrentMediaTime()
            defer { cpuDrawableWaitSeconds += CACurrentMediaTime() - drawableWaitStart }
            guard let drawable = view?.currentDrawable else {
                return false
            }
            acquiredDrawable = drawable
            return true
        }

        if accumulatedStillTarget == nil, !framePacer.usesLateDrawableAcquisition {
            guard acquireDrawable() else {
                // Frame abandoned before the drawable existed: release the slot directly.
                framePacer.abandonSlot()
                frameStats.cpuDrawableWaitTimeSeconds += cpuDrawableWaitSeconds
                frameStats.frameStatus = .skippedDrawableUnavailable
                return
            }
        }

        // Every path past this point must commit `cmd` so the completion handler
        // releases the acquired frame slot.
        let gpuFrameTime = self.gpuFrameTime
        framePacer.installSlotCompletionHandler(on: cmd, gpuFrameTime: gpuFrameTime)
        let capturedRasterFrameSnapshot = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            settings: forwardRenderSettingsSnapshot(),
            target: forwardRenderTargetSnapshot(drawableSize: drawableSize),
            time: Float(time)
        )
        let usesHiZCullingThisFrame = usesHiZVisibilityCulling
        let workerFrame = renderWorker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: capturedRasterFrameSnapshot,
            frameSlot: frameSlot,
            buildsHiZPyramid: buildsHiZPyramid,
            usesHiZVisibilityCulling: usesHiZCullingThisFrame
        ))
        let rasterFrameSnapshot = workerFrame.input.snapshot
        let shadowFrame = shadowPass.makeFrame(from: rasterFrameSnapshot)
        let shadowStage = makeShadowStagePlan(from: rasterFrameSnapshot, shadowFrame: shadowFrame)
        updateShadowDiagnostics(
            snapshot: rasterFrameSnapshot,
            shadowFrame: shadowFrame,
            pointLights: shadowStage.pointLights,
            spotLights: shadowStage.spotLights,
            shadowSettings: shadowStage.settings
        )
        let hiZFrameDecision = hiZCullingCoordinator.makeFrameDecision(
            frameSlot: frameSlot,
            isEnabled: usesHiZCullingThisFrame,
            snapshot: rasterFrameSnapshot,
            viewProjectionMatrix: viewProjectionMatrix,
            visibilityPass: hiZVisibilityPass
        )
        let hiZCullingSignature = hiZFrameDecision.signature
        let hiZCulledObjectIDs = hiZFrameDecision.culledObjectIDs
        var meshUploadRequestKeys = Set<RenderMeshResourceKey>()
        var meshUploadRequests = frameResourcePreparer.prepareVisibleMeshes(
            submission: submission,
            snapshot: rasterFrameSnapshot,
            culledObjectIDs: hiZCulledObjectIDs,
            requestedKeys: &meshUploadRequestKeys,
            stats: &frameStats
        )
        if shadowStage.needsShadowMeshes {
            meshUploadRequests.append(contentsOf: frameResourcePreparer.prepareShadowMeshes(
                submission: submission,
                snapshot: rasterFrameSnapshot,
                requestedKeys: &meshUploadRequestKeys,
                stats: &frameStats
            ))
        }
        frameResourcePreparer.prepareSelectionWireResources(
            settings: rasterFrameSnapshot.settings.objectOutlines,
            submission: submission,
            snapshot: rasterFrameSnapshot
        )
        let hasRasterTransparentMainItems = forwardPass.hasRasterTransparentMainItems(in: rasterFrameSnapshot)
        let hasRasterShaderAlphaBlendMainItems = forwardPass.hasRasterShaderAlphaBlendMainItems(in: rasterFrameSnapshot)
        let postProcessReady = rasterPostProcessPass.isReady
        let hasWeightedOITPipeline = !hasRasterShaderAlphaBlendMainItems
            && forwardPass.transparentWeightedOITPipelineForRenderPass() != nil
        // TAA replaces MSAA while requested: the frame renders single-sample with a
        // jittered projection and the TAA resolve provides the anti-aliasing.
        let taaRequested = antiAliasingStorage.isTemporal
        let useMSAA = !taaRequested && sampleCount > 1 && forwardPass.hasMultisamplePipeline && resolvedDepthTexture != nil
        let framePlan = renderWorker.makeFramePlan(
            for: workerFrame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: postProcessReady,
                hasRasterTransparentMainItems: hasRasterTransparentMainItems,
                hasWeightedOITPipeline: hasWeightedOITPipeline,
                usesMSAA: useMSAA
            )
        )
        // The graph owns its colour-pipeline intermediates (scene colour, refraction source,
        // weighted-OIT accumulation/revealage) in the transient pool; nothing is allocated here.
        let usesRefractionSplit = framePlan.wantsRefractionSplit
        let usesWeightedOIT = framePlan.wantsWeightedOIT
        let sceneColorActive = framePlan.sceneColorActive

        // Realtime render scale (`rasterResolutionScale`): when `< 1`, the whole raster scene+post
        // pipeline (forward + transparent/refraction/OIT + SSR + volumetrics + post) renders at
        // `scale × native` into renderer-owned reduced targets, then a final upscale writes the
        // full-resolution drawable; editor chrome (foreground + grid/gizmo/selection/overlays/handles)
        // draws at full drawable resolution on top, so it stays crisp. Requires the HDR scene-color
        // path (post ready) so the reduced scene color has somewhere to land before the upscale; at
        // full scale (`1`) or without it, this is byte-identical to the native path. The reduced size
        // is at least 1×1, and clamped so a rounded scale of 1 short-circuits to the native path.
        let rasterScale = rasterResolutionScaleStorage
        let drawableWidth = rasterFrameSnapshot.target.width
        let drawableHeight = rasterFrameSnapshot.target.height
        let scaledRenderWidth = max(1, Int((Float(drawableWidth) * rasterScale).rounded()))
        let scaledRenderHeight = max(1, Int((Float(drawableHeight) * rasterScale).rounded()))
        let scaledTargets: ScaledForwardTargets? = (
            rasterScale < 1
            && sceneColorActive
            && reducedResolutionCompositePass != nil
            && (scaledRenderWidth < drawableWidth || scaledRenderHeight < drawableHeight)
        ) ? scaledForwardTargets(width: scaledRenderWidth, height: scaledRenderHeight, sampleCount: useMSAA ? sampleCount : 1)
          : nil
        let usesRasterRenderScale = scaledTargets != nil
        if !usesRasterRenderScale {
            // Release the reduced targets when the frame renders at native resolution.
            scaledForwardColorTexture = nil
            scaledForwardDepthTexture = nil
            scaledResolvedDepthTexture = nil
            scaledChromeDepthTexture = nil
        }
        // The scene+post passes render at this size; the drawable stays at native size and receives the
        // upscaled result (render-scale) or is written directly (native path).
        let renderWidth = usesRasterRenderScale ? scaledRenderWidth : drawableWidth
        let renderHeight = usesRasterRenderScale ? scaledRenderHeight : drawableHeight
        let renderViewportSize = usesRasterRenderScale
            ? CGSize(width: renderWidth, height: renderHeight)
            : drawableSize
        // Diagnostics: the active MSAA sample count and the size the scene+post passes ran at (equals
        // the drawable size at full scale, reduced under render scale before the upscale to the drawable).
        frameStats.rasterSampleCount = useMSAA ? sampleCount : 1
        frameStats.rasterRenderWidth = renderWidth
        frameStats.rasterRenderHeight = renderHeight
        // Under render scale, editor chrome (selection outline/wire, overlays) draws at full resolution
        // over the upscaled scene, so it needs a full-drawable-size depth to test against — the reduced
        // resolved depth would trip Metal's attachment-size validation. A full-size depth-only pre-pass
        // (below) fills this; at full scale chrome uses the native forward depth directly.
        let chromeDepthTexture: MTLTexture? = usesRasterRenderScale
            ? scaledChromeDepthTexture(width: drawableWidth, height: drawableHeight)
            : nil

        // Build the forward render-pass descriptor from renderer-owned attachments
        // (native path) or the render-scale reduced targets, instead of `MTKView.currentRenderPassDescriptor`.
        // At full scale the renderer owns the MSAA colour + depth attachments (`nativeForwardTargets`); the
        // one drawable-dependent slot (MSAA resolve target / single-sample colour texture) is bound *after*
        // the drawable is acquired below. This is what lets the whole snapshot/plan/build stage — and, with
        // worker-side acquisition, the acquisition itself — run without depending on the view's RPD.
        let rpd: MTLRenderPassDescriptor
        let nativeForwardColor: MTLTexture?
        if let scaledTargets {
            // Render scale: forward renders into the renderer-owned reduced colour/depth attachments; the
            // drawable receives only the final upscale (no drawable slot in this RPD).
            rpd = MTLRenderPassDescriptor()
            rpd.colorAttachments[0].texture = scaledTargets.color
            rpd.colorAttachments[0].loadAction = .clear
            rpd.colorAttachments[0].clearColor = clearColor(for: submission.environment.background)
            rpd.colorAttachments[0].storeAction = .store
            rpd.colorAttachments[0].resolveTexture = nil
            rpd.depthAttachment.texture = scaledTargets.depth
            rpd.depthAttachment.loadAction = .clear
            rpd.depthAttachment.clearDepth = 1.0
            rpd.depthAttachment.storeAction = .store
            nativeForwardColor = nil
        } else {
            guard let targets = nativeForwardTargets(
                width: drawableWidth,
                height: drawableHeight,
                sampleCount: useMSAA ? sampleCount : 1
            ) else {
                frameStats.frameStatus = .skippedRendererNotReady
                cmd.commit()
                return
            }
            rpd = makeLiveForwardRenderPassDescriptor(
                targets: targets,
                useMSAA: useMSAA,
                background: submission.environment.background
            )
            nativeForwardColor = targets.color
        }

        // Binds the drawable's texture into the two frame-graph sites that depend on it: the forward
        // RPD's drawable-dependent colour slot (native path only) and `context.drawableTexture` (read by
        // the drawable-writing post/upscale/foreground/chrome nodes). Runs either on the main actor now
        // (eager/late-main acquisition) or on the render worker immediately after `nextDrawable()`
        // (worker acquisition). Under MSAA the drawable is the resolve target of the renderer-owned MSAA
        // colour attachment; single-sample, it is the colour attachment texture itself. The forward node
        // retargets the colour attachment to the graph's scene-colour transient when the frame runs the
        // HDR/post pipeline (`sceneColorActive`), so the drawable colour binding only takes effect when
        // the forward pass writes the drawable directly.
        let context = MetalFrameContext()
        func bindDrawableTexture(_ drawableTexture: MTLTexture) {
            if !usesRasterRenderScale {
                if useMSAA, nativeForwardColor != nil {
                    rpd.colorAttachments[0].resolveTexture = drawableTexture
                } else {
                    rpd.colorAttachments[0].texture = drawableTexture
                }
            }
            context.drawableTexture = drawableTexture
        }

        // Main-actor acquisition (eager fallback, late-main fallback): request the drawable here — after
        // snapshot/prepare/plan/build under late acquisition, up front under eager — and bind its texture
        // now. Worker acquisition skips this: the drawable is acquired + bound inside the worker body so
        // it never crosses a thread (`acquireDrawableOnWorker` below).
        if let stillTarget = accumulatedStillTarget {
            // Accumulated-still frame: the offscreen target plays the drawable's role; nothing is
            // acquired or presented (the pacer's `rendersOffscreenTarget` branch commits directly).
            bindDrawableTexture(stillTarget)
        } else if !acquiresDrawableOnWorker {
            if framePacer.usesLateDrawableAcquisition, acquiredDrawable == nil {
                guard acquireDrawable() else {
                    // `cmd` already carries the slot-completion handler, so committing it (empty) releases
                    // the frame slot; do not also `abandonSlot()`, which would double-release.
                    frameStats.cpuDrawableWaitTimeSeconds += cpuDrawableWaitSeconds
                    frameStats.frameStatus = .skippedDrawableUnavailable
                    cmd.commit()
                    return
                }
            }
            guard let drawable = acquiredDrawable else {
                frameStats.cpuDrawableWaitTimeSeconds += cpuDrawableWaitSeconds
                frameStats.frameStatus = .skippedDrawableUnavailable
                cmd.commit()
                return
            }
            bindDrawableTexture(drawable.texture)
        }
        frameStats.cpuDrawableWaitTimeSeconds += cpuDrawableWaitSeconds

        // The renderer owns the forward MSAA colour + depth attachments. We additionally resolve
        // the depth into a single-sample texture so the post-resolve passes (raster bloom, selection
        // mask/outline, wire, overlays) depth-test against a matching texture. Raster bloom resolves scene
        // colour to an intermediate texture first, then composites into the drawable before editor chrome.
        let runsHiZPyramid = framePlan.runsHiZPyramid
        let runsHiZVisibility = framePlan.runsHiZVisibility
        let needsHiZDepthSource = framePlan.needsHiZDepthSource
        // The single-sample depth the MSAA forward pass resolves into: the reduced resolved depth under
        // render scale, else the renderer's native `resolvedDepthTexture`.
        let forwardResolvedDepth = usesRasterRenderScale ? scaledTargets?.resolvedDepth : resolvedDepthTexture
        let hiZDepthSource: MTLTexture?
        if needsHiZDepthSource {
            let hiZForwardDepth = updateHiZForwardDepthTexture(
                matching: rpd.depthAttachment.texture,
                sampleCount: useMSAA ? sampleCount : 1
            )
            if let hiZForwardDepth {
                rpd.depthAttachment.texture = hiZForwardDepth
            }
            hiZDepthSource = hiZForwardDepth
        } else {
            hiZForwardDepthTexture = nil
            hiZDepthSource = nil
        }
        if useMSAA {
            rpd.depthAttachment.storeAction = .storeAndMultisampleResolve
            rpd.depthAttachment.resolveTexture = forwardResolvedDepth
            rpd.depthAttachment.depthResolveFilter = .sample0
        } else {
            rpd.depthAttachment.storeAction = .store
        }
        let postForwardDepth = useMSAA ? forwardResolvedDepth : rpd.depthAttachment.texture
        guard let forwardPipeline = forwardPass.pipelineForRenderPass(useMSAA: useMSAA) else {
            frameStats.frameStatus = .skippedRendererNotReady
            cmd.commit()
            return
        }

        // Rebuild or restore the IBL maps if the HDR environment changed (cheap no-op otherwise).
        prepareEnvironmentIBLIfNeeded()
        prepareAtmosphereLUTIfNeeded(cameraPosition: cameraPosition, lights: submission.lights)

        // The realtime raster colour pipeline is assembled by MetalFrameGraphBuilder
        // (transient declarations + named render-graph nodes) instead of an inline closure wall, then
        // submitted through the render worker. The builder's node bodies are byte-identical to the
        // former inline passes; they share the frame's mutable state through `context` (a reference
        // type) and accumulate stats into `statsBox` (escaping node closures cannot capture the
        // `renderFrame`-local `frameStats`). The drawable-writing nodes read `context.drawableTexture`,
        // which is bound just before execution — the seam the pacer uses for late/worker acquisition.
        // (`context` was created above so `bindDrawableTexture` can target it; it is drawable-bound on
        // main here, or on the worker just before the graph executes.)
        let statsBox = MetalFrameStatsBox(frameStats)

        // MARK: TAA frame state
        // Active when requested and the frame runs the HDR scene-color pipeline in the shaded
        // view; the velocity + TAA resolve nodes are added by the graph assembly. Everything here
        // is main-actor state, applied while no worker frame is in flight (the coalescing guard
        // above), so the passes are never mutated mid-encode.
        let taaActive = taaRequested
            && sceneColorActive
            && velocityPass.isReady
            && temporalAAPass.isReady
            && rasterFrameSnapshot.settings.debugViewMode == .shaded
        // HDR ordering: while TAA is active the scene-color pipeline runs scene-referred HDR —
        // the transient becomes `Self.hdrSceneColorFormat`, the forward/sky/particle writers defer
        // exposure + tone mapping (frame-uniform flag), OIT composes into the HDR scene color
        // before the resolve, TAA accumulates/clamps HDR, and the post composite tone-maps at the
        // end. Requires the format-matched opaque pipeline variant; if that build fails
        // (allocation), TAA still runs in the display-referred space for this frame.
        var hdrOrderingActive = taaActive
        var hdrForwardPipeline: MTLRenderPipelineState?
        if hdrOrderingActive {
            hdrForwardPipeline = forwardPass.formatMatchedOpaquePipeline(colorFormat: Self.hdrSceneColorFormat)
            if hdrForwardPipeline == nil { hdrOrderingActive = false }
        }
        // SSGI: requires the full TAA chain — the velocity depth/motion targets and
        // the HDR-resolved scene color are its inputs (see RendererScreenSpaceGISettings). An
        // SSGI-off (or MSAA) frame adds no passes and no bindings — byte-identical.
        let ssgiActive = taaActive
            && hdrOrderingActive
            && globalIlluminationStorage.screenSpaceGI.isEnabled
            && ssgiPass.isReady
        var taaJitter = SIMD2<Float>.zero
        // GTAO temporal dither frame (grazing-angle banding fix): while TAA runs, the AO noise
        // advances with the same frame index the projection jitter uses, so the dither realization
        // changes every frame instead of sticking to the screen. 0 (the deterministic pattern) for
        // TAA-off frames and stills. Wrapped so the shader-side fract() stays well-conditioned in
        // float precision.
        var temporalDitherFrame: Float = 0
        if taaRequested {
            /// Restarts accumulation and re-arms the bounded settle window. SSGI shares the TAA
            /// invalidation triggers (same discontinuities invalidate both histories).
            func restartTemporalHistory() {
                velocityPass.invalidateHistory()
                temporalAAPass.invalidateHistory()
                ssgiPass.invalidateHistory()
                taaPreviousViewProjection = nil
                taaSettleFramesRemaining = Self.taaSettleFrameCount
            }
            if taaHistoryInvalidationPending {
                taaHistoryInvalidationPending = false
                restartTemporalHistory()
            }
            // SSGI enable toggled since the last frame: drop only its history here (frame top, no
            // worker in flight), matching the old setter's SSGI-only semantics without the race.
            if ssgiHistoryInvalidationPending {
                ssgiHistoryInvalidationPending = false
                ssgiPass.invalidateHistory()
            }
            // Content discontinuities: a different scene object or a camera teleport restarts
            // accumulation instead of reprojecting across the cut (per-pixel off-screen rejection
            // and the neighborhood clamp cover anything below the teleport threshold).
            let sceneIdentity = ObjectIdentifier(scene)
            if taaSceneIdentity != sceneIdentity {
                if taaSceneIdentity != nil { restartTemporalHistory() }
                taaSceneIdentity = sceneIdentity
            }
            if let previousPosition = taaPreviousCameraPosition,
               (cameraPosition - previousPosition).length() > antiAliasingStorage.temporalCameraTeleportDistance {
                restartTemporalHistory()
            }
            taaPreviousCameraPosition = cameraPosition
        }
        if taaActive {
            // Settle window: re-arm while history is converging (camera or object motion, or a
            // restart above), decrement once per rendered static frame. Compared on the
            // *unjittered* matrix so jitter itself never re-arms the window.
            let cameraMoved = taaPreviousViewProjection.map { $0.m != viewProjectionMatrix.m } ?? true
            if cameraMoved || velocityPass.hadObjectMotionLastEncode {
                taaSettleFramesRemaining = Self.taaSettleFrameCount
            } else if taaSettleFramesRemaining > 0 {
                taaSettleFramesRemaining -= 1
            }
            taaPreviousViewProjection = viewProjectionMatrix
            taaJitter = MetalTemporalAAPass.jitterOffset(index: taaFrameIndex)
            temporalDitherFrame = Float(taaFrameIndex % 1024)
            taaFrameIndex &+= 1
        } else {
            taaSettleFramesRemaining = 0
            if taaWasActiveLastFrame {
                // TAA bypassed this frame (mode switch, debug view, missing scene color): drop
                // the history so a later frame never reprojects stale content. SSGI depends on
                // the TAA chain, so its history (and injection output) drops with it.
                velocityPass.invalidateHistory()
                temporalAAPass.invalidateHistory()
                ssgiPass.invalidateHistory()
                taaPreviousViewProjection = nil
            }
        }
        taaWasActiveLastFrame = taaActive
        // Jittered projection: an NDC-space translation prepended to the frame's view-projection.
        // Every pass rendering through the graph shares it (forward/transparent/sky/SSR/
        // volumetrics/particles and editor chrome), so depth stays self-consistent; the ±½px
        // chrome wobble under TAA is a documented slice-1 residual. Motion vectors use the
        // unjittered matrix (jitter-free MVs — PT/MetalFX convention).
        let frameViewProjectionMatrix: Matrix4x4
        if taaActive, taaJitter != .zero, renderWidth > 0, renderHeight > 0 {
            let ndcJitter = Vector3(
                2 * taaJitter.x / Float(renderWidth),
                -2 * taaJitter.y / Float(renderHeight),
                0
            )
            frameViewProjectionMatrix = Matrix4x4.translation(ndcJitter) * viewProjectionMatrix
        } else {
            frameViewProjectionMatrix = viewProjectionMatrix
        }

        let graphInputs = MetalFrameGraphBuilder.FrameGraphInputs(
            commandBuffer: cmd,
            renderPassDescriptor: rpd,
            rasterFrameSnapshot: rasterFrameSnapshot,
            submission: submission,
            shadowFrame: shadowFrame,
            shadowStage: shadowStage,
            viewProjectionMatrix: frameViewProjectionMatrix,
            vp: frameViewProjectionMatrix.metalSIMD,
            cameraPosition: cameraPosition,
            frameSlot: frameSlot,
            drawableSize: drawableSize,
            sceneColorActive: sceneColorActive,
            usesRefractionSplit: usesRefractionSplit,
            usesWeightedOIT: usesWeightedOIT,
            useMSAA: useMSAA,
            sampleCount: sampleCount,
            runsHiZPyramid: runsHiZPyramid,
            runsHiZVisibility: runsHiZVisibility,
            hiZCullingSignature: hiZCullingSignature,
            hiZCulledObjectIDs: hiZCulledObjectIDs,
            hiZDepthSource: hiZDepthSource,
            usesRasterRenderScale: usesRasterRenderScale,
            renderWidth: renderWidth,
            renderHeight: renderHeight,
            renderViewportSize: renderViewportSize,
            chromeDepthTexture: chromeDepthTexture,
            postForwardDepth: postForwardDepth,
            forwardPipeline: hdrForwardPipeline ?? forwardPipeline,
            taaActive: taaActive,
            taaFeedback: antiAliasingStorage.temporalFeedback,
            temporalDitherFrame: temporalDitherFrame,
            unjitteredViewProjectionMatrix: viewProjectionMatrix,
            hdrOrderingActive: hdrOrderingActive,
            ssgiActive: ssgiActive
        )
        let graphBuilder = MetalFrameGraphBuilder(renderer: self, inputs: graphInputs)
        guard let compiledGraph = graphBuilder.build(context: context, statsBox: statsBox) else {
            frameStats = statsBox.stats
            cmd.commit()
            return
        }

        // Worker-side acquisition closure: runs on the render worker, acquires the drawable via
        // `CAMetalLayer.nextDrawable()` (may block; may return nil when the pool is exhausted), and binds
        // its texture into the RPD colour slot + `context` — the two frame-graph sites that need it. The
        // drawable it creates is used (bound), rendered into, and presented entirely inside the worker
        // body (see `MetalFramePacer.submit`), so it never crosses a thread boundary. Returns nil on a nil
        // `nextDrawable()`, which the pacer maps to a `.skippedDrawableUnavailable` frame. `nil` closure ⇒
        // the drawable was acquired + bound on main above.
        let acquireDrawableOnWorker: (() -> (any CAMetalDrawable)?)?
        if acquiresDrawableOnWorker, let drawableLayer {
            acquireDrawableOnWorker = {
                guard let workerDrawable = drawableLayer.nextDrawable() else { return nil }
                bindDrawableTexture(workerDrawable.texture)
                return workerDrawable
            }
        } else {
            acquireDrawableOnWorker = nil
        }

        statsBox.stats.cpuMainPreparationTimeSeconds = max(
            0,
            CACurrentMediaTime() - frameStart
                - statsBox.stats.cpuDrawableWaitTimeSeconds
                - statsBox.stats.cpuFrameThrottleTimeSeconds
        )

        // Hand the built frame to the pacer, which owns the worker-vs-main submission policy and
        // present/commit-on-worker. The renderer supplies only the frame-specific hooks (buffer upload,
        // drawable acquisition, cache prune, async stats finalize) as closures; the pacer commits `cmd`
        // exactly once.
        let submitRequest = MetalFramePacer.SubmitRequest(
            commandBuffer: cmd,
            drawable: acquiresDrawableOnWorker ? nil : acquiredDrawable,
            acquireDrawableOnWorker: acquireDrawableOnWorker,
            statsBox: statsBox,
            context: context,
            framePlan: framePlan,
            async: usesAsyncWorkerSubmission,
            rendersOffscreenTarget: accumulatedStillTarget != nil,
            uploadBuffers: {
                self.resourceCache.uploadBuffers(
                    for: meshUploadRequests,
                    frameSlot: frameSlot,
                    stats: &statsBox.stats
                )
            },
            runGraph: compiledGraph.execute,
            prune: { self.pruneRendererCachesIfNeeded(scene: scene, submission: submission, stats: &statsBox.stats) },
            finalizeAsyncStats: {
                statsRecording.finishFromAsyncCompletion(&statsBox.stats) { [self] frameStats, previousStats in
                    finalizeFrameStats(&frameStats, previousStats: previousStats, frameStart: frameStart)
                }
            },
            completion: { completion(.presented) }
        )
        switch framePacer.submit(submitRequest, renderWorker: renderWorker) {
        case .submittedSynchronously:
            // The synchronous path already committed; hand the accumulated stats back to the local so
            // the `defer` finalizes+publishes them.
            frameStats = statsBox.stats
        case .submittedAsynchronously:
            statsRecording.deferToAsyncCompletion()
        case .coalesced:
            frameStats.frameStatus = .skippedRendererNotReady
            frameOutcome = .coalesced
        }
    }


    /// Assembles and compiles the realtime-raster colour frame graph for one live frame.
    ///
    /// This is the R-plan step-3 body of ``MetalFrameGraphBuilder``: it declares the colour pipeline's
    /// transients, adds every render-graph node, compiles the graph, and resolves the pool-allocated
    /// transients into `context`. Kept on `MetalRenderer` (rather than in the builder struct) so the
    /// node closures retain direct access to the renderer's private pass objects and encode helpers;
    /// the builder is the public seam that calls it. The node bodies are byte-for-byte the code that
    /// previously ran inline in `renderFrame` — only their captured locals now come from `inputs`, their
    /// stats accumulate into `statsBox`, and the drawable-writing nodes read `context.drawableTexture`
    /// (bound late by ``MetalFramePacer``) instead of a captured drawable.
    ///
    /// - Returns: the compiled graph + its execute closure, or `nil` if compile / transient allocation
    ///   failed (the reason is written to `statsBox.stats.frameStatus`; the caller commits the buffer).
    func assembleFrameGraph(
        inputs: MetalFrameGraphBuilder.FrameGraphInputs,
        context: MetalFrameContext,
        statsBox: MetalFrameStatsBox
    ) -> MetalFrameGraphBuilder.CompiledFrameGraph? {
        // Alias the frame-planning inputs back to the local names the moved node bodies use, so the
        // relocated graph code stays byte-identical to its former inline form.
        let cmd = inputs.commandBuffer
        let rpd = inputs.renderPassDescriptor
        let rasterFrameSnapshot = inputs.rasterFrameSnapshot
        let submission = inputs.submission
        let shadowFrame = inputs.shadowFrame
        let shadowStage = inputs.shadowStage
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
        let drawsForegroundLayer = Self.hasForegroundLayerItems(in: rasterFrameSnapshot)
        let foregroundForwardPass = forwardPass
        let foregroundPipeline = drawsForegroundLayer ? foregroundForwardPass.singleSamplePipeline : nil
        let foregroundTransparentPipeline = drawsForegroundLayer
            ? foregroundForwardPass.transparentPipelineForRenderPass(useMSAA: false)
            : nil
        let foregroundDepthTexture = drawsForegroundLayer
            ? updateForegroundDepthTexture(to: drawableSize)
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
        let sceneColorFormat = hdrOrderingActive ? Self.hdrSceneColorFormat : configuration.colorPixelFormat
        let sceneColorResource: RenderGraph.ResourceHandle? = sceneColorActive
            ? graph.declareTransient("sceneColor", descriptor: transientDescriptor(sceneColorFormat, [.renderTarget, .shaderRead]))
            : nil
        // Render scale: the post pass writes into this reduced-size drawable-format target (instead of
        // straight to the drawable), which a final upscale pass magnifies to the full-resolution drawable.
        // Declared at the reduced graph size; `nil` at full scale (post writes the drawable directly).
        let scaledPostOutputResource: RenderGraph.ResourceHandle? = usesRasterRenderScale
            ? graph.declareTransient("rasterScaledColor", descriptor: transientDescriptor(configuration.colorPixelFormat, [.renderTarget, .shaderRead]))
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
        // The composite's `.depthAware` upsample samples the reduced depth in the fragment, so the
        // texture needs `.shaderRead` on top of `.renderTarget` (follow-up: render-target-only
        // usage tripped Metal's draw validation on the live path).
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
            && rasterFrameSnapshot.settings.debugViewMode == .shaded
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
            && rasterFrameSnapshot.settings.debugViewMode == .shaded
            && postForwardDepth?.usage.contains(.shaderRead) == true
        let aoDenoiseActive = usesDedicatedAO && ambientOcclusionSettings.usesDenoise
        let aoTemporalActive = usesDedicatedAO && inputs.taaActive
        if !aoTemporalActive {
            // TAA toggled off (or AO inactive this frame): stale history must not blend into the
            // next temporal frame.
            ambientOcclusionPass?.resetHistory()
        }
        let aoWidth = max(1, Int((Float(graphWidth) * ambientOcclusionSettings.resolutionScale).rounded()))
        let aoHeight = max(1, Int((Float(graphHeight) * ambientOcclusionSettings.resolutionScale).rounded()))
        let aoTextureDescriptor = RenderGraph.RenderGraphTextureDescriptor(
            width: aoWidth, height: aoHeight, format: MTLPixelFormat.r16Float.rawValue,
            usage: MTLTextureUsage([.renderTarget, .shaderRead]).rawValue)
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
        graph.addPass("shadows", writes: [shadowMapsResource]) { [self] in
            guard context.pipelineFailure == nil else { return }
            encodeShadows(
                snapshot: rasterFrameSnapshot,
                shadowFrame: shadowFrame,
                shadowStage: shadowStage,
                commandBuffer: cmd,
                stats: &statsBox.stats
            )
            context.rtShadowPlan = planRayTracedShadows(
                lights: rasterFrameSnapshot.lights,
                settings: rasterFrameSnapshot.settings.shadowSettings
            )
            context.forwardEnvironment = forwardEnvironmentBindings()
            context.forwardShadows = forwardShadowBindings(
                for: shadowStage,
                rtShadowLayers: context.rtShadowPlan.layerForLightIndex
            )
            context.forwardOptions = forwardRenderOptions(from: rasterFrameSnapshot.settings)
            context.frameUniforms = forwardPass.makeFrameUniforms(
                snapshot: rasterFrameSnapshot, viewProjection: vp, cameraPosition: cameraPosition,
                time: rasterFrameSnapshot.time,
                shadowFrame: shadowFrame, environment: context.forwardEnvironment,
                shadows: context.forwardShadows, options: context.forwardOptions
            )
            if hdrOrderingActive {
                // HDR ordering: every world-content writer that shares these frame uniforms
                // (forward, sky, particles, section-cut caps, transparents) emits scene-referred
                // linear HDR; the post composite applies exposure + tone mapping at the end.
                context.frameUniforms.viewTransformOptions = SIMD4<Float>(1, 0, 0, 0)
            }
            // Animated volumetric dither: slide the march's gradient-noise pattern per frame so the
            // TAA history averages it out (a static pattern converges to the same noise — the
            // viewport shimmer). Zero when TAA is off, keeping TAA-off frames byte-identical.
            context.frameUniforms.volumetricRender.y = inputs.temporalDitherFrame
            // SSGI injection: bind *last* frame's accumulated bounce (the `ssgi` node writes
            // this frame's output after the TAA resolve, for the next frame). No output yet
            // (first frame, post-invalidation) leaves the flag zero — ambient/IBL only.
            if inputs.ssgiActive, let injection = ssgiPass.injectionTexture {
                context.forwardEnvironment.ssgiTexture = injection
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
        graph.addPass("rtShadows", reads: [shadowMapsResource], writes: [rtShadowMaskResource]) { [self] in
            guard context.pipelineFailure == nil, context.rtShadowPlan.isActive else { return }
            guard let result = encodeRayTracedShadowMask(
                plan: context.rtShadowPlan,
                snapshot: rasterFrameSnapshot,
                submission: submission,
                viewProjection: vp,
                width: graphWidth,
                height: graphHeight,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                stats: &statsBox.stats
            ) else {
                // Fallback: drop RT for this frame so forward samples shadow maps instead.
                context.forwardShadows.rtShadowLayers = []
                context.frameUniforms.rtShadowOptions = .zero
                return
            }
            context.forwardShadows.rtShadowMaskTexture = result.mask
            context.frameUniforms.rtShadowOptions = SIMD4<Float>(1, Float(result.layerCount), 0, 0)
        }

        let forwardWrites = [forwardTarget, forwardDepthResource]
            + (sceneColorResource == nil ? [worldColorCompleteResource] : [])
        graph.addPass("forward", reads: [shadowMapsResource, rtShadowMaskResource], writes: forwardWrites) { [self] in
            guard context.pipelineFailure == nil else { return }
            // GPU light tiling (opt-in): build the per-tile light lists via a compute pass on cmd
            // before the forward render encoder; the transparent node reuses the same bindings.
            if useGPULightTiling, context.lightTiles == nil {
                context.lightTiles = forwardPass.computeForwardLightTilesGPU(
                    snapshot: rasterFrameSnapshot,
                    viewProjection: vp,
                    viewportSize: renderViewportSize,
                    frameSlot: frameSlot,
                    commandBuffer: cmd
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
                sceneEnvironment: submission.environment,
                environment: context.forwardEnvironment,
                frameUniforms: context.frameUniforms,
                viewProjection: viewProjectionMatrix,
                cameraPosition: cameraPosition,
                lights: rasterFrameSnapshot.lights,
                atmosphere: rasterFrameSnapshot.settings.atmosphere,
                atmosphereTransmittanceLUT: environmentCoordinator.transmittanceLUT,
                encoder: enc,
                targetColorFormat: hdrOrderingActive ? sceneColorFormat : nil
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
            // HDR ordering: every pipeline binding into the HDR scene color needs the
            // format-matched variant (the passed-in `forwardPipeline` already is one).
            let inlineTransparentPipeline = hdrOrderingActive
                ? forwardPass.reducedTargetTransparentPipeline(colorFormat: sceneColorFormat)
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
                stats: &statsBox.stats,
                frameSlot: frameSlot,
                layerMode: usesRefractionSplit ? .opaqueOnly : .all,
                precomputedTileBindings: context.lightTiles,
                hiZCulledObjectIDs: hiZCulledObjectIDs,
                sampleCount: useMSAA ? sampleCount : 1,
                targetColorFormat: hdrOrderingActive ? sceneColorFormat : nil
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
                sampleCount: useMSAA ? sampleCount : 1
            )
            particlePass.encode(
                batches: rasterFrameSnapshot.particleBatches,
                frameUniforms: forwardFrameU,
                cameraRight: rasterFrameSnapshot.camera.right,
                cameraUp: rasterFrameSnapshot.camera.up,
                colorFormat: sceneColorFormat,
                depthFormat: .depth32Float,
                sampleCount: useMSAA ? sampleCount : 1,
                resourceCache: resourceCache,
                stats: &statsBox.stats,
                encoder: enc
            )
            enc.endEncoding()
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
            graph.addPass("hizBuild", reads: [forwardDepthResource], writes: [hizPyramidResource]) { [self] in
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
                graph.addPass("hizVisibility", reads: [hizPyramidResource], writes: [hizVisibilityResource]) { [self] in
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
            graph.addPass("volumetrics", reads: [shadowMapsResource, forwardDepthResource], writes: [volumetricScatterResource, volumetricDepthResource]) { [self] in
                guard context.pipelineFailure == nil else { return }
                guard let volumetricPass,
                      let graphVolumetricScatter = context.volumetricScatter,
                      let graphVolumetricDepth = context.volumetricDepth,
                      let lightBuffer = forwardPass.makeVolumetricLightBuffer(
                          snapshot: rasterFrameSnapshot,
                          shadows: context.forwardShadows,
                          frameSlot: frameSlot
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
            graph.addPass("volumetricComposite", reads: [volumetricScatterResource, volumetricDepthResource], writes: [sceneColorResource]) { [self] in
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
            graph.addPass("transparent", reads: [sceneColorResource], writes: transparentWrites) { [self] in
                guard context.pipelineFailure == nil else { return }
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

                let transparentDescriptor: MTLRenderPassDescriptor
                if usesWeightedOIT, let graphOITTargets = context.oitTargets {
                    transparentDescriptor = rasterPostProcessPass.makeWeightedOITRenderPassDescriptor(
                        targets: graphOITTargets,
                        depthTexture: postForwardDepth
                    )
                } else {
                    transparentDescriptor = makeDrawableLoadRenderPassDescriptor(
                        drawableTexture: graphSceneColor,
                        depthTexture: postForwardDepth
                    )
                }
                guard let transparentEncoder = cmd.makeRenderCommandEncoder(descriptor: transparentDescriptor) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }

                var transparentFrameU = context.frameUniforms!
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
                    stats: &statsBox.stats,
                    frameSlot: frameSlot,
                    layerMode: .transparentOnly,
                    refractionTexture: context.refraction,
                    precomputedTileBindings: context.lightTiles,
                    sampleCount: 1,
                    usesWeightedOIT: usesWeightedOIT,
                    targetColorFormat: hdrOrderingActive && !usesWeightedOIT ? sceneColorFormat : nil
                )
                context.frameUniforms = transparentFrameU
                transparentEncoder.endEncoding()
            }
        }

        // Draw the reduced-resolution-flagged shells into the smaller HDR target, then composite the
        // result source-over into scene color at full resolution (before SSR/post/tone-map).
        if usesReducedResolution,
           let reducedColorResource,
           let reducedDepthResource,
           let sceneColorResource {
            graph.addPass("reducedResolutionTransparent", writes: [reducedColorResource, reducedDepthResource]) { [self] in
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
                        commandBuffer: cmd
                    )
                    : nil
                let rpd = MTLRenderPassDescriptor()
                rpd.colorAttachments[0].texture = graphReducedColor
                rpd.colorAttachments[0].loadAction = .clear
                rpd.colorAttachments[0].storeAction = .store
                rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
                rpd.depthAttachment.texture = graphReducedDepth
                rpd.depthAttachment.loadAction = .clear
                // The `.depthAware` composite samples this depth after the pass — `.dontCare` would
                // leave it undefined (follow-up; bilinear never reads it, so skip the store).
                rpd.depthAttachment.storeAction = reducedUpsampleFilter == .depthAware ? .store : .dontCare
                rpd.depthAttachment.clearDepth = 1.0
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
            graph.addPass("reducedResolutionComposite", reads: [reducedColorResource], writes: [sceneColorResource]) { [self] in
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

        // Reduced-resolution SSAO: estimate occlusion at `ambientOcclusion.resolutionScale × native`
        // against the resolved opaque depth. The post composite reads this factor and upsamples it,
        // so it must be ordered before the post pass (the read edge below enforces that).
        if usesDedicatedAO,
           let ambientOcclusionResource,
           let aoFullDepth = postForwardDepth {
            let usesReducedResolution = ambientOcclusionSettings.usesReducedResolution
            graph.addPass("ambientOcclusion", reads: [forwardDepthResource], writes: [ambientOcclusionResource]) { [self] in
                guard context.pipelineFailure == nil else { return }
                guard let ambientOcclusionPass, let graphAmbientOcclusion = context.ambientOcclusion else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                let projection = rasterFrameSnapshot.camera.projectionMatrix
                let aoUniforms = GPURasterPostUniforms(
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
                ambientOcclusionPass.encode(
                    sceneDepth: aoFullDepth,
                    target: graphAmbientOcclusion,
                    postUniforms: aoUniforms,
                    commandBuffer: cmd
                )
                statsBox.stats.usedReducedResolutionAmbientOcclusion = usesReducedResolution
            }
        }

        if aoTemporalActive,
           let ambientOcclusionResource,
           let ambientOcclusionTemporalResource,
           let velocityMotionResource {
            graph.addPass(
                "aoTemporal",
                reads: [ambientOcclusionResource, velocityMotionResource],
                writes: [ambientOcclusionTemporalResource]
            ) { [self] in
                guard context.pipelineFailure == nil else { return }
                guard let ambientOcclusionPass,
                      let graphAmbientOcclusion = context.ambientOcclusion,
                      let graphTemporal = context.ambientOcclusionTemporal else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                let projection = rasterFrameSnapshot.camera.projectionMatrix
                let aoUniforms = GPURasterPostUniforms(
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
                // Missing motion target (first frame edge) → fall back to the raw estimate so the
                // composite never reads an unwritten transient. Written as direct statements, not
                // an Optional.map closure: a closure formed inside this @MainActor-typed graph
                // closure reifies MainActor isolation, and the stdlib's dynamic check then aborts
                // on the render worker (dispatch_assert_queue_fail — editor crash on scene open).
                var accumulated = false
                if let motion = velocityPass.motionTexture {
                    accumulated = ambientOcclusionPass.encodeTemporal(
                        current: graphAmbientOcclusion,
                        motion: motion,
                        target: graphTemporal,
                        feedback: 0.9,
                        postUniforms: aoUniforms,
                        commandBuffer: cmd
                    )
                }
                if !accumulated, let blit = cmd.makeBlitCommandEncoder() {
                    blit.label = "AO Temporal Fallback Copy"
                    blit.copy(from: graphAmbientOcclusion, to: graphTemporal)
                    blit.endEncoding()
                }
            }
        }

        if aoDenoiseActive,
           let ambientOcclusionResource,
           let ambientOcclusionDenoisedResource,
           let aoFullDepth = postForwardDepth {
            // The blur runs on the temporally accumulated signal when available (stable input →
            // stable output); otherwise on the raw estimate.
            let denoiseSourceResource = ambientOcclusionTemporalResource ?? ambientOcclusionResource
            graph.addPass(
                "aoDenoise",
                reads: [denoiseSourceResource],
                writes: [ambientOcclusionDenoisedResource]
            ) { [self] in
                guard context.pipelineFailure == nil else { return }
                guard let ambientOcclusionPass,
                      let denoiseSource = aoTemporalActive
                          ? context.ambientOcclusionTemporal
                          : context.ambientOcclusion,
                      let graphDenoised = context.ambientOcclusionDenoised else {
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
                aoUniforms.aoUpsampleParams = ambientOcclusionSettings.gpuDenoiseParams
                ambientOcclusionPass.encodeDenoise(
                    source: denoiseSource,
                    sceneDepth: aoFullDepth,
                    target: graphDenoised,
                    postUniforms: aoUniforms,
                    commandBuffer: cmd
                )
            }
        }

        if let sceneColorResource {
            let rasterPostDepthTexture = postForwardDepth?.usage.contains(.shaderRead) == true
                ? postForwardDepth
                : nil
            if screenSpaceReflection.isEnabled {
                // Reflect the resolved opaque scene color before post/bloom. RMW of the scene-color
                // resource orders this after the forward/transparent writers and before the post read.
                graph.addPass("ssr", reads: [sceneColorResource], writes: [sceneColorResource]) { [self] in
                    guard context.pipelineFailure == nil, let graphSceneColor = context.sceneColor else { return }
                    var ssrFrameUniforms = context.frameUniforms!
                    encodeScreenSpaceReflections(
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
                        stats: &statsBox.stats)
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
                graph.addPass("oitCompose", reads: [oitAccumulationResource, oitRevealageResource, sceneColorResource], writes: [sceneColorResource]) { [self] in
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
                graph.addPass("velocity", writes: [velocityMotionResource]) { [self] in
                    guard context.pipelineFailure == nil else { return }
                    let opaqueItems = forwardPass.velocityOpaqueItems(in: rasterFrameSnapshot)
                    velocityPass.encode(
                        items: opaqueItems,
                        viewProjection: inputs.unjitteredViewProjectionMatrix,
                        width: graphWidth,
                        height: graphHeight,
                        resourceCache: resourceCache,
                        hiZCulledObjectIDs: inputs.hiZCulledObjectIDs,
                        commandBuffer: cmd,
                        stats: &statsBox.stats
                    )
                }
                graph.addPass("taa", reads: [sceneColorResource, velocityMotionResource], writes: [sceneColorResource]) { [self] in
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
                              commandBuffer: cmd
                          ) else {
                        // No resolve this frame (allocation failure): post reads the unresolved
                        // scene color — a correct, just unsmoothed, frame.
                        return
                    }
                    context.sceneColor = resolved
                    statsBox.stats.usedTemporalAntiAliasing = true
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
                    graph.addPass("ssgi", reads: [sceneColorResource, velocityMotionResource], writes: [ssgiOutputResource]) { [self] in
                        guard context.pipelineFailure == nil,
                              let resolvedColor = context.sceneColor,
                              let motion = velocityPass.motionTexture,
                              let depth = velocityPass.depthTexture else { return }
                        let encoded = ssgiPass.encode(
                            resolvedSceneColor: resolvedColor,
                            sceneDepth: depth,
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
                   ambientOcclusionTemporalResource, ambientOcclusionDenoisedResource].compactMap { $0 }
            // At full scale the post pass writes the drawable directly (and marks the world colour done).
            // Under render scale it writes the reduced-size drawable-format target instead, and a
            // following upscale pass magnifies it to the full-resolution drawable.
            let postWrites: [RenderGraph.ResourceHandle] = usesRasterRenderScale
                ? [scaledPostOutputResource!]
                : [drawableResource, worldColorCompleteResource]
            graph.addPass("post", reads: postReads, writes: postWrites) { [self] in
                guard context.pipelineFailure == nil else { return }
                guard let graphSceneColor = context.sceneColor else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                statsBox.stats.usedHDRSceneColor = hdrOrderingActive
                // The post pass writes at the render (reduced) size into the scaled target, or full size
                // into the drawable; the upscale to the drawable is a separate pass under render scale.
                let postTarget = usesRasterRenderScale ? context.scaledPostOutput : context.drawableTexture
                guard let postTarget else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
                let postUniforms = GPURasterPostUniforms(
                    tintAndSaturation: rasterFrameSnapshot.settings.colorGrading.gpuTintAndSaturation,
                    gradeParams: rasterFrameSnapshot.settings.colorGrading.gpuParams,
                    aoParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuParams,
                    bloomParams: rasterFrameSnapshot.settings.bloom.gpuParams,
                    bloomOptions: rasterFrameSnapshot.settings.bloom.gpuOptions,
                    aoWorldParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuWorldParams(
                        projectionMatrix: rasterFrameSnapshot.camera.projectionMatrix),
                    aoDepthParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuDepthParams(
                        projectionMatrix: rasterFrameSnapshot.camera.projectionMatrix),
                    // Dedicated AO texture active this frame (reduced estimate and/or denoise) →
                    // composite reads/upsamples it; otherwise mode 0 keeps the inline full-resolution
                    // estimate. At resolutionScale 1 the "upsample" is a texel-aligned identity read.
                    aoUpsampleParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuUpsampleParams(
                        reducedActive: usesDedicatedAO),
                    aoTechniqueParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuTechniqueParams(
                        temporalFrame: temporalDitherFrame),
                    // HDR ordering: the scene color is scene-referred HDR — the composite applies
                    // exposure + tone mapping at the end (after AO/bloom, before grade). `.zero`
                    // keeps the classic display-referred composite byte-identical.
                    viewTransformParams: hdrOrderingActive
                        ? SIMD4<Float>(1,
                                       rasterFrameSnapshot.settings.exposure,
                                       Float(rasterFrameSnapshot.settings.toneMappingMode.rawValue),
                                       0)
                        : .zero,
                    // Vignette: neutral (intensity 0) by default → byte-identical.
                    vignette: rasterFrameSnapshot.settings.colorGrading.gpuVignette
                )
                // With HDR ordering, OIT was already composed into the scene color before the TAA
                // resolve — hand the composite no OIT targets (it then samples inert placeholders)
                // so the transparent layer is not composed twice. The display-referred path (and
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
                    weightedOITTargets: postOITTargets,
                    depthTexture: rasterPostDepthTexture,
                    bloomTexture: bloomTexture,
                    ambientOcclusionTexture: usesDedicatedAO
                        ? (aoDenoiseActive
                            ? context.ambientOcclusionDenoised
                            : (aoTemporalActive ? context.ambientOcclusionTemporal : context.ambientOcclusion))
                        : nil,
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
            if usesRasterRenderScale, let scaledPostOutputResource {
                graph.addPass("rasterScaleUpscale", reads: [scaledPostOutputResource], writes: [drawableResource, worldColorCompleteResource]) { [self] in
                    guard context.pipelineFailure == nil else { return }
                    guard let graphScaledPostOutput = context.scaledPostOutput,
                          let drawableTexture = context.drawableTexture else {
                        context.pipelineFailure = .failedRenderEncoding
                        return
                    }
                    // The drawable is cleared then composited source-over; the reduced output is opaque
                    // (alpha 1 from the post pass), so a bilinear magnify fully covers the drawable.
                    let upscaleDescriptor = MTLRenderPassDescriptor()
                    upscaleDescriptor.colorAttachments[0].texture = drawableTexture
                    upscaleDescriptor.colorAttachments[0].loadAction = .clear
                    upscaleDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
                    upscaleDescriptor.colorAttachments[0].storeAction = .store
                    guard let clearEncoder = cmd.makeRenderCommandEncoder(descriptor: upscaleDescriptor) else {
                        context.pipelineFailure = .failedRenderEncoding
                        return
                    }
                    clearEncoder.endEncoding()
                    // `.bilinear`: a plain magnify of the fully-covered reduced image (no depth edges to
                    // preserve — the whole frame is the "shell"). Depth textures are unread for bilinear.
                    reducedResolutionCompositePass?.encode(
                        source: graphScaledPostOutput,
                        sourceDepth: graphScaledPostOutput,
                        fullDepth: graphScaledPostOutput,
                        target: drawableTexture,
                        filter: .bilinear,
                        depthSigma: 0.01,
                        commandBuffer: cmd
                    )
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
                guard Self.encodeForegroundLayer(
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
        var chromeDepthResource: RenderGraph.ResourceHandle?
        if usesRasterRenderScale, let chromeDepthTexture, let forwardDepthOnlyPipeline {
            let resource = graph.declareTransient("chromeDepthPrepass")
            chromeDepthResource = resource
            graph.addPass("chromeDepthPrepass", reads: [worldColorCompleteResource], writes: [resource]) { [self] in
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
                var depthPrepassFrameU = context.frameUniforms!
                forwardPass.encodeDepthPrepass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &depthPrepassFrameU,
                    pipeline: forwardDepthOnlyPipeline,
                    viewportSize: drawableSize,
                    encoder: depthEncoder,
                    stats: &statsBox.stats,
                    frameSlot: frameSlot
                )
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
        graph.addPass("editorChrome", reads: chromeReads, writes: [drawableResource]) { [self] in
            guard context.pipelineFailure == nil else { return }
            guard let drawableTexture = context.drawableTexture else {
                context.pipelineFailure = .failedRenderEncoding
                return
            }
            encodeEditorChrome(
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
                Self.logger.error(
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
            // Per-pass GPU timing (opt-in, device-gated). Allocate one timestamp sample buffer sized to
            // the executing pass count + 1 boundary; the graph's `boundary` hook stamps a timestamp
            // before each pass and after the last, and records the executed pass names in order. The
            // completion handler resolves the timestamps to per-pass milliseconds and parks them for the
            // next frame's stats. When sampling is off/unsupported, `runGraph` is the plain execution
            // loop (byte-identical) — no sample buffer, no blit encoders, no completion work.
            let passTimingContext: MetalPassTimingSampler.PassTimingFrameContext? = {
                guard collectsPassTimings,
                      let sampler = passTimingSampler,
                      let sampleBuffer = sampler.makeSampleBuffer(count: plan.order.count + 1),
                      plan.order.count + 1 <= sampleBuffer.sampleCount else { return nil }
                return MetalPassTimingSampler.PassTimingFrameContext(sampler: sampler, sampleBuffer: sampleBuffer)
            }()
            let runGraph: () -> Void = {
                guard let ctx = passTimingContext else {
                    graph.execute(plan)
                    return
                }
                graph.execute(plan) { _, next in
                    // A boundary is stamped before every pass and once after the last. `next` is the
                    // pass about to run (nil at the trailing boundary); record it so bucket `i` maps to
                    // the pass between sample `i` and `i + 1`.
                    self.passTimingSampler?.sampleBoundary(
                        into: cmd, sampleBuffer: ctx.sampleBuffer, index: ctx.sampleCount)
                    if let next { ctx.passNames.append(next) }
                    ctx.sampleCount += 1
                }
            }
            if let ctx = passTimingContext {
                let store = gpuPassTiming
                cmd.addCompletedHandler { completedBuffer in
                    let frameGPUSeconds = completedBuffer.gpuEndTime - completedBuffer.gpuStartTime
                    store.record(passTimings: ctx.sampler.resolve(
                        sampleBuffer: ctx.sampleBuffer,
                        sampleCount: ctx.sampleCount,
                        frameGPUSeconds: frameGPUSeconds,
                        passNames: ctx.passNames
                    ))
                }
            }

            return MetalFrameGraphBuilder.CompiledFrameGraph(graph: graph, plan: plan, execute: runGraph)
        } catch {
            Self.logger.error("Render graph compile failed: \(error)")
            context.pipelineFailure = .failedRenderGraphCompile
            return nil
        }
    }

    /// `updatesShadowSlotOwners` must be true for live viewport frames (slot ownership advances to
    /// the next frame) and false for offscreen stills, which reuse the live assignment without
    /// disturbing it.
    private func makeShadowStagePlan(
        from snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        updatesShadowSlotOwners: Bool = true
    ) -> ShadowStagePlan {
        let settings = snapshot.settings.shadowSettings
        var pointShadowSlices = [Int](repeating: -1, count: snapshot.lights.count)
        var spotShadowSlices = [Int](repeating: -1, count: snapshot.lights.count)
        var spotShadowNormalOffset: Float = 0
        var spotShadowAreaRadii = SIMD4<Float>.zero
        var pointLights: [MetalPointShadowPass.Light] = []
        var spotLights: [MetalSpotShadowPass.Light] = []

        if settings.isEnabled {
            let pointAssignments = updatesShadowSlotOwners
                ? pointShadowSlotAssigner.assign(
                    ofType: .point, in: snapshot.lights, cameraPosition: snapshot.camera.position
                )
                : MetalShadowSlotAssigner.assignment(
                    ofType: .point, in: snapshot.lights,
                    owners: pointShadowSlotAssigner.owners, cameraPosition: snapshot.camera.position
                )
            pointLights = pointAssignments.map { lightIndex, slice in
                pointShadowSlices[lightIndex] = slice
                let light = snapshot.lights[lightIndex]
                return MetalPointShadowPass.Light(
                    position: light.position,
                    range: light.range,
                    slice: slice,
                    id: light.nodeID
                )
            }

            // Area lights share the spot budget: their shadow-map fallback is a spot-like
            // perspective projection from the rect center along its forward axis (documented
            // approximation — the map cannot cover the rect's full emitting hemisphere, so
            // geometry outside the wide cone below receives no shadow from this light).
            let spotAssignments = updatesShadowSlotOwners
                ? spotShadowSlotAssigner.assign(
                    ofTypes: [.spot, .area], in: snapshot.lights, cameraPosition: snapshot.camera.position
                )
                : MetalShadowSlotAssigner.assignment(
                    ofTypes: [.spot, .area], in: snapshot.lights,
                    owners: spotShadowSlotAssigner.owners, cameraPosition: snapshot.camera.position
                )
            var maxWorldPerTexel: Float = 0
            spotLights = spotAssignments.map { lightIndex, slice in
                spotShadowSlices[lightIndex] = slice
                let light = snapshot.lights[lightIndex]
                let outerConeAngle = light.type == .area
                    ? Self.areaShadowProjectionHalfAngle
                    : light.outerConeAngle
                let coneTangent = tan(min(max(outerConeAngle, 0.05), 1.39))
                maxWorldPerTexel = max(
                    maxWorldPerTexel,
                    2 * max(light.range, 0.001) * coneTangent * spotShadowPass.texelSize
                )
                if light.type == .area, slice >= 0, slice < 4 {
                    let halfWidth = max(light.areaWidth * 0.5, 0.0001)
                    let halfHeight = max(light.areaHeight * 0.5, 0.0001)
                    let halfDiagonal = sqrt(halfWidth * halfWidth + halfHeight * halfHeight)
                    spotShadowAreaRadii[slice] = halfDiagonal / max(2 * coneTangent, 0.0001)
                }
                return MetalSpotShadowPass.Light(
                    position: light.position,
                    direction: light.direction,
                    range: light.range,
                    outerConeAngle: outerConeAngle,
                    slice: slice
                )
            }
            spotShadowNormalOffset = settings.normalBias * maxWorldPerTexel
        }

        return ShadowStagePlan(
            settings: settings,
            pointLights: pointLights,
            spotLights: spotLights,
            pointShadowSlices: pointShadowSlices,
            spotShadowSlices: spotShadowSlices,
            spotShadowNormalOffset: spotShadowNormalOffset,
            spotShadowAreaRadii: spotShadowAreaRadii,
            needsShadowMeshes: settings.isEnabled
                && (shadowFrame.isEnabled || !spotLights.isEmpty || !pointLights.isEmpty),
            cacheStaticShadows: cacheStaticShadows
        )
    }

    /// Shadow stage: spot (perspective), directional cascade, and point (cube) shadow maps. Must run
    /// before the frame uniforms are built — each spot's view-projection is uploaded into
    /// `FrameUniforms.spotShadowViewProj` — and it sets the point/spot slice tables the forward pass
    /// reads. Writes the shadow-map textures owned by the shadow passes. Extracted as a discrete
    /// stage so both the classic orchestration and the render-graph path drive it as one unit.
    private func encodeShadows(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        shadowStage: ShadowStagePlan,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        let shadowSettings = shadowStage.settings
        spotShadowPass.render(snapshot: snapshot, lights: shadowStage.spotLights,
                              commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)

        if shadowFrame.isEnabled && shadowSettings.isEnabled {
            shadowPass.render(
                snapshot: snapshot,
                shadowFrame: shadowFrame,
                settings: shadowSettings,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                stats: &stats
            )
        }

        // Point-light cube shadows. Slice bindings are carried by ShadowStagePlan, not renderer state.
        pointShadowPass.cacheStaticShadows = shadowStage.cacheStaticShadows
        pointShadowPass.render(snapshot: snapshot, lights: shadowStage.pointLights,
                               casterGeneration: shadowCasterGeneration(snapshot),
                               commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)

    }

    /// Order-independent digest of the shadow casters (count + per-caster node identity and world
    /// transform). The static-shadow cache re-renders a light's shadow only when this changes (a caster
    /// moved, appeared, or disappeared) or the light itself changed.
    ///
    /// Uses a cheap per-item FNV-1a fold of raw bit patterns rather than `Hasher` (whose per-`combine`
    /// SipHash cost over every caster's 16 matrix elements dominated the frame); the per-item hashes are
    /// summed so the result is independent of caster order. Comparison is within one run only.
    private func shadowCasterGeneration(_ snapshot: RenderFrameSnapshot) -> UInt64 {
        let prime: UInt64 = 1099511628211
        // Fold a 4-component column straight from the SIMD storage. The Matrix4x4 subscript bounds-checks
        // and does index math per element, which dominated this loop over every caster's 16 elements.
        func fold(_ hash: UInt64, _ column: SIMD4<Float>) -> UInt64 {
            var value = hash
            value = (value ^ UInt64(column.x.bitPattern)) &* prime
            value = (value ^ UInt64(column.y.bitPattern)) &* prime
            value = (value ^ UInt64(column.z.bitPattern)) &* prime
            value = (value ^ UInt64(column.w.bitPattern)) &* prime
            return value
        }
        var generation = UInt64(snapshot.shadowItems.hot.count)
        for item in snapshot.shadowItems.hot {
            var hash: UInt64 = 14695981039346656037
            hash = (hash ^ item.visibilityObjectID) &* prime
            let columns = item.worldMatrix.simdMatrix.columns
            hash = fold(hash, columns.0)
            hash = fold(hash, columns.1)
            hash = fold(hash, columns.2)
            hash = fold(hash, columns.3)
            generation = generation &+ hash
        }
        return generation
    }

    /// Editor-chrome composition stage: selection outline + selection wireframe + viewport overlays
    /// (grid/gizmos), drawn over the resolved drawable. Reads the drawable colour and post-forward
    /// depth, writes the drawable. Extracted as a discrete stage so both the classic orchestration
    /// and the render-graph path can drive it as one unit.
    private func encodeEditorChrome(
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        viewProjectionMatrix: Matrix4x4,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        drawableSize: CGSize,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        selectionOutlinePass.render(
            settings: snapshot.settings.objectOutlines,
            snapshot: snapshot,
            frameUniforms: frameUniforms,
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            drawableSize: drawableSize,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )

        selectionWirePass.render(
            settings: snapshot.settings.objectOutlines,
            snapshot: snapshot,
            frameUniforms: frameUniforms,
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            drawableSize: drawableSize,
            commandBuffer: commandBuffer
        )

        if viewportOverlayPass.hasWork(
               settings: snapshot.settings.viewportOverlays,
               handles: snapshot.settings.handles
           ),
           let overlayEncoder = makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            commandBuffer: commandBuffer
        ) {
            viewportOverlayPass.render(
                settings: snapshot.settings.viewportOverlays,
                handles: snapshot.settings.handles,
                frameUniforms: frameUniforms,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                depthReadOnlyState: forwardPass.depthReadOnlyState,
                depthAlwaysReadOnlyState: forwardPass.depthAlwaysReadOnlyState,
                encoder: overlayEncoder
            )
            overlayEncoder.endEncoding()
        }
    }

    /// Composites particle batches over the already-blitted path-traced image in the RT preview's
    /// chrome command buffer, depth-tested against the chrome depth prelude's rasterized primary-hit
    /// depth (`MetalPathTracerPreviewDriver.encodeChromeDepthPrelude`).
    ///
    /// The particles are drawn — not path-traced — so full transport is not represented; this is a
    /// depth-correct post-composite (occlude/occluded against scene geometry, per-batch alpha/additive
    /// blend), matching how transient effects layer in other RT renderers. Critically it runs entirely
    /// in the chrome buffer and never reads or writes the traced image's accumulation state, so an
    /// animating burst does not reset progressive accumulation.
    private func encodePathTracerParticleComposite(
        batches: [ParticleBatchSnapshot],
        frameUniforms: GPUFrameUniforms,
        cameraRight: Vector3,
        cameraUp: Vector3,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        // Depth-aware compositing needs the prelude depth; if it is unavailable (degenerate drawable)
        // the whole preview frame is already degenerate, so skip rather than draw depth-untested.
        guard !batches.isEmpty, let depthTexture else { return }
        guard let encoder = makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            commandBuffer: commandBuffer
        ) else {
            return
        }
        particlePass.encode(
            batches: batches,
            frameUniforms: frameUniforms,
            cameraRight: cameraRight,
            cameraUp: cameraUp,
            colorFormat: drawableTexture.pixelFormat,
            depthFormat: depthTexture.pixelFormat,
            sampleCount: 1,
            resourceCache: resourceCache,
            stats: &stats,
            encoder: encoder
        )
        encoder.endEncoding()
    }

    /// Live path-tracer preview frame. Returns `true` when the frame was scheduled asynchronously on
    /// the render worker (the caller must then skip its synchronous finalize — the worker's completion
    /// finalizes stats and calls `completion`), `false` when the frame finished synchronously.
    private func renderPathTracerPreview(
        scene: Scene,
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        usesAsyncWorkerSubmission: Bool,
        previousStats: RendererStats,
        frameStart: CFTimeInterval,
        stats: inout RendererStats,
        completion: @MainActor @escaping () -> Void
    ) -> Bool {
        guard let view, let downsamplePipeline else {
            stats.frameStatus = .skippedRendererNotReady
            return false
        }

        // Slot first, drawable second — same late-acquisition ordering as the raster path (the PT
        // preview keeps eager drawable acquisition; its chrome depth prelude reads the drawable during
        // build, so there is no separate deferral seam here).
        let frameThrottleStart = CACurrentMediaTime()
        let frameSlot = framePacer.beginSlot()
        stats.cpuFrameThrottleTimeSeconds += CACurrentMediaTime() - frameThrottleStart

        let drawableWaitStart = CACurrentMediaTime()
        // Two command buffers (render-actor step 2a): the heavy path-traced image encodes into its own
        // `ptCommandBuffer` (committed first) and the editor chrome + present into `cmd` (committed
        // second). Two GPU submissions ordered by commit (PT image, then chrome over it) are visually
        // identical to one shared buffer; the split isolates the heavy PT encode so step 3 can move only
        // that command buffer's encode onto `RenderActor` while chrome stays on the main actor.
        guard let drawable = view.currentDrawable,
              let ptCommandBuffer = queue.makeCommandBuffer(),
              let cmd = queue.makeCommandBuffer() else {
            framePacer.abandonSlot()
            stats.frameStatus = .skippedDrawableUnavailable
            return false
        }
        stats.cpuDrawableWaitTimeSeconds += CACurrentMediaTime() - drawableWaitStart
        // The slot-completion handler (GPU frame time + frames-in-flight release) rides the chrome buffer,
        // the last one committed, so the slot is released only after the full frame's GPU work completes.
        framePacer.installSlotCompletionHandler(on: cmd, gpuFrameTime: gpuFrameTime)

        let drawableSize = view.drawableSize
        let requestedWidth = max(1, Int(drawableSize.width.rounded()))
        let requestedHeight = max(1, Int(drawableSize.height.rounded()))
        let snapshot = SceneRenderSnapshot(submission: submission, camera: camera, volumetric: volumetric)
        let previewInput = MetalPathTracerPreviewDriver.Input(
            backend: pathTracerBackend,
            pathTracerSettings: pathTracerSettings,
            exposure: exposure,
            // Path-tracer live preview resolves through the path-tracer display transform (host-set, or the
            // engine filmic default when unset), independent of the raster-driving `toneMappingMode`.
            toneMappingMode: pathTracerSettings.resolvedDisplayTransform,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            frameSlot: frameSlot,
            clearColor: clearColor(for: submission.environment.background)
        )

        let chromeEnvironment = forwardEnvironmentBindings()
        let rasterChromeSnapshot = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            volumetric: volumetric,
            settings: forwardRenderSettingsSnapshot(),
            target: forwardRenderTargetSnapshot(drawableSize: drawableSize),
            time: Float(time)
        )
        var chromeFrameUniforms = forwardPass.makeFrameUniforms(
            snapshot: rasterChromeSnapshot,
            viewProjection: snapshot.camera.viewProjectionMatrix.metalSIMD,
            cameraPosition: snapshot.camera.position,
            time: Float(time),
            shadowFrame: .disabled,
            environment: chromeEnvironment,
            shadows: forwardShadowBindings(),
            options: forwardRenderOptions()
        )

        // Live chrome resource preparation stays on the caller thread, ahead of the worker handoff —
        // the worker contract is "preload live GPU resources before entering the queue"; encoding then
        // reads only the snapshot, the prepared caches, and the captured frame locals.
        // Particle compositing depth-tests against the chrome depth prelude's rasterized scene depth,
        // so when particle batches are present *all* visible meshes need raster buffers resident — in a
        // PT-only session they were never uploaded (the PT image path has its own resource pipeline)
        // and the depth prepass would silently rasterize nothing, leaving particles un-occluded.
        // Without particles the prelude only needs the outline targets (the grid tolerates missing
        // depth), preserving the previous upload behavior. Uploads are cached, so the steady-state
        // per-frame cost is a cache sweep.
        let outlineTargetIDs = objectOutlines?.targetIDs
        let particleCompositeNeedsSceneDepth = !rasterChromeSnapshot.particleBatches.isEmpty
        if particleCompositeNeedsSceneDepth || !(outlineTargetIDs?.isEmpty ?? true) {
            var chromeUploadRequestKeys = Set<RenderMeshResourceKey>()
            let chromeUploadRequests = frameResourcePreparer.prepareVisibleMeshes(
                submission: submission,
                snapshot: rasterChromeSnapshot,
                culledObjectIDs: nil,
                targetIDs: particleCompositeNeedsSceneDepth ? nil : outlineTargetIDs,
                requestedKeys: &chromeUploadRequestKeys,
                stats: &stats
            )
            resourceCache.uploadBuffers(for: chromeUploadRequests, stats: &stats)
        }
        frameResourcePreparer.prepareSelectionWireResources(
            settings: objectOutlines,
            submission: submission,
            snapshot: rasterChromeSnapshot
        )

        // Worker handoff — mirrors the raster path. The frame record + plan carry only
        // snapshot state; the PT-specific capabilities are all false (they gate raster-only stages).
        let workerFrame = renderWorker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: rasterChromeSnapshot,
            frameSlot: frameSlot,
            buildsHiZPyramid: false,
            usesHiZVisibilityCulling: false
        ))
        let framePlan = renderWorker.makeFramePlan(
            for: workerFrame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: false,
                hasRasterTransparentMainItems: false,
                hasWeightedOITPipeline: false,
                usesMSAA: false
            )
        )

        // Frame-local stats box: escaping worker closures cannot capture the `inout` parameter, so the
        // body mutates this local copy (raster captures `renderFrame`'s local the same way). The sync
        // path copies it back after the worker returns; the async completion finalizes it directly.
        var ptStats = stats
        var encodingFailed = false
        // Path-traced image into its own command buffer, committed before chrome so the drawable writes
        // stay GPU-ordered (PT image first, chrome composited over it).
        let encodePathTracedImage = { [self] in
            let encoded = pathTracerPreviewDriver.encode(
                snapshot: snapshot,
                input: previewInput,
                downsamplePipeline: downsamplePipeline,
                targetTexture: drawable.texture,
                resourceCache: resourceCache,
                commandBuffer: ptCommandBuffer,
                stats: &ptStats
            )
            if !encoded {
                encodingFailed = true
            }
        }
        let encodePreviewFrame = { [self] in
            encodePathTracedImage()
            guard !encodingFailed else { return }
            // PT-specific chrome depth prelude (depth-only pre-pass + viewport grid) — owned by the
            // driver; see `MetalPathTracerPreviewDriver.encodeChromeDepthPrelude`. Returns the depth
            // texture the shared chrome composite depth-tests against.
            let previewDepthTexture = pathTracerPreviewDriver.encodeChromeDepthPrelude(
                chromeSnapshot: rasterChromeSnapshot,
                frameUniforms: &chromeFrameUniforms,
                viewportGrid: viewportGrid,
                depthOnlyPipeline: forwardDepthOnlyPipeline,
                drawableTexture: drawable.texture,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                stats: &ptStats
            )
            // Particle batches composite over the traced image in this same chrome command buffer,
            // depth-tested against the prelude's rasterized primary-hit depth — so particles occlude
            // and are occluded correctly against scene geometry. They never touch the PT image or its
            // accumulation (that lives in the already-committed `ptCommandBuffer`), so an animating
            // burst cannot reset progressive accumulation.
            encodePathTracerParticleComposite(
                batches: rasterChromeSnapshot.particleBatches,
                frameUniforms: chromeFrameUniforms,
                cameraRight: snapshot.camera.right,
                cameraUp: snapshot.camera.up,
                drawableTexture: drawable.texture,
                depthTexture: previewDepthTexture,
                commandBuffer: cmd,
                stats: &ptStats
            )
            // Selection outline + wire + viewport overlays via the shared chrome stage the raster path
            // uses; resource prep already ran on the caller thread (`encodeEditorChrome` composites but
            // does not upload chrome resources).
            encodeEditorChrome(
                snapshot: rasterChromeSnapshot,
                frameUniforms: chromeFrameUniforms,
                viewProjectionMatrix: snapshot.camera.viewProjectionMatrix,
                drawableTexture: drawable.texture,
                depthTexture: previewDepthTexture,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                stats: &ptStats
            )
            ptStats.drawnVertexCount = submission.sceneVertexCount
            ptStats.drawnTriangleCount = submission.sceneTriangleCount
        }

        if usesAsyncWorkerSubmission {
            let didSchedule = renderWorker.submitFrameIfIdle(
                for: framePlan,
                {
                    encodePreviewFrame()
                    // Commit the PT-image buffer first so its drawable writes precede the chrome buffer's.
                    ptCommandBuffer.commit()
                    // Present + commit directly from the worker (legal from any thread): presentation
                    // latency must not depend on how busy the main run loop is — same rationale as the
                    // raster async path. Main-actor bookkeeping hops to the completion below.
                    if encodingFailed {
                        ptStats.frameStatus = .failedRenderEncoding
                        cmd.commit()
                    } else {
                        ptStats.didRenderFrame = true
                        ptStats.frameStatus = .rendered
                        cmd.present(drawable)
                        cmd.commit()
                    }
                },
                completion: { [self] in
                    if !encodingFailed {
                        pruneRendererCachesIfNeeded(scene: scene, submission: submission, stats: &ptStats)
                    }
                    // The path-tracer async frame is submitted after `renderFrame` deferred its token
                    // to this completion, so it publishes explicitly (the recorder token stays with the
                    // synchronous raster path).
                    finalizeFrameStats(&ptStats, previousStats: previousStats, frameStart: frameStart)
                    statsRecorder.publish(ptStats)
                    completion()
                }
            )
            guard didSchedule else {
                // The renderFrame coalescing gate normally prevents this; losing the race just skips.
                // Nothing was encoded (the closure never ran), so commit both empty buffers to release
                // GPU resources; the PT buffer commits first to keep the ordering invariant.
                stats.frameStatus = .skippedRendererNotReady
                ptCommandBuffer.commit()
                cmd.commit()
                return false
            }
            return true
        }

        renderWorker.encodeFrame(for: framePlan) {
            encodePreviewFrame()
        }
        stats = ptStats
        // Commit the PT-image buffer first so its drawable writes precede the chrome buffer's.
        ptCommandBuffer.commit()
        if encodingFailed {
            stats.frameStatus = .failedRenderEncoding
            cmd.commit()
            return false
        }
        pruneRendererCachesIfNeeded(scene: scene, submission: submission, stats: &stats)
        stats.didRenderFrame = true
        stats.frameStatus = .rendered
        cmd.present(drawable)
        cmd.commit()
        return false
    }

    /// Renders a still image from `scene` using `cameraNode`.
    public func renderImage(scene: Scene, camera cameraNode: Node, size: CGSize, supersampleFactor: Int) async -> RenderedImage? {
        await renderImage(
            scene: scene,
            camera: cameraNode,
            size: size,
            options: RenderImageOptions(supersampleFactor: supersampleFactor)
        )
    }

    /// Renders a still image from `scene` using `cameraNode` and explicit still-render options.
    public func renderImage(scene: Scene, camera cameraNode: Node, size: CGSize, options: RenderImageOptions) async -> RenderedImage? {
        if renderMode == .pathTracer {
            return await renderPathTracerImage(
                scene: scene,
                camera: cameraNode,
                size: size,
                options: options,
                onSampleProgress: nil
            )
        }

        return renderRasterOutput(scene: scene, camera: cameraNode, size: size, options: options)
    }

    /// Renders a raster still by running the full **live** frame pipeline `frames` times into an
    /// offscreen target and reading back the last frame — the offline analog of letting the viewport
    /// settle (Blender-Eevee-style still sampling). Temporal features that accumulate across frames
    /// (TAA jitter accumulation, SSGI) converge exactly as they do live, and the result has full
    /// live-path parity: HDR ordering, deferred volumetrics, bloom/grade/vignette, render scale.
    /// Temporal history is invalidated before the first frame and again after readback, so the still
    /// never inherits (or pollutes) a live viewport's accumulation.
    ///
    /// Use this instead of ``renderImage(scene:camera:size:options:)`` when the renderer is configured
    /// with `.temporal` anti-aliasing (whose still path would otherwise be a single unaccumulated
    /// frame); with a non-temporal configuration it is simply `frames` live frames, of which the last
    /// is returned. Path-tracer mode is unaffected — use
    /// ``renderPathTracerImage(scene:camera:size:options:onSampleProgress:)`` there.
    ///
    /// - Parameters:
    ///   - frames: live frames to run before readback. For TAA/SSGI convergence use at least the
    ///     settle window (~32); more frames refine further at linear cost. Clamped to `>= 1`.
    /// - Returns: the final frame as an RGBA8 image, or `nil` when the renderer is in path-tracer
    ///   mode, resources are not ready, or an async live frame is currently in flight (drive stills
    ///   from a renderer that is not concurrently presenting).
    /// - Note: Intended for export/headless renderers. It temporarily resizes the renderer-owned
    ///   frame attachments to `size` and restores the view's drawable size afterwards.
    public func renderAccumulatedImage(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        frames: Int
    ) async -> RenderedImage? {
        guard renderMode == .realtime else { return nil }
        guard (try? loadCoreResourcesIfNeeded()) != nil, forwardPass.isReady else { return nil }
        guard !renderWorker.hasAsyncFrameInFlight else { return nil }
        guard let camera = cameraNode.getComponent(CameraComponent.self) else { return nil }

        let width = max(1, Int(size.width.rounded()))
        let height = max(1, Int(size.height.rounded()))
        let targetDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: configuration.colorPixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        targetDescriptor.storageMode = .private
        targetDescriptor.usage = [.renderTarget, .shaderRead]
        guard let target = device.makeTexture(descriptor: targetDescriptor) else { return nil }
        target.label = "Atomic Accumulated Still Target"

        // Match the projection aspect to the output, and size the renderer-owned frame attachments to
        // the still; both are restored below so a live viewport is unaffected on its next frame.
        let savedAspect = camera.aspect
        camera.setAspect(width: Float(width), height: Float(height))
        updateDrawableSize(to: CGSize(width: width, height: height))
        invalidateTemporalAAHistory()
        accumulatedStillTarget = target
        defer {
            accumulatedStillTarget = nil
            invalidateTemporalAAHistory()
            camera.aspect = savedAspect
            if let viewSize = view?.drawableSize, viewSize != .zero {
                updateDrawableSize(to: viewSize)
            }
        }

        for _ in 0..<max(1, frames) {
            renderFrame(scene: scene, cameraOverride: cameraNode, allowsAsyncWorkerSubmission: false) { _ in }
        }

        // Read the final frame back through a shared copy. The queue is FIFO, so the blit fences all
        // accumulation frames.
        let readbackDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: configuration.colorPixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        readbackDescriptor.storageMode = .shared
        readbackDescriptor.usage = []
        guard let readbackTexture = device.makeTexture(descriptor: readbackDescriptor),
              let readbackBuffer = queue.makeCommandBuffer(),
              let blit = readbackBuffer.makeBlitCommandEncoder() else { return nil }
        blit.copy(from: target, to: readbackTexture)
        blit.endEncoding()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            readbackBuffer.addCompletedHandler { _ in continuation.resume() }
            readbackBuffer.commit()
        }

        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * height)
        pixels.withUnsafeMutableBytes { buffer in
            guard let baseAddress = buffer.baseAddress else { return }
            readbackTexture.getBytes(
                baseAddress,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0
            )
        }
        if configuration.colorPixelFormat == .bgra8Unorm || configuration.colorPixelFormat == .bgra8Unorm_srgb {
            var index = 0
            while index + 2 < pixels.count {
                pixels.swapAt(index, index + 2)
                index += 4
            }
        }
        return RenderedImage(width: width, height: height, rgba8Pixels: pixels, gpuTimeSeconds: nil)
    }

    /// Allocates one persistent private color/depth pair for an interactive camera view.
    public func makeRenderViewSurface(size: CGSize) -> RenderViewSurface? {
        guard (try? loadCoreResourcesIfNeeded()) != nil,
              let downsamplePipeline else {
            return nil
        }
        return offscreenImageRenderer.makeRenderViewSurface(
            size: size,
            colorPixelFormat: configuration.colorPixelFormat,
            presentationPipeline: downsamplePipeline
        )
    }

    /// Renders an interactive view through the raster path regardless of the main viewport's active
    /// render mode. The surface path commits but never waits or reads pixels back to the CPU.
    @discardableResult
    public func renderView(scene: Scene, camera cameraNode: Node, to surface: RenderViewSurface) -> Bool {
        let previousRevision = surface.revision
        _ = renderRasterOutput(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: surface.width, height: surface.height),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false),
            renderViewSurface: surface
        )
        return surface.revision != previousRevision
    }

    private func renderRasterOutput(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        options: RenderImageOptions,
        renderViewSurface: RenderViewSurface? = nil
    ) -> RenderedImage? {

        lastOffscreenRasterStats = RendererStats()

        guard (try? loadCoreResourcesIfNeeded()) != nil,
              let pipeline = forwardPass.singleSamplePipeline,
              let downsamplePipeline,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            return nil
        }
        guard !options.includesPostProcessing || rasterPostProcessPass.isReady else {
            return nil
        }

        applySceneBackgroundEnvironment(scene.environment.background)
        let colorFormat = configuration.colorPixelFormat

        return offscreenImageRenderer.renderImage(
            size: size,
            options: options,
            colorPixelFormat: colorFormat,
            downsamplePipeline: downsamplePipeline,
            renderViewSurface: renderViewSurface
        ) { [self] commandBuffer, target in
            // Match the projection aspect to the output image, then restore so the
            // live viewport camera is unaffected.
            let savedAspect = camera.aspect
            camera.setAspect(width: Float(target.targetWidth), height: Float(target.targetHeight))
            defer { camera.aspect = savedAspect }

            let viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
            let cameraPosition = cameraNode.worldPosition
            var stats = RendererStats()
            sceneRenderCollector.cullsLightsOutsideFrustum = cullsLightsOutsideFrustum
            sceneRenderCollector.useSpatialIndex = useSpatialIndex
            sceneRenderCollector.collectsSceneItems = true
            let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
            var frameSettings = forwardRenderSettingsSnapshot()
            if renderViewSurface != nil {
                // Render-view command buffers are intentionally committed without a CPU wait and
                // multiple surfaces may therefore be outstanding together. The synchronous still
                // path owns one dedicated instance-buffer slot safely because it waits for GPU
                // completion; render views must keep copy-safe scalar `setVertexBytes` submission
                // until they gain their own acquired/fenced offscreen-slot pool.
                frameSettings.usesInstancedMeshDrawing = false
            }
            if let toneMappingMode = options.toneMappingMode {
                frameSettings.toneMappingMode = toneMappingMode
            }
            let rasterFrameSnapshot = RenderFrameSnapshot(
                submission: submission,
                camera: camera,
                settings: frameSettings,
                target: RenderFrameTargetSnapshot(
                    width: target.renderWidth,
                    height: target.renderHeight,
                    sampleCount: 1,
                    colorPixelFormatRawValue: colorFormat.rawValue,
                    depthStencilPixelFormatRawValue: MTLPixelFormat.depth32Float.rawValue
                ),
                time: Float(time)
            )
            let shadowFrame = shadowPass.makeFrame(from: rasterFrameSnapshot)
            // Rebuild or restore the IBL maps if the HDR environment changed (cheap no-op otherwise).
            prepareEnvironmentIBLIfNeeded()
            prepareAtmosphereLUTIfNeeded(cameraPosition: cameraPosition, lights: submission.lights)

            // Offscreen stills use the same snapshot shadow stage as the live path, but render point
            // shadows fresh so exports never reuse the live viewport's cached shadow slices, and
            // without advancing the live viewport's sticky slot ownership.
            var shadowStage = makeShadowStagePlan(
                from: rasterFrameSnapshot, shadowFrame: shadowFrame, updatesShadowSlotOwners: false
            )
            shadowStage.cacheStaticShadows = false
            var meshUploadRequestKeys = Set<RenderMeshResourceKey>()
            var meshUploadRequests = frameResourcePreparer.prepareVisibleMeshes(
                submission: submission,
                snapshot: rasterFrameSnapshot,
                culledObjectIDs: nil,
                requestedKeys: &meshUploadRequestKeys,
                stats: &stats
            )
            if shadowStage.needsShadowMeshes {
                meshUploadRequests.append(contentsOf: frameResourcePreparer.prepareShadowMeshes(
                    submission: submission,
                    snapshot: rasterFrameSnapshot,
                    requestedKeys: &meshUploadRequestKeys,
                    stats: &stats
                ))
            }
            resourceCache.uploadBuffers(for: meshUploadRequests, stats: &stats)

            let savedPointShadowCache = pointShadowPass.cacheStaticShadows
            defer { pointShadowPass.cacheStaticShadows = savedPointShadowCache }
            encodeShadows(
                snapshot: rasterFrameSnapshot,
                shadowFrame: shadowFrame,
                shadowStage: shadowStage,
                commandBuffer: commandBuffer,
                stats: &stats
            )

            updateShadowDiagnostics(
                snapshot: rasterFrameSnapshot,
                shadowFrame: shadowFrame,
                pointLights: shadowStage.pointLights,
                spotLights: shadowStage.spotLights,
                shadowSettings: shadowStage.settings
            )
            let forwardEnvironment = forwardEnvironmentBindings()
            // Ray-traced shadows (offscreen still path): plan + trace the mask so goldens exercise the
            // feature. Inactive (default) leaves every light on the shadow-map path, byte-identical.
            let rtShadowPlan = planRayTracedShadows(
                lights: rasterFrameSnapshot.lights,
                settings: rasterFrameSnapshot.settings.shadowSettings
            )
            var forwardShadows = forwardShadowBindings(
                for: shadowStage,
                rtShadowLayers: rtShadowPlan.layerForLightIndex
            )
            let forwardOptions = forwardRenderOptions(from: rasterFrameSnapshot.settings)
            var frameU = forwardPass.makeFrameUniforms(
                snapshot: rasterFrameSnapshot,
                viewProjection: viewProjectionMatrix.metalSIMD,
                cameraPosition: cameraPosition,
                time: rasterFrameSnapshot.time,
                shadowFrame: shadowFrame,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions
            )
            if rtShadowPlan.isActive, let rtResult = encodeRayTracedShadowMask(
                plan: rtShadowPlan,
                snapshot: rasterFrameSnapshot,
                submission: submission,
                viewProjection: viewProjectionMatrix.metalSIMD,
                width: target.renderWidth,
                height: target.renderHeight,
                frameSlot: Self.offscreenFrameSlot,
                commandBuffer: commandBuffer,
                stats: &stats
            ) {
                forwardShadows.rtShadowMaskTexture = rtResult.mask
                frameU.rtShadowOptions = SIMD4<Float>(1, Float(rtResult.layerCount), 0, 0)
            }

            // Forward pass into the supersampled target, no editor chrome.
            let forwardDescriptor = MTLRenderPassDescriptor()
            forwardDescriptor.colorAttachments[0].texture = target.colorTexture
            forwardDescriptor.colorAttachments[0].loadAction = .clear
            forwardDescriptor.colorAttachments[0].storeAction = .store
            forwardDescriptor.colorAttachments[0].clearColor = clearColor(for: rasterFrameSnapshot.environment.background)
            forwardDescriptor.depthAttachment.texture = target.depthTexture
            forwardDescriptor.depthAttachment.loadAction = .clear
            forwardDescriptor.depthAttachment.clearDepth = 1.0
            // The post pass samples this depth for SSAO; `.dontCare` here left stills with
            // undefined depth, silently disabling AO in `renderImage` output.
            forwardDescriptor.depthAttachment.storeAction = .store

            guard let forwardEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: forwardDescriptor) else {
                return false
            }
            forwardPass.drawSkyIfNeeded(
                sceneEnvironment: rasterFrameSnapshot.environment,
                environment: forwardEnvironment,
                frameUniforms: frameU,
                viewProjection: viewProjectionMatrix,
                cameraPosition: cameraPosition,
                lights: rasterFrameSnapshot.lights,
                atmosphere: rasterFrameSnapshot.settings.atmosphere,
                atmosphereTransmittanceLUT: environmentCoordinator.transmittanceLUT,
                encoder: forwardEncoder
            )
            forwardPass.encodeForwardPass(
                snapshot: rasterFrameSnapshot,
                frameUniforms: &frameU,
                pipeline: pipeline,
                transparentPipeline: forwardPass.transparentPipelineForRenderPass(useMSAA: false),
                viewportSize: CGSize(width: target.renderWidth, height: target.renderHeight),
                drawsViewportGrid: false,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                encoder: forwardEncoder,
                stats: &stats,
                frameSlot: Self.offscreenFrameSlot,
                sampleCount: 1
            )
            // Light-source visual (offscreen path): same insertion point as the live path so
            // acceptance is testable offscreen. The still target is always single-sample and may use a
            // different pixel format than the live view, so bind the single-sample format-matched
            // pipeline — never the MSAA `lightVisualPipeline`, which would assert here.
            forwardPass.drawLightVisualIfNeeded(
                settings: rasterFrameSnapshot.settings.lightVisual,
                lights: rasterFrameSnapshot.lights,
                viewProjection: viewProjectionMatrix,
                cameraForward: rasterFrameSnapshot.camera.forward,
                encoder: forwardEncoder,
                targetColorFormat: colorFormat,
                sampleCount: 1
            )
            particlePass.encode(
                batches: rasterFrameSnapshot.particleBatches,
                frameUniforms: frameU,
                cameraRight: cameraNode.right,
                cameraUp: cameraNode.up,
                colorFormat: colorFormat,
                depthFormat: .depth32Float,
                sampleCount: 1,
                resourceCache: resourceCache,
                stats: &stats,
                encoder: forwardEncoder
            )
            forwardEncoder.endEncoding()

            encodeScreenSpaceReflections(
                snapshot: rasterFrameSnapshot,
                frameUniforms: &frameU,
                colorTexture: target.colorTexture,
                width: target.renderWidth,
                height: target.renderHeight,
                viewProjection: viewProjectionMatrix,
                cameraPosition: cameraPosition,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                frameSlot: Self.offscreenFrameSlot,
                commandBuffer: commandBuffer,
                stats: &stats
            )

            let foregroundDrawableSize = CGSize(width: target.renderWidth, height: target.renderHeight)
            let drawsForegroundLayer = Self.hasForegroundLayerItems(in: rasterFrameSnapshot)
            let foregroundDepthTexture = drawsForegroundLayer
                ? updateForegroundDepthTexture(to: foregroundDrawableSize)
                : nil
            guard Self.encodeForegroundLayer(
                snapshot: rasterFrameSnapshot,
                frameUniforms: frameU,
                drawableTexture: target.colorTexture,
                drawableSize: foregroundDrawableSize,
                depthTexture: foregroundDepthTexture,
                forwardPass: forwardPass,
                pipeline: forwardPass.singleSamplePipeline,
                transparentPipeline: forwardPass.transparentPipelineForRenderPass(useMSAA: false),
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                precomputedTileBindings: nil,
                frameSlot: Self.offscreenFrameSlot,
                commandBuffer: commandBuffer,
                stats: &stats
            ) else {
                return false
            }
            lastOffscreenRasterStats = stats
            return true
        } encodePostProcessing: { [self] commandBuffer, sourceTexture, targetTexture, depthTexture in
            let postSettings = forwardRenderSettingsSnapshot()
            // The still's aspect override has been restored by the scene-encode closure by now, but
            // the world-radius AO terms only read aspect-independent projection entries (P11 and
            // the depth column), so the live-aspect projection matrix is safe here.
            let postProjectionMatrix = camera.projectionMatrix
            let postUniforms = GPURasterPostUniforms(
                tintAndSaturation: postSettings.colorGrading.gpuTintAndSaturation,
                gradeParams: postSettings.colorGrading.gpuParams,
                aoParams: postSettings.ambientOcclusion.gpuParams,
                bloomParams: postSettings.bloom.gpuParams,
                bloomOptions: postSettings.bloom.gpuOptions,
                aoWorldParams: postSettings.ambientOcclusion.gpuWorldParams(
                    projectionMatrix: postProjectionMatrix),
                aoDepthParams: postSettings.ambientOcclusion.gpuDepthParams(
                    projectionMatrix: postProjectionMatrix),
                aoTechniqueParams: postSettings.ambientOcclusion.gpuTechniqueParams,
                // Vignette: neutral (intensity 0) by default → byte-identical.
                vignette: postSettings.colorGrading.gpuVignette
            )
            let bloomTexture = postSettings.bloom.usesMipChain
                ? rasterPostProcessPass.encodeBloomMipChain(
                    sceneColorTexture: sourceTexture,
                    weightedOITTargets: nil,
                    drawableSize: CGSize(width: targetTexture.width, height: targetTexture.height),
                    postUniforms: postUniforms,
                    commandBuffer: commandBuffer)
                : nil
            return rasterPostProcessPass.render(
                sceneColorTexture: sourceTexture,
                drawableTexture: targetTexture,
                depthTexture: depthTexture,
                bloomTexture: bloomTexture,
                postUniforms: postUniforms,
                commandBuffer: commandBuffer
            )
        }
    }

    /// Progressive path-tracer still (see the ``Renderer`` protocol requirement). For a non-path-tracer
    /// ``renderMode`` this falls back to the raster still and never invokes `onSampleProgress`.
    public func renderPathTracerImage(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        options: RenderImageOptions,
        onSampleProgress: (@MainActor (PathTracerStillProgress) -> Bool)?
    ) async -> RenderedImage? {
        guard renderMode == .pathTracer else {
            return await renderImage(scene: scene, camera: cameraNode, size: size, options: options)
        }
        guard let still = await beginPathTracerStillRender(
            scene: scene, camera: cameraNode, size: size, options: options
        ) else {
            // The realistic still image is GPU-only (the legacy CPU path tracer has been removed); if
            // the GPU still-image session is unavailable there is no fallback.
            return nil
        }
        while await still.wantsMoreSamples {
            guard await still.accumulateSample() else {
                return nil
            }
            if let onSampleProgress, await onSampleProgress(still.progress) == false {
                // Caller cancelled between samples — yield the partial (current-accumulation) image.
                return await still.makeImage()
            }
        }
        return await still.makeImage()
    }

    /// Caller-driven progressive PT still (the primary form — see the `Renderer` protocol docs). The
    /// scene/camera are snapshotted here; the camera aspect is matched to the render target for the
    /// snapshot and restored immediately (per-sample submissions read only the snapshot).
    public func beginPathTracerStillRender(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        options: RenderImageOptions
    ) async -> PathTracerStillRender? {
        guard renderMode == .pathTracer,
              let camera = cameraNode.getComponent(CameraComponent.self),
              let library = try? loadCoreResourcesIfNeeded() else {
            return nil
        }

        let targetWidth = max(1, Int(size.width.rounded()))
        let targetHeight = max(1, Int(size.height.rounded()))
        let factor = max(1, min(options.supersampleFactor, 4))
        let renderWidth = targetWidth * factor
        let renderHeight = targetHeight * factor
        // Path-tracer display transform precedence: an explicit per-still override wins, otherwise the
        // path-tracer's own display transform (host-set, or the engine filmic default when unset). This is
        // independent of the renderer-wide `toneMappingMode`, which drives the raster path.
        let stillToneMappingMode = options.toneMappingMode ?? pathTracerSettings.resolvedDisplayTransform

        // The scene/camera snapshot is built on the main actor (it reads live scene state); the
        // per-sample session — which owns non-`Sendable` PT resources — is created and driven on the
        // render actor. The captured values (`snapshot`, `device`/`queue`, settings, `resourceCache`,
        // `library`) all cross the boundary safely.
        let savedAspect = camera.aspect
        camera.setAspect(width: Float(renderWidth), height: Float(renderHeight))
        let snapshot = SceneRenderSnapshot.make(
            scene: scene,
            camera: camera,
            collector: sceneRenderCollector,
            volumetric: volumetric
        )
        camera.aspect = savedAspect

        let backend = pathTracerBackend
        let exposure = self.exposure
        let quality = pathTracerSettings
        let cache = resourceCache
        let device = self.device
        let queue = self.queue
        // Beauty post-process: built on the main actor from the renderer's live
        // bloom/color-grade settings, then handed to the render-actor session. `nil` (post off, the
        // default) keeps the still tone-map-only and byte-identical.
        let postProcess = makePathTracerStillPostProcess(
            includesPostProcessing: options.includesPostProcessing, library: library)

        let session = await RenderActor.shared.run {
            PathTracerStillSession(
                device: device,
                queue: queue,
                snapshot: snapshot,
                backend: backend,
                targetWidth: targetWidth,
                targetHeight: targetHeight,
                supersampleFactor: factor,
                exposure: exposure,
                toneMappingMode: stillToneMappingMode,
                qualitySettings: quality,
                library: library,
                resourceCache: cache,
                postProcess: postProcess
            )
        }
        guard let session else {
            return nil
        }
        return PathTracerStillRender(
            wantsMoreSamples: { await session.wantsMoreSamples },
            progress: { await session.progress },
            accumulateSample: { await session.accumulateSample() == .accumulated },
            makeImage: { await session.makeImage() }
        )
    }

    /// Builds the beauty post-process for a path-traced still, or `nil` when
    /// the still did not opt in (`includesPostProcessing == false`, the default — the still then stays
    /// tone-map-only and byte-identical to one without post processing). The post pass is a dedicated
    /// ``MetalRasterPostProcessPass`` instance configured for the `rgba16Float` accumulation format, so
    /// it reuses the raster post implementation without touching or racing the renderer's live/raster
    /// post pass. The uniforms come from the renderer's live ``bloom`` / ``colorGrading`` (including the
    /// shared vignette). AO is left disabled and the deferred view transform off: a still has no raster
    /// depth to sample, and the accumulation is already tone-mapped (display-referred), so only bloom,
    /// color grade, and vignette apply — the same beauty a raster still gets.
    private func makePathTracerStillPostProcess(
        includesPostProcessing: Bool,
        library: MTLLibrary
    ) -> PathTracerStillPostProcess? {
        guard includesPostProcessing else { return nil }
        let pass = MetalRasterPostProcessPass(device: device)
        guard (try? pass.configure(library: library, colorPixelFormat: .rgba16Float)) != nil else {
            return nil
        }
        let uniforms = GPURasterPostUniforms(
            tintAndSaturation: colorGrading.gpuTintAndSaturation,
            gradeParams: colorGrading.gpuParams,
            // AO disabled: a path-traced still has no raster depth buffer for the SSAO estimator.
            aoParams: SIMD4<Float>(0, 0.35, 4, 0.002),
            bloomParams: bloom.gpuParams,
            bloomOptions: bloom.gpuOptions,
            vignette: colorGrading.gpuVignette
        )
        return PathTracerStillPostProcess(
            pass: pass, uniforms: uniforms, usesMipChain: bloom.usesMipChain)
    }

    /// Test seam: runs the live path-tracer preview's image-production stage — the
    /// ``MetalPathTracerPreviewDriver`` (ray trace + upscale + blit) — into an offscreen texture, with no
    /// view/drawable and no editor chrome, so the preview driver is headless-testable. Not a production
    /// entry point; the live preview goes through ``renderPathTracerPreview``. Requires `renderMode` to be
    /// `.pathTracer` at the call site so the collector gathers scene items.
    func renderPathTracerPreviewImageForTesting(scene: Scene, camera cameraNode: Node, size: CGSize) -> RenderedImage? {
        guard let camera = cameraNode.getComponent(CameraComponent.self),
              (try? loadCoreResourcesIfNeeded()) != nil,
              let downsamplePipeline else {
            return nil
        }
        return offscreenImageRenderer.renderImage(
            size: size,
            options: RenderImageOptions(supersampleFactor: 1),
            colorPixelFormat: configuration.colorPixelFormat,
            downsamplePipeline: downsamplePipeline
        ) { [self] commandBuffer, target in
            let savedAspect = camera.aspect
            camera.setAspect(width: Float(target.renderWidth), height: Float(target.renderHeight))
            defer { camera.aspect = savedAspect }

            sceneRenderCollector.collectsSceneItems = true
            let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
            let snapshot = SceneRenderSnapshot(submission: submission, camera: camera, volumetric: volumetric)
            let input = MetalPathTracerPreviewDriver.Input(
                backend: pathTracerBackend,
                pathTracerSettings: pathTracerSettings,
                exposure: exposure,
                toneMappingMode: pathTracerSettings.resolvedDisplayTransform,
                requestedWidth: target.renderWidth,
                requestedHeight: target.renderHeight,
                frameSlot: 0,
                clearColor: clearColor(for: submission.environment.background)
            )
            var stats = RendererStats()
            return pathTracerPreviewDriver.encode(
                snapshot: snapshot,
                input: input,
                downsamplePipeline: downsamplePipeline,
                targetTexture: target.colorTexture,
                resourceCache: resourceCache,
                commandBuffer: commandBuffer,
                stats: &stats
            )
        }
    }

    private func makeDrawableLoadRenderCommandEncoder(
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) -> MTLRenderCommandEncoder? {
        let descriptor = makeDrawableLoadRenderPassDescriptor(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture
        )
        return commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
    }

    private nonisolated static func hasForegroundLayerItems(in snapshot: RenderFrameSnapshot) -> Bool {
        snapshot.settings.foregroundLayer.isEnabled
            && snapshot.visibleItems.hot.contains { $0.renderLayer == .foreground }
    }

    private nonisolated static func encodeForegroundLayer(
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        drawableTexture: MTLTexture,
        drawableSize: CGSize,
        depthTexture: MTLTexture?,
        forwardPass: MetalForwardRenderPass,
        pipeline: MTLRenderPipelineState?,
        transparentPipeline: MTLRenderPipelineState?,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        shadows: MetalForwardRenderPass.ShadowBindings,
        options: MetalForwardRenderPass.RenderOptions,
        precomputedTileBindings: MetalForwardRenderPass.ForwardLightTileBindings?,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Bool {
        guard hasForegroundLayerItems(in: snapshot),
              let pipeline,
              let depthTexture else {
            return true
        }

        let descriptor = makeForegroundLayerRenderPassDescriptor(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture
        )
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }

        var foregroundUniforms = frameUniforms
        forwardPass.encodeForwardPass(
            snapshot: snapshot,
            frameUniforms: &foregroundUniforms,
            pipeline: pipeline,
            transparentPipeline: transparentPipeline,
            viewportSize: drawableSize,
            drawsViewportGrid: false,
            environment: environment,
            shadows: shadows,
            options: options,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            layerMode: .foregroundOnly,
            precomputedTileBindings: precomputedTileBindings,
            sampleCount: 1
        )
        encoder.endEncoding()
        return true
    }

    private func makeDrawableLoadRenderPassDescriptor(
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?
    ) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        if let depthTexture {
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.loadAction = .load
            descriptor.depthAttachment.storeAction = .store
        }
        return descriptor
    }

    private nonisolated static func makeForegroundLayerRenderPassDescriptor(
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture
    ) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1.0
        descriptor.depthAttachment.storeAction = .dontCare
        return descriptor
    }

    private func clearColor(for background: SceneBackground) -> MTLClearColor {
        switch background {
        case .rendererDefault:
            return configuration.clearColor
        case .color(let color, let colorEncoding):
            let linearColor = colorEncoding.decodeToLinear(color)
            return MTLClearColor(
                red: Double(linearColor.x),
                green: Double(linearColor.y),
                blue: Double(linearColor.z),
                alpha: 1
            )
        case .proceduralSky(let sky):
            // The sky fullscreen pass overwrites every pixel, so this clear is only a fallback;
            // use the horizon tone so any uncovered pixel blends in.
            let linearColor = sky.colorEncoding.decodeToLinear(sky.horizonColor)
            return MTLClearColor(
                red: Double(linearColor.x),
                green: Double(linearColor.y),
                blue: Double(linearColor.z),
                alpha: 1
            )
        case .cubemap:
            // The skybox samples the environment cubemap over every pixel; this clear is only a fallback.
            return MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        }
    }

    private func updateShadowDiagnostics(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        pointLights: [MetalPointShadowPass.Light],
        spotLights: [MetalSpotShadowPass.Light],
        shadowSettings: RendererShadowSettings
    ) {
        let pointRequested = snapshot.lights.reduce(0) { $0 + ($1.type == .point && $1.castsShadows ? 1 : 0) }
        // Area lights share the spot budget (spot-like fallback projection), so count them here.
        let spotRequested = snapshot.lights.reduce(0) { $0 + (($1.type == .spot || $1.type == .area) && $1.castsShadows ? 1 : 0) }
        let directionalRequested = MetalShadowPass.directionalShadowCasterCount(in: snapshot.lights)
        shadowDiagnostics = ShadowDiagnostics(
            isEnabled: shadowSettings.isEnabled,
            directionalShadowActive: shadowFrame.isEnabled && shadowSettings.isEnabled,
            directionalCascadeCount: shadowSettings.cascadeCount,
            directionalMapSize: shadowSettings.mapSize,
            pointShadowActiveCount: pointLights.count,
            pointShadowRequestedCount: pointRequested,
            pointShadowCubeSize: pointShadowPass.cubeResolution,
            spotShadowActiveCount: spotLights.count,
            spotShadowRequestedCount: spotRequested,
            spotShadowMapSize: spotShadowPass.mapResolution,
            shadowCasterMeshCount: snapshot.shadowItems.hot.count,
            directionalShadowRequestedCount: directionalRequested
        )
        // One cascaded map exists: extra casting directionals silently render unshadowed (they light
        // through walls), which reads as a broken sun. Warn once per oversubscription episode.
        if directionalRequested > 1, !warnedDirectionalShadowOversubscription {
            warnedDirectionalShadowOversubscription = true
            Self.logger.warning(
                "\(directionalRequested) directional lights request shadows; only the strongest gets the cascaded map — the others render unshadowed. Disable castsShadows on fill directionals."
            )
        } else if directionalRequested <= 1 {
            warnedDirectionalShadowOversubscription = false
        }
    }

    #if DEBUG
    /// Test seam: drives one no-op frame through the async render worker and reports whether
    /// ``wantsContinuousRendering`` is true at the exact moment the worker completion runs on the main
    /// thread — the same instant `RenderLoop.tick`'s completion evaluates it, while the worker still
    /// marks the frame in flight. Used by the on-demand idle-settle regression test to reproduce the
    /// self-perpetuating continuous-render loop without a live `MTKView` drawable.
    ///
    /// - Parameter snapshot: a frame snapshot to hand off (content is unused; the worker body is a
    ///   no-op, so any valid snapshot works).
    /// - Returns: `wantsContinuousRendering` sampled inside the in-flight completion, or `nil` if the
    ///   worker rejected the submission (already busy).
    func debugWantsContinuousRenderingWhileAsyncFrameInFlight(snapshot: RenderFrameSnapshot) -> Bool? {
        let plan = renderWorker.makeFramePlan(
            for: renderWorker.beginFrame(MetalRenderWorker.FrameInput(
                snapshot: snapshot,
                frameSlot: 0,
                buildsHiZPyramid: false,
                usesHiZVisibilityCulling: false
            )),
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: false,
                hasRasterTransparentMainItems: false,
                hasWeightedOITPipeline: false,
                usesMSAA: false
            )
        )
        let finished = DispatchSemaphore(value: 0)
        let sampleLock = NSLock()
        var sampled: Bool?
        let didSubmit = renderWorker.submitFrameIfIdle(for: plan) {
            // Worker body: no encoding needed for the idle-signal check.
        } completion: {
            let value = self.wantsContinuousRendering
            sampleLock.lock()
            sampled = value
            sampleLock.unlock()
            finished.signal()
        }
        guard didSubmit else { return nil }
        // The completion hops to the main queue; pump it so the semaphore is satisfied without deadlock.
        while finished.wait(timeout: .now()) == .timedOut {
            RunLoop.main.run(mode: .default, before: Date(timeIntervalSinceNow: 0.005))
        }
        sampleLock.lock()
        defer { sampleLock.unlock() }
        return sampled
    }
    #endif

}
