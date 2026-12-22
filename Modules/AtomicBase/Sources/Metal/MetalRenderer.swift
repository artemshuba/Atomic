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
    /// A terminally torn-down renderer cannot attach or create new render resources.
    case rendererTornDown
    case functionNotFound(String)
    case invalidShaderMaterialDefinition(String)
    /// `setEnvironmentCubemap(_:sourceURL:)` was given a texture whose `textureType` is not `.typeCube`.
    case environmentTextureNotCube(MTLTextureType)
}

/// Metal-backed implementation of ``Renderer``.
///
/// `MetalRenderer` owns the GPU device, render passes, resource caches, and realtime/still render
/// entry points. Live view calls are main-actor isolated for AppKit/MetalKit compatibility; the
/// completion-based realtime path may encode supported work on the render worker. Resource-changing
/// host calls drain admitted CPU encoding before mutation; they do not wait for GPU completion.
/// Reset invalidates pending publication, and teardown permanently closes rendering admission.
@MainActor
public final class MetalRenderer: @MainActor Renderer {
    /// Exact accumulated time written to `FrameUniforms.cameraPositionAndTime.w` for live shader frames.
    /// Hosts can timestamp immutable presentation data in the renderer's clock domain instead of assuming
    /// another monotonic clock shares its origin or bounded-gap policy.
    public var shaderTimeSeconds: Double { time }

    /// Optional native presentation diagnostics. Nil (the default) installs no drawable handler.
    /// The handler is captured per submission and invoked on Metal's callback thread, not the main
    /// actor; keep it short and synchronize host-owned storage. Late samples may arrive after reset
    /// or replacement of this property. Correlate by frame index and manage capture lifetime in the
    /// host. GPU completion, missing drawables and coalesced calls remain separate frame outcomes.
    /// Teardown clears this property and rejects later installation; already admitted drawable
    /// callbacks may still hold their copied sink until Metal releases them.
    public var presentationHandler: (@Sendable (RenderPresentationSample) -> Void)? {
        get { presentationHandlerStorage }
        set { if !isTornDown { presentationHandlerStorage = newValue } }
    }
    private var presentationHandlerStorage: (@Sendable (RenderPresentationSample) -> Void)?

    /// Opt-in, frame-indexed GPU tile-overflow samples. Nil by default: ordinary frames install no
    /// readback or capture storage. CPU-binned grids remain in ``RendererStats/forwardTileLightOverflowCount``.
    /// Samples arrive on a Metal completion thread after GPU work and frame-slot release; keep the
    /// callback short and marshal UI changes to the main actor. Missing callbacks remain unavailable.
    /// Teardown clears/rejects installation; already admitted submissions may deliver their copied sink.
    /// - Performance: Enabling this makes culling count intersections beyond the shading capacity,
    ///   then reads one scalar per GPU tile at completion. Include that overhead in measured captures.
    public var lightTilingHandler: (@Sendable (RenderLightTilingSample) -> Void)? {
        get { lightTilingHandlerStorage }
        set { if !isTornDown { lightTilingHandlerStorage = newValue } }
    }
    private var lightTilingHandlerStorage: (@Sendable (RenderLightTilingSample) -> Void)?

    /// Optional observation of each stats publication on the main actor. Polling ``stats`` from a
    /// later GPU-completion callback can miss a row if a newer frame has already published. This
    /// observer receives the published value directly; correlate it using ``RendererStats/frameIndex``.
    /// A frame may publish more than once (for example pending/completed GPU status); coalesced
    /// requests publish no row. GPU duration remains the separately documented lagged measurement.
    /// Keep the callback short and read-only: do not render, reset or reconfigure from this callback.
    /// Use weak ownership if the sink owns the renderer. Nil adds no observation work. Teardown
    /// clears the observer and rejects later installation.
    public var statisticsHandler: (@MainActor (RendererStats) -> Void)? {
        get { statsRecorder.observer }
        set { if !isTornDown { statsRecorder.observer = newValue } }
    }

    static let logger = AtomicLog.logger("MetalRenderer")

    /// Whether main scene geometry should be rendered as wireframe.
    public var isWireframeModeEnabled = false
    /// Active renderer mode for live frames.
    public var renderMode: RendererMode
    /// Backend used by realistic/path-traced preview rendering.
    public var pathTracerBackend: RayTracingBackend
    private var pathTracerMaximumDimensionStorage: Int
    /// Maximum output dimension used by progressive path-traced preview rendering. Changing it
    /// drains admitted CPU encoding before replacing size-dependent textures; ignored after teardown.
    public var pathTracerMaximumDimension: Int {
        get { pathTracerMaximumDimensionStorage }
        set {
            let sanitizedDimension = max(32, newValue)
            guard !isTornDown, sanitizedDimension != pathTracerMaximumDimensionStorage else { return }
            renderWorker.waitUntilIdleEncoding()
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
    /// What a live raster view is brought to the window's size with. `.bilinear` by default, which leaves a view at full
    /// resolution as it is drawn; `.temporal` takes the place of the temporal resolve there.
    public var rasterUpscaling = RendererRasterUpscaling.bilinear {
        didSet {
            guard rasterUpscaling != oldValue else { return }
            // Settles again: each kind jitters over a cycle of its own.
            taaHistoryInvalidationPending = true
        }
    }
    /// Whether the live raster view lowers its resolution while the camera or something in the scene moves and the GPU
    /// makes frames late, its own load or another program's: down to 0.6 of ``rasterResolutionScale``, in steps, and
    /// back as it recovers. A view at rest is drawn in full, and editor chrome always is. Off by default.
    public var adaptsRasterResolution = false {
        didSet { if adaptsRasterResolution != oldValue { resolutionMeter = RasterResolutionMeter() } }
    }
    /// Test seam: a test puts in one that starts lower.
    var resolutionMeter = RasterResolutionMeter()
    /// Whether the last live frame was drawn below the host's own scale, so that one in full is still to come.
    private var drewReducedForMotion = false
    /// Active debug visualization mode.
    public var debugViewMode: RendererDebugViewMode
    /// A group of channels host surface shaders write instead of their lighting, for baking them into
    /// textures (see ``SurfaceChannelView``); nil draws them normally.
    public var surfaceChannelView: SurfaceChannelView?
    /// Optional quality preset applied to path-tracer and shadow settings when assigned.
    public var qualityPreset: RendererQualityPreset? {
        didSet {
            guard let qualityPreset else { return }
            let settings = qualityPreset.settings
            // A quality tier is a cost bundle, not a look: the path tracer's display transform stays
            // whatever the scene (or the host) set. Presets carry `nil` there, and adopting it wholesale
            // silently put the path tracer back on the engine's filmic default after
            // `applySceneRenderSettings` had applied the authored tone map — the editor applies its
            // tier right after the scene settings, so the scene's `none` never reached the viewport.
            var pathTracer = settings.pathTracerSettings
            pathTracer.pathTracerDisplayTransform = pathTracerSettings.pathTracerDisplayTransform
            // The ambient's meaning is the host's lighting model, not a cost: it stays too.
            pathTracer.ambientLighting = pathTracerSettings.ambientLighting
            pathTracer.skyPortals = pathTracerSettings.skyPortals
            pathTracerSettings = pathTracer
            shadowSettings = settings.shadowSettings
        }
    }
    /// Quality settings used by progressive path-traced preview rendering.
    public var pathTracerSettings: RendererPathTracerSettings {
        didSet {
            pathTracerSettings = pathTracerSettings.sanitized()
            // Keep this MainActor setter data-only. Live path-tracer frames encode on the serial
            // render worker, so touching the coordinator here would race a frame already reading its
            // pass state. The immutable frame snapshot is applied by MetalPathTracerPreviewDriver at
            // the top of the next encode on that same worker.
        }
    }
    /// Exposure multiplier applied during tone mapping.
    public var exposure: Float
    /// Tone mapping operator applied to rendered color.
    public var toneMappingMode: RendererToneMappingMode
    /// When the raster path runs its scene-colour pipeline in scene-referred HDR and defers exposure +
    /// tone mapping to the post composite (see ``RendererHDROrderingMode``).
    ///
    /// `.temporalOnly` (default) keeps the historical gate — HDR ordering only while TAA is active —
    /// so every non-TAA frame is byte-identical. `.always` extends it to every shaded frame that runs
    /// the scene-colour/post pipeline, including MSAA frames (whose forward colour attachment becomes
    /// a multisampled `rgba16Float` resolving into the HDR transient) and the offscreen still path.
    /// Takes effect on the next frame; the format-matched pipeline variants build lazily, and a frame
    /// that cannot build them silently keeps the display-referred pipeline.
    public var hdrOrdering: RendererHDROrderingMode = .temporalOnly
    /// Dither the last write into an 8-bit render target by ±half a quantisation step, using a static
    /// interleaved-gradient-noise pattern (see ``Renderer/outputDithering``).
    ///
    /// Applied exactly once per path: at the end of the raster post composite for the live/accumulated
    /// path, and in the supersample downsample for the HDR offscreen still path (whose post composite
    /// writes an `rgba16Float` intermediate and must not dither). Deterministic — no frame index — so
    /// repeated renders of one frame stay bit-identical. `false` (default) is byte-identical.
    public var outputDithering: Bool = false
    /// Forces every shadow-casting light onto one shadow technique (see
    /// ``Renderer/shadowTechniqueOverride``). `nil` (default) honours the authored per-light choice
    /// and leaves the submission untouched.
    ///
    /// Applied once to the collected submission, before any consumer reads `shadowTechnique`, so the
    /// RT-shadow plan, the scene-item collection gate, and the still path can never disagree about
    /// which lights are ray traced. Not applied to the path-tracer path, which traces its own shadows
    /// and never reads this field.
    public var shadowTechniqueOverride: LightShadowTechnique?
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

    /// Irradiance probes over a region of the scene (``RendererProbeVolumeSettings``).
    /// Off by default. Realtime raster only, on devices with hardware ray tracing; the live viewport
    /// keeps rendering while the probes update, and the offscreen still path runs every update cycle
    /// before it shades.
    public var probeVolume: RendererProbeVolumeSettings {
        get { probeVolumeStorage }
        set { probeVolumeStorage = newValue.sanitized() }
    }
    private var probeVolumeStorage = RendererProbeVolumeSettings()

    /// Whether this frame's probes need the traced scene: active settings on a ray-tracing device.
    private var probeVolumeTraceActive: Bool {
        probeVolumeStorage.isActive && probeVolumePass.isSupported
    }

    /// The baked lightmap of walls, floors and ceilings (``RendererLightmapSettings``). Off by default.
    /// Realtime raster only, on devices with hardware ray tracing; the live viewport keeps rendering while
    /// the bake has work left, and the offscreen still path finishes it before it shades.
    public var lightmap: RendererLightmapSettings {
        get { lightmapStorage }
        set { lightmapStorage = newValue.sanitized() }
    }
    private var lightmapStorage = RendererLightmapSettings()

    /// Whether this frame's lightmap needs the traced scene: enabled on a ray-tracing device.
    private var lightmapTraceActive: Bool {
        lightmapStorage.isEnabled && lightmapPass.isSupported
    }
    /// Position in the TAA jitter sequence; advances once per live raster frame while TAA is on.
    private var taaFrameIndex: UInt32 = 0
    /// Bounded convergence window for the on-demand keepalive: re-armed to
    /// the jitter's cycle and ``taaSettleMargin`` whenever TAA history restarts converging (camera/content motion,
    /// invalidation), decremented once per rendered static frame, and reported through
    /// ``wantsContinuousRendering`` while nonzero — *genuine pending work*, never a bare
    /// in-flight flag (the on-demand idle contract).
    private var taaSettleFramesRemaining = 0
    /// Frames TAA needs to converge after a discontinuity besides one full jitter cycle, for the feedback's time
    /// constant of about 10 frames at the default 0.9.
    private static let taaSettleMargin = 4
    /// HDR ordering: the scene-color transient's format while the HDR pipeline is active
    /// (TAA/SSGI) — scene-referred linear HDR, precise enough for temporal accumulation. The
    /// display-referred path keeps the native format resolved from `configuration.colorFormat` unchanged.
    nonisolated static let hdrSceneColorFormat: MTLPixelFormat = .rgba16Float

    /// The output-dither amplitude (one quantisation step) for a final render target, or `0` when the
    /// target must not be dithered.
    ///
    /// Only **sRGB-encoded 8-bit** targets are dithered. Those are the ones that quantise a smooth
    /// gradient coarsely enough to band, *and* the ones whose quantisation grid the shader-side offset
    /// is calibrated for: the hardware encodes linear → sRGB on store, so the shader applies its
    /// ±½-step offset in encoded space (see the dither block in `f_raster_bloom_composite`). A plain
    /// (non-sRGB) 8-bit target stores the shader value directly, so the same encoded-space offset would
    /// be wrong there, and float targets have no visible quantisation to break up — both return `0`,
    /// keeping their output byte-identical whatever ``outputDithering`` says.
    nonisolated static func outputDitherAmplitude(for format: MTLPixelFormat) -> Float {
        switch format {
        case .bgra8Unorm_srgb, .rgba8Unorm_srgb: 1.0 / 255.0
        default: 0
        }
    }
    /// Previous frame's unjittered view-projection, for the settle logic's "did the camera move"
    /// check (compared before jitter so jitter itself never re-arms the window).
    private var taaPreviousViewProjection: Matrix4x4?
    /// The width the last TAA frame was rendered at, pixels.
    private var taaRenderWidth = 0
    private var cameraMotion = CameraMotion()
    private var sceneMotion = SceneMotion()
    /// Previous frame's camera position, for the teleport heuristic.
    private var taaPreviousCameraPosition: Vector3?
    /// Scene identity of the last TAA frame; a different scene object invalidates history.
    private var taaSceneIdentity: ObjectIdentifier?
    /// The ``Scene/continuityID`` of the last temporal frame's scene.
    private var taaContinuityID: UUID?
    /// How often temporal accumulation started over because the scene became another one.
    private(set) var sceneCutCountForTesting = 0
    /// What the last TAA frame was lit by; a change restarts or re-settles the history
    /// (``TemporalLightingKey``).
    private var taaLightingKey: TemporalLightingKey?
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
    /// Lets tests draw accumulated stills with specialized opaque pipelines (see
    /// ``MetalFrameGraphBuilder/FrameGraphInputs/specializesOpaqueShading``).
    var specializesAccumulatedStills = false
    /// One-shot latch for the "multiple directional lights request shadows" diagnostics warning;
    /// re-arms when the scene drops back to a single casting directional.
    private var warnedDirectionalShadowOversubscription = false

    /// Requests a raster temporal-AA history restart (velocity tracking + resolve accumulation),
    /// applied safely at the start of the next live frame.
    private func invalidateTemporalAAHistory() {
        taaHistoryInvalidationPending = true
    }

    /// The AO pass's accumulated factor texture (see `MetalAmbientOcclusionPass.accumulatedTextureForTesting`).
    func ambientOcclusionAccumulationTextureForTesting() -> MTLTexture? {
        ambientOcclusionPass?.accumulatedTextureForTesting
    }

    /// Test seam: how many times the sky-occlusion height map has been drawn.
    var skyOcclusionDrawCountForTesting: Int { skyOcclusionPass.drawCount }

    /// Test seam: how many times the sky-occlusion ranges have been worked out.
    var skyOcclusionRangeCountForTesting: Int { skyOcclusionPass.rangeCount }

    /// Test seam: the sky-occlusion ranges (RG32Float per tile), or `nil` without a map.
    func skyOcclusionRangeTextureForTesting() -> MTLTexture? {
        skyOcclusionPass.output?.ranges
    }

    /// Test seam: whether the forward shader gets the sky-occlusion ranges, or taps the map everywhere.
    var skyOcclusionUsesRangesForTesting: Bool {
        get { skyOcclusionPass.usesRanges }
        set { skyOcclusionPass.usesRanges = newValue }
    }

    /// Test seam: probe-volume update cycles run since the renderer was created.
    var probeVolumeCycleCountForTesting: Int { probeVolumePass.totalCycles }
    var lightmapSweepCountForTesting: Int { lightmapPass.totalSweeps }
    /// Test seam: atlas layouts the lightmap has made since the renderer was created.
    var lightmapLayoutCountForTesting: Int { lightmapPass.totalLayouts }
    /// Test seam: triangles the lightmap has packed for its traced scene since the renderer was created.
    var lightmapPackedTriangleCountForTesting: Int { lightmapPass.totalPackedTriangles }

    /// Test seam: the current SSGI injection texture (last completed frame's accumulated,
    /// full-resolution bounce irradiance + confidence), or `nil` when SSGI has produced no output
    /// since the last invalidation. Not used on the render path.
    func screenSpaceGIInjectionTextureForTesting() -> MTLTexture? {
        ssgiPass.injectionTexture
    }

    /// Test seam: the world normals the last velocity encode wrote for the SSGI gather
    /// (octahedral `rg16Snorm`), or `nil` when it wrote none.
    func screenSpaceGINormalTextureForTesting() -> MTLTexture? {
        velocityPass.normalTexture
    }

    /// Test seam: whether a `globalIllumination` enable toggle deferred its SSGI-history reset to the
    /// next frame top (the fixed, race-free path) instead of mutating ``ssgiPass`` from the setter.
    var ssgiHistoryInvalidationIsPendingForTesting: Bool { ssgiHistoryInvalidationPending }

    /// Test seam: the temporally accumulated SSR contribution (premultiplied HDR reflection rgb +
    /// strength), or `nil` before the stabilized path has produced a frame since the last
    /// invalidation. Feeds the `[STABILITY]` probe; not used on the render path.
    func screenSpaceReflectionAccumulationTextureForTesting() -> MTLTexture? {
        screenSpaceReflectionPass.accumulatedReflectionTextureForTesting
    }

    /// Test seam: whether an SSR settings change deferred its history reset to the next frame top.
    var ssrHistoryInvalidationIsPendingForTesting: Bool { ssrHistoryInvalidationPending }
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
    /// Optional wash of colour over chosen objects, such as the one under the pointer.
    public var objectHighlights: RendererObjectHighlightSettings?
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
        set {
            renderWorker.waitUntilIdleEncoding()
            environmentCoordinator.setEnvironmentTexture(newValue, sourceURL: nil)
        }
    }
    /// Portable environment asset currently selected by the host.
    public var environmentReference: RendererEnvironmentReference? {
        environmentCoordinator.reference
    }
    /// Directory used to cache generated IBL textures for the current environment.
    public var environmentCacheDirectory: URL? {
        get { environmentCoordinator.cacheDirectory }
        set {
            renderWorker.waitUntilIdleEncoding()
            environmentCoordinator.cacheDirectory = newValue
        }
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
        didSet {
            screenSpaceReflection = screenSpaceReflection.sanitized()
            // Any settings change restarts the temporal reflection accumulation at the next frame
            // top (the race-free deferred path, mirroring `ssgiHistoryInvalidationPending`), so a
            // parameter edit never blends two looks across the history.
            if screenSpaceReflection != oldValue { ssrHistoryInvalidationPending = true }
        }
    }
    /// Deferred SSR-history reset consumed at the next frame top (no worker in flight), set by
    /// ``screenSpaceReflection`` changes — the same deferred-invalidation scheme SSGI uses.
    private var ssrHistoryInvalidationPending = false
    /// Shadow-map quality and enablement settings.
    ///
    /// The local-light shadow budgets (`maxPointShadowLights`/`maxSpotShadowLights`) and the point
    /// cube's face size (`pointShadowCubeSize`) are init-time:
    /// the cube/spot shadow arrays and slot-assignment state were allocated at the budgets the
    /// renderer was created with (`RenderConfiguration.shadowSettings`), so assignments here keep
    /// those values (the setter normalizes the budget fields back to the active budgets). Map-size
    /// changes drain admitted CPU encoding before reconfiguring shared shadow resources.
    public var shadowSettings: RendererShadowSettings {
        didSet {
            let previousMapSize = oldValue.mapSize
            let previousSpotMapSize = oldValue.spotShadowMapSize
            var sanitized = shadowSettings.sanitized()
            sanitized.maxPointShadowLights = pointShadowPass.maxLights
            sanitized.maxSpotShadowLights = spotShadowPass.maxLights
            sanitized.pointShadowCubeSize = pointShadowPass.cubeResolution
            shadowSettings = sanitized
            // The cascade count sizes the directional depth array, so it reallocates like the map size;
            // comparing only `mapSize` once left a count-only change silently unapplied.
            let directionalMapChanged = shadowSettings.mapSize != previousMapSize
                || shadowSettings.cascadeCount != oldValue.cascadeCount
            if directionalMapChanged || shadowSettings.spotShadowMapSize != previousSpotMapSize {
                renderWorker.waitUntilIdleEncoding()
            }
            if directionalMapChanged {
                shadowPass.updateMapSize(shadowSettings.mapSize, cascadeCount: shadowSettings.cascadeCount)
            }
            if shadowSettings.spotShadowMapSize != previousSpotMapSize {
                spotShadowPass.updateResolution(shadowSettings.spotShadowMapSize)
            }
        }
    }
    /// Whether expensive per-frame memory/cache diagnostics are collected.
    public var collectsDetailedStats = false
    /// Requests a per-pass breakdown. Metal currently reports `[]`: timestamps between asynchronous
    /// encoders cannot establish pass cost. The setting is retained for source compatibility; no
    /// sampling buffers or profiling encoders are allocated. Whole-frame/RT-dispatch timing remains.
    public var collectsPassTimings = false
    /// Live frame statistics from the most recently published frame. Backed by
    /// ``MetalFrameStatsRecorder``, which owns the per-frame begin/skip/finalize/publish transitions.
    public var stats: RendererStats {
        get { statsRecorder.stats }
        set { statsRecorder.publish(newValue) }
    }
    private let statsRecorder = MetalFrameStatsRecorder()
    /// Most recent rejected render/export cause. A successful completed operation clears it.
    /// Reading this never waits for the GPU; completion outcomes carry their own immutable cause.
    public private(set) var lastRenderFailure: RenderFailure?
    var commandCompletionPolicy = MetalCommandCompletionPolicy()
    #if DEBUG
    var debugFrameEncodingFailure: RendererFrameStatus?
    #endif
    private var resourceEpoch = UUID()
    private var isTornDown = false
    /// Internal deterministic A/B and emergency fallback switch. Captured into each immutable raster
    /// frame snapshot before worker encoding; production defaults to the instanced path.
    var usesInstancedMeshDrawing = true
    /// Counters from the most recent raster still or render-view encode.
    /// Read immediately after a successful raster `renderImage` call; failed/other render paths do
    /// not supply a successful observation. This is separate from live `stats` and its frame index.
    /// Cache byte/count fields require `collectsDetailedStats`; allocation counters cover only their
    /// named resource categories, not total CPU/Metal allocation traffic or physical ownership.
    public private(set) var lastOffscreenRasterStats = RendererStats()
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
    /// Cascades the directional shadow pass renders and the depth-array slices it holds — what
    /// ``shadowSettings`` actually applied, as opposed to what was requested. Test/diagnostic read.
    var activeDirectionalCascades: (count: Int, arrayLength: Int) {
        (shadowPass.cascadeCount, shadowPass.depthTexture?.arrayLength ?? 0)
    }

    /// Test/diagnostic switch (see ``MetalShadowPass``): when `false`, directional cascades encode one
    /// draw per shadow caster instead of instanced runs. Used for a same-session instanced-vs-scalar
    /// A/B; production leaves it `true`.
    var usesInstancedShadowSubmission: Bool {
        get { shadowPass.usesInstancedSubmission }
        set { shadowPass.usesInstancedSubmission = newValue }
    }
    /// Test/diagnostic switch (see ``MetalShadowPass/cullsCastersPerCascade``): when `false`, every
    /// directional cascade draws every caster. Production leaves it `true`.
    /// Pipelines live frames on the asynchronous worker path: a frame requested while the previous
    /// one still encodes collects and captures its snapshot at once, then waits for that encoding to
    /// finish and runs the previous frame's main completion before preparing pass state and submitting.
    /// When `false`, such a request is coalesced (dropped) instead, so a frame costs main preparation
    /// plus worker encoding. Default `true`.
    public var overlapsFrameCaptureWithEncoding = true
    /// Whether a live frame that cannot start yet, because the one before still encodes or the GPU is behind, is put
    /// off instead of holding the main thread until it can. It goes on by itself, with the scene as it is by then; a frame
    /// asked for meanwhile is coalesced into it. Off by default. Needs ``overlapsFrameCaptureWithEncoding``.
    public var postponesBusyFrames = false
    /// A live frame waiting to start (``postponesBusyFrames``).
    private struct PostponedFrame {
        var scene: Scene
        var cameraOverride: Node?
        /// Taken where the frame before still encoded: the time is free. Nil where the GPU is behind, and where the
        /// scene would go on meanwhile and have it taken again.
        let capture: LiveFrameCapture?
        /// What the scene showed when the frame was put off.
        let view: PostponedView
        let postponedAt: CFTimeInterval
        let completion: @MainActor (RenderFrameOutcome) -> Void
    }
    private var postponedFrame: PostponedFrame?
    /// What a scene shows, as far as tells whether it goes on while a frame waits.
    private struct PostponedView: Equatable {
        let camera: simd_float4x4?
        let revisions: [UInt64]

        @MainActor
        init(scene: Scene, cameraOverride: Node?) {
            camera = (cameraOverride ?? scene.activeCamera)?.worldMatrix.simdMatrix
            revisions = MetalRenderer.revisions(of: scene)
        }
    }
    /// Whether the last postponed frame showed the scene as it was when put off. Where input moves the camera between
    /// two frames it does not, and a capture taken ahead is taken twice.
    private var sceneKeepsWhilePostponed = true
    /// Test seam: whether a live frame is waiting to start.
    var isFramePostponed: Bool { postponedFrame != nil }
    /// Test seam: ahead captures discarded because something they read changed before admission.
    private(set) var retakenAheadCaptureCount = 0
    var cullsShadowCastersPerCascade: Bool {
        get { shadowPass.cullsCastersPerCascade }
        set { shadowPass.cullsCastersPerCascade = newValue }
    }
    /// Test/diagnostic switch (see ``MetalShadowPass/limitsLookupsToCasters``). Production leaves it
    /// `true`.
    var limitsShadowLookupsToCasters: Bool {
        get { shadowPass.limitsLookupsToCasters }
        set { shadowPass.limitsLookupsToCasters = newValue }
    }
    /// Build the GPU Hi-Z depth pyramid each frame, for ``usesHiZVisibilityCulling``. Default `false`.
    ///
    /// - Performance: costs a compute pass over the whole depth buffer plus, under MSAA, storing it
    ///   (1.7 ms of a 4064×2504 frame on an M2 Pro). Nothing else reads the pyramid.
    public var buildsHiZPyramid = false
    /// Previous-frame GPU Hi-Z visibility culling. Default `false`: the renderer skips opaque main-layer
    /// draws only when the conservative safety gate proves the view, scene content, transforms, mesh
    /// revisions, and material depth policy are unchanged — so it saves nothing while the camera moves,
    /// and an on-demand viewport draws almost no frames while it does not. Turn it on for a scene with
    /// many occluded objects that keeps drawing from a still camera.
    public var usesHiZVisibilityCulling = false
    /// Reuse shadow maps across frames (static-shadow caching) — the default — instead of re-rendering
    /// them every frame; set false to disable. A point light's cube map is kept while the light and
    /// the shadow casters are unchanged (validated visually identical with a large CPU saving on static
    /// many-light scenes); a moved light or caster re-renders it. The directional cascades keep their
    /// texels while the camera moves: a live frame draws only the strips each cascade's window newly
    /// covers and the footprints of casters that changed (`DirectionalShadowCache`).
    public var cacheStaticShadows = true
    /// Whether offscreen stills keep the directional cascades' texels from the frame before, as a
    /// live view does under ``cacheStaticShadows``. Off: a still draws its cascades whole. A switch for
    /// tests and for benchmarks that render a moving camera offscreen.
    var stillsReuseCascadeTexels = false
    /// Whether the host still waits for some of the scene's materials, such as a bake under way. The live path
    /// tracer waits with it, and the raster picture draws in its place: traced on the stand-ins, the picture would
    /// converge flat and start over as each material came in.
    public var pathTracerAwaitsHostMaterials = false
    /// Whether the last live frame drew the raster picture in the path tracer's place, because the host still
    /// waits for materials (``pathTracerAwaitsHostMaterials``) or the path tracer's atlas does not hold every
    /// material texture yet.
    public private(set) var isPathTracerWaitingForMaterials = false

    /// Whether asynchronous render resources are still being prepared.
    public var hasPendingRenderResources: Bool {
        renderMode == .pathTracer && pathTracerCoordinator.hasPendingRenderResources
    }

    /// Whether shader materials on screen still draw their fallback surface, their pipelines being built in the
    /// background. A live frame never builds one itself: on a cold Metal cache each takes up to half a second.
    var hasPendingShaderMaterialPipelines: Bool { forwardPass.hasPendingShaderMaterialPipelines }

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
        guard renderMode == .pathTracer, !isPathTracerWaitingForMaterials else {
            // Realtime (or the raster picture drawn while the path tracer waits for its materials): TAA convergence is the one genuine realtime keepalive — a *bounded*
            // settle window (`taaSettleFramesRemaining`, re-armed only by camera/content motion
            // or a history invalidation, decremented per rendered static frame). Once converged
            // it reads zero and the on-demand viewport idles; it is never derived from an
            // in-flight worker frame (which would keep the viewport awake forever).
            // Probe updates are the other bounded keepalive: cycles run after a change, then stop.
            // Shader materials whose pipelines are building draw their fallback until a frame takes them over.
            return (antiAliasingStorage.isTemporal && taaSettleFramesRemaining > 0)
                || hasPendingShaderMaterialPipelines
                || drewReducedForMotion
                || (probeVolumeTraceActive && stats.probeVolumeUpdatePending)
                || (lightmapTraceActive && stats.lightmapBakePending)
                || (shadowSettings.cachesRayTracedShadowsOnSurfaces && isSurfaceShadowAtlasChanging)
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
    /// Analytic (point/spot/directional/area) lights the raster forward path evaluates per frame. This is
    /// also the collector's budget, so it bounds how many lights reach any backend.
    nonisolated static let maxRasterForwardLights = RendererShadowSettings.maxAnalyticLights
    /// Analytic lights the path tracer evaluates directly.
    ///
    /// This used to alias ``maxRasterForwardLights`` so the two backends could not disagree. They now can:
    /// the raster budget is tiled (per-fragment cost is bounded by the per-tile list), while the tracer
    /// evaluates every analytic light per bounce with no tiling, so the raster number is not affordable
    /// here. Holding the historical value keeps traced output and cost exactly as they were; a scene
    /// between this and the raster budget renders more lights in raster than in the tracer, and the
    /// surplus is reported in ``RendererStats/droppedLightCount``. Raising it needs its own measurement.
    ///
    /// Emissive geometry is sampled separately (ReSTIR DI over the emissive triangle list) and is not
    /// bounded by this number.
    nonisolated static let maxPathTracerAnalyticLights = 64
    /// Half-angle (radians) of the spot-like perspective projection an `.area` light's shadow-map
    /// fallback renders from the rect center (~69°). Wide enough to shadow the softbox's main
    /// throw; the rect's full emitting hemisphere cannot fit one perspective map, so geometry
    /// outside this cone is unshadowed by the fallback (documented approximation — `.rayTraced`
    /// is the accurate soft-shadow path for area lights).
    nonisolated static let areaShadowProjectionHalfAngle: Float = 1.2

    private static let maxLights = maxRasterForwardLights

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
    /// Sticky memory of "last frame's light set planned ray-traced shadows". The live collect reads
    /// it *before* lights are known, so steady-state RT frames build `sceneItems` (the TLAS input)
    /// in the one normal collect; the discovery frame re-collects once instead of shipping a frame
    /// on the silent shadow-map fallback. False whenever no light opts into `.rayTraced`, keeping
    /// the default raster frame on the historical skip-`sceneItems` path.
    var collectsSceneItemsForRayTracedShadows = false
    /// Depth-only raster pipeline that fills the chrome depth buffer with real scene-geometry depth in
    /// the path-tracer viewport, so editor chrome occludes against rasterized depth like the raster path.
    var forwardDepthOnlyPipeline: MTLRenderPipelineState?
    /// Alpha-tested companion to ``forwardDepthOnlyPipeline`` for masked casters.
    var forwardDepthOnlyCutoutPipeline: MTLRenderPipelineState?
    /// Live-raster attachment allocation extracted into ``RasterTargetSet``. The
    /// forwarders below keep every read/write site (`self.forwardDepthTexture`, …) unchanged; the 7
    /// allocation methods now live on `rasterTargets` and are called through it.
    private let rasterTargets: RasterTargetSet
    private var resolvedDepthTexture: MTLTexture? {
        get { rasterTargets.resolvedDepthTexture }
        set { rasterTargets.resolvedDepthTexture = newValue }
    }
    private var forwardColorTexture: MTLTexture? {
        get { rasterTargets.forwardColorTexture }
        set { rasterTargets.forwardColorTexture = newValue }
    }
    private var forwardDepthTexture: MTLTexture? {
        get { rasterTargets.forwardDepthTexture }
        set { rasterTargets.forwardDepthTexture = newValue }
    }
    private var scaledForwardColorTexture: MTLTexture? {
        get { rasterTargets.scaledForwardColorTexture }
        set { rasterTargets.scaledForwardColorTexture = newValue }
    }
    private var scaledForwardDepthTexture: MTLTexture? {
        get { rasterTargets.scaledForwardDepthTexture }
        set { rasterTargets.scaledForwardDepthTexture = newValue }
    }
    private var scaledResolvedDepthTexture: MTLTexture? {
        get { rasterTargets.scaledResolvedDepthTexture }
        set { rasterTargets.scaledResolvedDepthTexture = newValue }
    }
    private var scaledChromeDepthTexture: MTLTexture? {
        get { rasterTargets.scaledChromeDepthTexture }
        set { rasterTargets.scaledChromeDepthTexture = newValue }
    }
    private var foregroundDepthTexture: MTLTexture? {
        get { rasterTargets.foregroundDepthTexture }
        set { rasterTargets.foregroundDepthTexture = newValue }
    }
    private var hiZForwardDepthTexture: MTLTexture? {
        get { rasterTargets.hiZForwardDepthTexture }
        set { rasterTargets.hiZForwardDepthTexture = newValue }
    }
    private static let maxFramesInFlight = 3
    /// Per-frame buffer slot reserved for offscreen stills (`renderImage`). Those encode on the main
    /// actor while live frames may be executing on the GPU, and live frames encode while a still
    /// executes, so neither may write the other's slot. `stillQueue` lets one still encode only when the
    /// GPU is done with the one before it, so a single extra slot is never rewritten while in flight.
    private static let offscreenFrameSlot = maxFramesInFlight
    private static let renderViewSlotCount = 3
    private static let renderViewSlotOffset = offscreenFrameSlot + 1
    private static let rasterFrameSlotCount = renderViewSlotOffset + renderViewSlotCount
    private let renderViewSlots = MetalFramesInFlight(maxFramesInFlight: MetalRenderer.renderViewSlotCount)
    /// The frames in flight of this renderer's direct views, apart from its own live frames and stills.
    private let directViewAdmission = DirectFrameAdmission()
    /// The direct views' drivers made so far, for ``teardown()`` to retire. Their views own them.
    private var directFrameDrivers: [WeakDirectFrameDriver] = []
    /// Owns the frames-in-flight throttle, drawable-acquisition timing, and the live-frame submission
    /// policy. The offscreen path bypasses it.
    private let framePacer = MetalFramePacer(maxFramesInFlight: MetalRenderer.maxFramesInFlight)

    private(set) weak var view: MTKView?
    /// The shader library, once the core pipelines built from it are the renderer's.
    private var library: MTLLibrary?
    /// The core pipelines being built, until they are taken over.
    private var coreBuild: MetalCoreBuild?
    /// What the view-dependent pipelines are built for.
    private var configuredViewFormats: MetalViewFormats?
    // Accumulated in `Double`: `Float` accumulation
    // jitters after hours and freezes after days. Converted to `Float` at snapshot boundaries.
    private var time: Double = 0.0
    private var lastFrameTimestamp: CFTimeInterval?
    private let sceneRenderCollector: SceneRenderCollector
    private let resourceCache: MetalResourceCache
    /// Off-frame decode/upload for ``prepareResources(for:priority:)`` and deferred frame requests.
    private let resourcePreparer: MetalResourcePreparer
    private let materialBinder: MetalMaterialBinder
    let forwardPass: MetalForwardRenderPass
    private let shadowPass: MetalShadowPass
    private let pointShadowPass: MetalPointShadowPass
    private let spotShadowPass: MetalSpotShadowPass
    /// The top-down height map of ``RendererSkyOcclusionSettings``.
    private let skyOcclusionPass: MetalSkyOcclusionPass
    /// The irradiance probes of ``RendererProbeVolumeSettings``.
    private let probeVolumePass: MetalProbeVolumePass
    /// The baked lightmap of ``RendererLightmapSettings``.
    private let lightmapPass: MetalLightmapPass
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
    /// This frame's SSR reflection target for the `.screenSpaceReflections` debug view. `nil` unless
    /// SSR ran its temporally stabilized path, which is what owns a dedicated target — the direct
    /// composite blends into the scene colour and has no separate buffer to show.
    var screenSpaceReflectionDebugTexture: MTLTexture? { screenSpaceReflectionPass.reflectionTexture }
    /// Screen-space motion, in pixels, that saturates the `.velocity` debug view's red/green channels.
    /// Raw deltas are unbounded, so the view needs a display range; 16 px keeps ordinary camera pans
    /// inside the ramp while a teleport or a broken reprojection clips visibly.
    static let debugVelocityDisplayScalePixels: Float = 16
    private let velocityPass: MetalVelocityPass
    private let temporalAAPass: MetalTemporalAAPass
    private let rasterTemporalUpscaler: MetalRasterTemporalUpscaler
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
    /// One still at a time on ``offscreenFrameSlot``.
    private let stillQueue = MetalStillQueue()
    let pathTracerCoordinator: MetalPathTracerCoordinator
    private let spatialUpscaler: MetalSpatialUpscaler
    private let temporalUpscaler: MetalTemporalUpscaler
    private let temporalDenoisedUpscaler: MetalTemporalDenoisedUpscaler
    private let pathTracerPreviewDriver: MetalPathTracerPreviewDriver
    private var frameTiming = MetalFrameTiming()
    // Geometry pruning follows scene identity/content/geometry revisions and uploads. Texture pruning additionally
    // follows the current residency set, so in-place removal does not wait for a geometry edit.
    // Weak: a dead scene's reused heap address must not masquerade as "same scene".
    private weak var lastPrunedScene: Scene?
    private var lastPrunedSceneContentRevision: UInt64?
    private var lastPrunedSceneGeometryRevision: UInt64?
    private var lastPrunedTextureReferences: Set<TextureReference> = []
    /// Last live-path raster frame snapshot, reused (item stores only) on a `collect` cache hit so a
    /// static viewport skips the per-item SoA rebuild. Geometry compatibility comes from the
    /// retained collection identity; material values and texture content are checked separately.
    private var lastCapturedRasterFrameSnapshot: RenderFrameSnapshot?
    /// Live frames' material captures, reused while materials are unchanged (main actor only).
    private let rasterMaterialCaptureCache = RasterMaterialCaptureCache()
    /// Baselines for cache-effectiveness counters that passes expose cumulatively rather than
    /// per-frame (the selection-wire and IBL passes). `finalizeFrameStats` diffs the pass's running
    /// total against these to publish a per-frame recompute count on `RendererStats`, then advances
    /// the baseline. Passes that already take `stats: inout` (mesh cache, point/spot shadows) increment
    /// their per-frame field directly and are not diffed here.
    private var lastFeatureEdgeExtractionCount = 0
    private let gpuFrameTime = MetalGPUFrameTimeStore()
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
    public convenience init(configuration: RenderConfiguration = RenderConfiguration()) throws {
        try self.init(configuration: configuration, meshBufferAllocator: nil)
    }

    /// Internal allocation-failure injection; preserves the public initializer and normal allocator.
    init(configuration: RenderConfiguration = RenderConfiguration(),
         meshBufferAllocator: (@Sendable (UnsafeRawPointer, Int) -> MTLBuffer?)?) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }

        self.device = device
        self.queue = commandQueue
        self.configuration = configuration
        // Realtime raster MSAA: honor the requested `rasterSampleCount`, clamped to the nearest
        // device-supported value in {1, 2, 4}. Default `4` (universal on Apple silicon) matches the
        // historical hardcoded behavior where supported.
        self.sampleCount = Self.supportedRasterSampleCount(configuration.rasterSampleCount, device: device)
        self.rasterTargets = RasterTargetSet(
            device: device, colorPixelFormat: configuration.metalColorPixelFormat, sampleCount: self.sampleCount)
        self.rasterResolutionScaleStorage = max(0.5, min(1, configuration.rasterResolutionScale))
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
        self.objectHighlights = nil
        self.shadowSettings = configuration.shadowSettings.sanitized()
        self.sceneRenderCollector = SceneRenderCollector(maxLights: Self.maxLights)
        self.resourceCache = MetalResourceCache(device: device, meshBufferAllocator: meshBufferAllocator)
        self.resourcePreparer = MetalResourcePreparer(device: device, cache: resourceCache)
        self.graphTransientPool = MetalTransientTexturePool(device: device)
        self.renderWorker = MetalRenderWorker(maxFramesInFlight: Self.maxFramesInFlight)
        self.materialBinder = MetalMaterialBinder(resourceCache: resourceCache)
        // Disjoint live, synchronous-still and leased interactive-surface GPU reader domains.
        self.forwardPass = MetalForwardRenderPass(
            device: device,
            materialBinder: materialBinder,
            resourceCache: resourceCache,
            frameSlotCount: Self.rasterFrameSlotCount
        )
        self.shadowPass = MetalShadowPass(device: device, frameSlotCount: Self.rasterFrameSlotCount)
        // The local-light shadow budgets are init-time: the cube/spot arrays and the sticky
        // slot-assigner state are allocated at the configured size and stay fixed for the
        // renderer's lifetime (live `shadowSettings` assignments keep these budgets).
        self.pointShadowPass = MetalPointShadowPass(
            device: device,
            cubeSize: self.shadowSettings.pointShadowCubeSize,
            maxLights: self.shadowSettings.maxPointShadowLights
        )
        self.spotShadowPass = MetalSpotShadowPass(
            device: device,
            mapSize: self.shadowSettings.spotShadowMapSize,
            maxLights: self.shadowSettings.maxSpotShadowLights
        )
        self.skyOcclusionPass = MetalSkyOcclusionPass(device: device)
        self.probeVolumePass = MetalProbeVolumePass(device: device)
        self.lightmapPass = MetalLightmapPass(device: device)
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
        self.rasterTemporalUpscaler = MetalRasterTemporalUpscaler(device: device)
        self.temporalDenoisedUpscaler = MetalTemporalDenoisedUpscaler(device: device)
        self.pathTracerPreviewDriver = MetalPathTracerPreviewDriver(
            device: device,
            coordinator: self.pathTracerCoordinator,
            temporalUpscaler: self.temporalUpscaler,
            temporalDenoisedUpscaler: self.temporalDenoisedUpscaler,
            spatialUpscaler: self.spatialUpscaler,
            forwardPass: self.forwardPass
        )
        renderWorker.idleHandler = { [weak self] in self?.resumePostponedFrame() }
    }

    /// Sets the HDR/environment texture and optional source URL used for IBL cache identity.
    ///
    /// The texture may be equirectangular 2D or a `.typeCube` cubemap; the kind is auto-detected from
    /// `textureType` (see ``environmentTexture``). For an explicit, validated cube entry point use
    /// ``setEnvironmentCubemap(_:sourceURL:)``.
    public func setEnvironmentTexture(_ texture: MTLTexture?, sourceURL: URL?) {
        renderWorker.waitUntilIdleEncoding()
        environmentCoordinator.setEnvironmentTexture(texture, sourceURL: sourceURL)
    }

    /// Loads or clears an environment through the backend-neutral asset-reference contract, after
    /// draining admitted CPU encoding before invalidating the shared IBL resources.
    public func setEnvironment(_ reference: RendererEnvironmentReference?) throws {
        renderWorker.waitUntilIdleEncoding()
        try environmentCoordinator.setEnvironment(reference)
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
    /// Registration drains admitted CPU encoding and validates the fragment function before any
    /// scene material can use it. A torn-down renderer rejects registration.
    /// The material itself remains renderer-neutral data; if a shader ID is not registered, or if a
    /// non-raster render path consumes it, the renderer uses the material's fallback surface. So does a live view
    /// for the first frames that draw it, while its pipeline is built in the background; a still waits for it.
    ///
    /// - Parameter definition: Shader ID, fragment function name, and optional host metallib.
    /// - Throws: ``MetalRendererError/functionNotFound(_:)`` when the fragment function does not
    ///   exist, or ``MetalRendererError/invalidShaderMaterialDefinition(_:)`` for malformed IDs.
    public func registerShaderMaterial(_ definition: MetalShaderMaterialDefinition) throws {
        renderWorker.waitUntilIdleEncoding()
        try forwardPass.registerShaderMaterial(definition, defaultLibrary: shaderLibrary())
    }

    /// Removes a registered shader-material definition and cached pipelines for ``shaderID``.
    ///
    /// Existing ``ShaderMaterial`` instances with this ID keep drawing through their fallback surface
    /// until another definition is registered. Drains admitted CPU encoding before changing pipelines.
    public func unregisterShaderMaterial(shaderID: String) {
        renderWorker.waitUntilIdleEncoding()
        forwardPass.unregisterShaderMaterial(shaderID: shaderID)
    }

    /// Attaches the renderer to an `MTKView` and configures view-dependent pipelines after draining
    /// admitted CPU encoding. Throws `rendererTornDown` after terminal teardown.
    /// Live raster presentation honors synchronized exact lower-divisor view frame rates with a
    /// minimum display duration. The drawable-pool size remains host-owned: three buffers can add
    /// queue latency; hosts choosing two must validate throughput on their target hardware.
    public func attachTo(view: MTKView) throws {
        guard !isTornDown else { throw MetalRendererError.rendererTornDown }
        renderWorker.waitUntilIdleEncoding()
        self.view = view

        configure(view: view)
        // `prepare` is building the pipelines: it finishes the attachment when they are there.
        if let coreBuild, !coreBuild.pipelines.isFinished { return }

        try configureViewPipelines(for: view, library: loadCoreResourcesIfNeeded())
    }

    /// Builds the renderer's pipelines in the background and returns once it can draw. The main actor is
    /// held only to start and to take the result over.
    ///
    /// A host calls this ahead of its first scene. Meanwhile the renderer can be attached to a view and its
    /// frames are skipped (``SceneView`` draws one once it is ready); whatever needs the pipelines at once, such
    /// as a still, waits for them. Building compiles for a second or more on a cold Metal cache (an
    /// app's first launch, or its first after an update changed the engine's shaders).
    ///
    /// - Parameter forView: also builds the pipelines a view draws with, at the current ``rasterSampleCount``.
    public func prepare(forView: Bool = false) async throws {
        guard library == nil else { return }

        let build = try coreBuild ?? startCoreBuild(forView: forView)
        await build.pipelines.wait()
        try adoptCoreBuild(build)
    }

    /// Whether the renderer has its pipelines: until then ``prepare(forView:)`` is building them, or the
    /// first thing that needs them will.
    public var isPrepared: Bool { library != nil }

    /// Builds the view-independent GPU resources needed by both the live view path and the offscreen
    /// still render, now, unless they are built. Idempotent: safe to call from `attachTo` and from
    /// `renderImage` without an attached view.
    @discardableResult
    private func loadCoreResourcesIfNeeded() throws -> MTLLibrary {
        guard !isTornDown else { throw MetalRendererError.rendererTornDown }
        if let library {
            return library
        }

        let build = try coreBuild ?? startCoreBuild(forView: false)
        build.pipelines.finishNow()
        try adoptCoreBuild(build)
        return build.library
    }

    /// The engine's shader library, before the core pipelines are there too.
    private func shaderLibrary() throws -> MTLLibrary {
        if let library = library ?? coreBuild?.library { return library }
        return try device.makeDefaultLibrary(bundle: .module)
    }

    private func startCoreBuild(forView: Bool) throws -> MetalCoreBuild {
        guard !isTornDown else { throw MetalRendererError.rendererTornDown }

        let library = try device.makeDefaultLibrary(bundle: .module)
        let viewFormats = forView
            ? MetalViewFormats(colorPixelFormat: configuration.metalColorPixelFormat,
                               depthStencilPixelFormat: .depth32Float, sampleCount: sampleCount)
            : nil
        let products = MetalCoreBuild.Products()
        let build = MetalCoreBuild(
            library: library, viewFormats: viewFormats, products: products,
            pipelines: MetalPipelineBuild(steps: coreSteps(library: library, viewFormats: viewFormats, products: products),
                                          lastStep: forwardStep(library: library, viewFormats: viewFormats)))
        coreBuild = build
        build.pipelines.start(qos: .userInitiated)
        return build
    }

    /// The core pipelines but the forward pass's own, the first frame's first. Each step works on a pass of
    /// its own, which nothing else touches until the build is taken over.
    private func coreSteps(library: MTLLibrary, viewFormats: MetalViewFormats?,
                           products: MetalCoreBuild.Products) -> [MetalPipelineBuild.Step] {
        let device = device
        let colorFormat = configuration.metalColorPixelFormat
        let (shadow, pointShadow, spotShadow) = (shadowPass, pointShadowPass, spotShadowPass)
        let (post, sky, probes, particles) = (rasterPostProcessPass, skyOcclusionPass, probeVolumePass, particlePass)
        let lightmap = lightmapPass
        let (reflections, velocity, temporalAA, gi) = (screenSpaceReflectionPass, velocityPass, temporalAAPass, ssgiPass)
        let (hiZPyramid, hiZVisibility) = (hiZPyramidPass, hiZVisibilityPass)
        nonisolated(unsafe) let previewDriver = pathTracerPreviewDriver

        // The forward pipelines compile side by side here; the forward pass then makes its own from
        // Metal's cache (`forwardStep`).
        var steps = MetalPipelinePrewarm.forwardBuilds(device: device, library: library, colorPixelFormat: colorFormat,
                                                       viewSampleCount: viewFormats?.sampleCount ?? 1)
            .map { build in { _ = try build() } as MetalPipelineBuild.Step }
        steps += [
            { try shadow.configure(library: library) },
            { try post.configure(library: library, colorPixelFormat: colorFormat) },
            { try sky.configure(library: library) },
            { products.forwardDepthOnlyPipeline = try MetalPipelineFactory.makeForwardDepthOnlyPipelineState(
                device: device, library: library) },
            { products.forwardDepthOnlyCutoutPipeline = try MetalPipelineFactory.makeForwardDepthOnlyCutoutPipelineState(
                device: device, library: library) },
            { try velocity.configure(library: library) },
            { try temporalAA.configure(library: library) },
            { try gi.configure(library: library) },
            { products.ambientOcclusionPass = try MetalAmbientOcclusionPass(device: device, library: library) },
            { try probes.configure(library: library) },
            { try lightmap.configure(library: library) },
            { try pointShadow.configure(library: library) },
            { try spotShadow.configure(library: library) },
            { products.iblPipelines = try MetalEnvironmentIBLPass.Pipelines(device: device, library: library) },
            { products.atmospherePipelines = try MetalAtmosphereLUTPass.Pipelines(device: device, library: library) },
            { particles.configure(library: library) },
            { products.downsamplePipeline = try MetalPipelineFactory.makeDownsamplePipelineState(
                device: device, library: library, colorPixelFormat: colorFormat) },
            { products.reducedResolutionCompositePass = try MetalReducedResolutionCompositePass(
                device: device, library: library, colorPixelFormat: .rgba16Float) },
            { products.volumetricPass = try MetalVolumetricPass(device: device, library: library) },
            { try reflections.configure(library: library, sceneColorPixelFormat: colorFormat) },
            { try hiZPyramid.configure(library: library) },
            { try hiZVisibility.configure(library: library) },
            { try previewDriver.configureDisplay(library: library, colorPixelFormat: colorFormat) },
        ]
        // Ray-traced shadows require hardware ray tracing; skip the pass entirely on unsupported devices so
        // the feature silently falls back to shadow maps.
        if device.supportsRaytracing {
            steps.append { products.rtShadowPass = try MetalRTShadowPass(device: device, library: library) }
        }
        if let viewFormats {
            let (outline, wire, overlay) = (selectionOutlinePass, selectionWirePass, viewportOverlayPass)
            steps += [
                { try outline.configure(library: library, formats: viewFormats) },
                { try wire.configure(library: library, formats: viewFormats) },
                { try overlay.configure(library: library, formats: viewFormats) },
            ]
        }
        return steps
    }

    /// The forward pass's own pipelines, once the steps before have compiled them.
    private func forwardStep(library: MTLLibrary, viewFormats: MetalViewFormats?) -> MetalPipelineBuild.Step {
        let forward = forwardPass
        let colorFormat = configuration.metalColorPixelFormat
        return {
            try forward.configureCore(library: library, colorPixelFormat: colorFormat)
            if let viewFormats {
                try forward.configureView(library: library, formats: viewFormats)
            }
        }
    }

    /// Takes over what `build` made, once; with a view attached meanwhile, makes what it still needs.
    private func adoptCoreBuild(_ build: MetalCoreBuild) throws {
        guard !isTornDown else { throw MetalRendererError.rendererTornDown }
        guard library == nil else { return }
        if let error = build.pipelines.error {
            coreBuild = nil
            throw error
        }

        let products = build.products
        downsamplePipeline = products.downsamplePipeline
        reducedResolutionCompositePass = products.reducedResolutionCompositePass
        volumetricPass = products.volumetricPass
        ambientOcclusionPass = products.ambientOcclusionPass
        rtShadowPass = products.rtShadowPass
        forwardDepthOnlyPipeline = products.forwardDepthOnlyPipeline
        forwardDepthOnlyCutoutPipeline = products.forwardDepthOnlyCutoutPipeline
        if let ibl = products.iblPipelines, let atmosphere = products.atmospherePipelines {
            environmentCoordinator.adopt(ibl: ibl, atmosphere: atmosphere)
        }
        try pathTracerCoordinator.configure(library: build.library)
        shadowPass.updateMapSize(shadowSettings.mapSize, cascadeCount: shadowSettings.cascadeCount)
        configuredViewFormats = build.viewFormats
        library = build.library
        coreBuild = nil

        if let view {
            try configureViewPipelines(for: view, library: build.library)
        }
    }

    /// The pipelines that depend on the view's formats, unless they are built for them already.
    private func configureViewPipelines(for view: MTKView, library: MTLLibrary) throws {
        let formats = MetalViewFormats(colorPixelFormat: view.colorPixelFormat,
                                       depthStencilPixelFormat: view.depthStencilPixelFormat, sampleCount: sampleCount)
        if configuredViewFormats != formats {
            try forwardPass.configureView(library: library, formats: formats)
            try selectionOutlinePass.configure(library: library, formats: formats)
            try selectionWirePass.configure(library: library, formats: formats)
            try viewportOverlayPass.configure(library: library, formats: formats)
            configuredViewFormats = formats
        }
        selectionOutlinePass.updateDrawableSize(to: view.drawableSize)
    }

    private func configure(view: MTKView) {
        view.device = device
        view.colorPixelFormat = configuration.metalColorPixelFormat
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = sampleCount
        view.clearColor = configuration.metalClearColor
    }

    /// Applies a runtime change to the realtime-raster MSAA sample count: clamps `requested` to the
    /// nearest device-supported value in `{1, 2, 4}`, then (if it actually changed) does a resize-style
    /// reconfigure — rebuilds the forward pass's sample-count-dependent pipelines, updates the attached
    /// view's `sampleCount`, and re-allocates the resolved single-sample depth target. No-op when the
    /// clamped value matches the active one or the core library is not configured yet (the pending value
    /// is picked up by `attachTo`). Backs ``rasterSampleCount``.
    private func setRasterSampleCount(_ requested: Int) {
        let clamped = Self.supportedRasterSampleCount(requested, device: device)
        guard !isTornDown, clamped != sampleCount else { return }

        // A live async frame has already frozen its attachments/sample count, but several forward
        // sub-passes (sky, transparent, grid, light visual) resolve pipeline state from the shared
        // store while encoding on `MetalRenderWorker`. Reconfiguring that store here without a
        // boundary can therefore bind a newly-built N× pipeline into the previous frame's M×
        // encoder. Drain only the worker's CPU encoding queue before replacing the generation; the
        // GPU command buffer retains every old resource it references, so no GPU wait is required.
        renderWorker.waitUntilIdleEncoding()

        sampleCount = clamped
        rasterTargets.sampleCount = clamped
        // Rebuild the forward pass's MSAA-dependent pipelines against the new sample count. Requires the
        // library + an attached view; if either is missing, `attachTo` applies the current sampleCount.
        if let library, let view {
            view.sampleCount = clamped
            try? configureViewPipelines(for: view, library: library)
            // Resolved depth is only allocated under MSAA; re-allocate at the current drawable size so
            // the post-resolve passes have a matching single-sample depth (or drop it at 1×).
            resolvedDepthTexture = nil
            rasterTargets.updateResolvedDepthTexture(to: view.drawableSize)
            hiZForwardDepthTexture = nil
            // The native forward attachments are sample-count-dependent; drop them so the next frame
            // re-allocates against the new sample count.
            forwardColorTexture = nil
            forwardDepthTexture = nil
        }
    }

    /// Notifies the renderer that the drawable size changed. Drains admitted CPU encoding before
    /// replacing attachments; prior GPU readers retain their resources. Ignored after teardown.
    public func updateDrawableSize(to size: CGSize) {
        guard !isTornDown else { return }
        renderWorker.waitUntilIdleEncoding()
        selectionOutlinePass.updateDrawableSize(to: size)
        rasterTargets.updateResolvedDepthTexture(to: size)
        rasterTargets.updateForegroundDepthTexture(to: size)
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
        guard !isTornDown else { return }
        presentationHandler = nil
        lightTilingHandler = nil
        statisticsHandler = nil
        dropPostponedFrame(.skipped)
        // Before the meshes go. Nothing here waits for the views' render threads or the GPU.
        directFrameDrivers.forEach { $0.driver?.retire() }
        directFrameDrivers = []
        resourcePreparer.cancelAll()
        clearResourceCache()
        isTornDown = true
        pathTracerCoordinator.teardown()
        view = nil
    }

    /// Prepares `request`'s textures and meshes off the frame path.
    ///
    /// Each texture decodes as a separate item on bounded background work (at most half the cores,
    /// four at most) into CPU-visible staging storage, with the same decode, sRGB handling and mip
    /// chain as a frame-path load; meshes copy into staging buffers. One blit command buffer on a
    /// dedicated queue then copies everything into private storage, and its completion publishes to the
    /// resource cache and finishes the ticket. Resources already resident are pinned, not reloaded.
    ///
    /// Publication is ABA-safe (newest-request identities): a cancelled ticket, a ticket superseded
    /// by a newer request for the same resource, or one in flight across ``clearResourceCache()``
    /// never writes the cache, even when its upload completes later. Prepared resources stay resident
    /// until a frame references all of them or the ticket is cancelled; cancel tickets for content you
    /// detach or abandon.
    ///
    /// - Performance: Returns immediately. The main actor only walks the request; no I/O, decode or
    ///   upload happens on it or on the frame path.
    public func prepareResources(for request: ResourcePreparationRequest,
                                 priority: ResourcePreparationPriority) -> ResourcePreparationTicket {
        resourcePreparer.prepare(request, priority: priority)
    }

    /// What a frame does with a static texture or mesh that is not in the resource cache. Default
    /// ``UnpreparedResourcePolicy/loadSynchronously``: the frame loads it (today's behavior, every
    /// frame-path counter unchanged). ``UnpreparedResourcePolicy/deferWithPlaceholder`` starts
    /// off-frame preparation instead, binds the material placeholder for the texture and skips the
    /// mesh in every raster pass until it is published. Takes effect from the next encoded frame.
    public var unpreparedResourcePolicy: UnpreparedResourcePolicy {
        get { resourceCache.unpreparedResourcePolicy }
        set { resourceCache.unpreparedResourcePolicy = newValue }
    }

    /// Test seam: runs preparation decode on `executor` (for example a manual one advanced per tick).
    func setResourcePreparationExecutor(_ executor: any ResourcePreparationExecutor) {
        resourcePreparer.setExecutor(executor)
    }

    /// Test seam: holds every preparation upload on the GPU until `event` reaches `value`.
    func setResourcePreparationUploadGate(_ event: MTLSharedEvent?, value: UInt64 = 1) {
        resourcePreparer.setUploadGate(event, value: value)
    }

    /// Test seam: waits until no preparation (host ticket or deferred frame request) has background or
    /// GPU work outstanding. Pair with a manual executor that the caller drains first.
    func waitForResourcePreparationIdle() async {
        await resourcePreparer.waitUntilIdle()
    }

    /// Diagnostics for tests: preparation pins, pending publications and live jobs.
    var resourcePreparationDiagnostics: (pins: Int, pendingTextures: Int, pendingMeshes: Int, liveJobs: Int) {
        let counts = resourceCache.preparationStateCounts
        return (counts.pins, counts.pendingTextures, counts.pendingMeshes, resourcePreparer.liveJobCount)
    }

    /// Diagnostics for tests: whether `reference` is resident in the texture cache.
    func isTextureResident(_ reference: TextureReference) -> Bool {
        resourceCache.hasCachedTexture(reference)
    }

    /// Diagnostics for tests: whether the mesh generation `key` is resident in the mesh cache.
    func isMeshResident(_ key: RenderMeshResourceKey) -> Bool {
        resourceCache.hasValidBuffers(for: key)
    }

    /// Diagnostics for tests: the resident texture for `reference`, if any.
    func residentTexture(_ reference: TextureReference) -> MTLTexture? {
        resourceCache.cachedTexture(reference)
    }

    /// Diagnostics for tests: how many threads still have dynamic textures prepared for a frame
    /// (``MetalResourceCache/preparedDynamicTextureScopeCount``).
    var preparedDynamicTextureScopeCount: Int {
        resourceCache.preparedDynamicTextureScopeCount
    }

    /// Diagnostics for tests: cached static/dynamic texture entries and mesh generations.
    var resourceCacheEntryCounts: (textures: Int, meshGenerations: Int) {
        (resourceCache.textureResourceCacheCount, resourceCache.meshBufferCacheCount)
    }

    /// Clears cached GPU resources and resets transient render state after admitted CPU encoding
    /// finishes. Earlier callbacks still complete but cannot republish/prune the reset state. This
    /// is not a GPU drain: submitted commands keep their retained resources until completion.
    public func clearResourceCache() {
        dropPostponedFrame(.coalesced)
        renderWorker.waitUntilIdleEncoding()
        // Supersedes every pending preparation (late completions cannot refill the cleared cache) and
        // drops the pins of prepared tickets.
        resourceEpoch = UUID()
        resourceCache.clear()
        pathTracerCoordinator.reset()
        spatialUpscaler.reset()
        temporalUpscaler.reset()
        rasterTemporalUpscaler.reset()
        temporalDenoisedUpscaler.reset()
        pathTracerPreviewDriver.resetPresentationResources()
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
        stats.gpuCompletionPending = false
        pathTracerConvergenceStartedAt = nil
    }

    /// Prunes geometry caches on structural changes/uploads, and texture caches when their current
    /// residency set changes. In-place removal of a material texture needs no geometry revision or
    /// replacement upload. Stored identities never retain a frame's pinned pixel bytes.
    private func pruneRendererCachesIfNeeded(
        scene: Scene,
        submission: SceneRenderSubmission,
        stats: inout RendererStats
    ) {
        let contentRevision = scene.revisions.contentRevision
        // Off-frame preparation published, was cancelled, or finished a pinned ticket since the last
        // prune: this frame prunes even if the scene did not change, and finished pins whose resources
        // this submission references all hand their ownership to the scene first.
        let preparationRequestsPrune = resourceCache.consumePreparationPruneRequest()
        resourceCache.handOffPreparationPins(activeTextureReferences: submission.activeTextureReferences,
                                             activeMeshIDs: submission.activeMeshIDs,
                                             activeMeshGenerations: submission.activeMeshResourceKeys)
        resourceCache.drainOffFramePublicationCounters(into: &stats)
        let geometryMayBeStale = stats.meshUploadCount > 0
            || preparationRequestsPrune
            || lastPrunedScene !== scene
            || lastPrunedSceneContentRevision != contentRevision
            || lastPrunedSceneGeometryRevision != scene.revisions.geometryRevision
        if geometryMayBeStale {
            resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs,
                                             generations: submission.activeMeshResourceKeys)
            selectionWirePass.pruneBufferCache(retaining: submission.activeMeshIDs,
                                               generations: submission.activeMeshResourceKeys)
        }
        if geometryMayBeStale || stats.textureUploadCount > 0
            || lastPrunedTextureReferences != submission.activeTextureReferences {
            resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &stats)
            lastPrunedTextureReferences = Set(submission.activeTextureReferences.map(\.unpinnedIdentity))
        }
        lastPrunedScene = scene
        lastPrunedSceneContentRevision = contentRevision
        lastPrunedSceneGeometryRevision = scene.revisions.geometryRevision
    }

    /// Publishes the render-index work of the collect that produced `submission`. The cached
    /// submission retains the diagnostics from the frame that produced it; a cache hit performs no
    /// index work, so publishing those retained counters would make a static frame look like it
    /// rebuilt/refit the index and would poison the perf gate. Shared by the live and offscreen paths.
    private func recordIndexCounters(of submission: SceneRenderSubmission, into stats: inout RendererStats) {
        let didIndexWork = !sceneRenderCollector.lastCollectWasCacheHit
        stats.indexEntriesUpdatedCount = didIndexWork ? submission.indexEntriesUpdated : 0
        stats.indexRebuildCount = didIndexWork ? submission.indexRebuildCount : 0
        stats.indexRefitCount = didIndexWork ? submission.indexRefitCount : 0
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
        frameStats.passTimingsMilliseconds = [] // Encoder-boundary attribution is currently unavailable.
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
        frameStats.cpuEncodeTimeSeconds = MetalFrameTiming.cpuEncodeTime(
            frameTime: frameStats.cpuFrameTimeSeconds,
            mainDrawableWait: frameStats.cpuDrawableWaitTimeSeconds,
            frameThrottleWait: frameStats.cpuFrameThrottleTimeSeconds,
            mainPreparation: frameStats.cpuMainPreparationTimeSeconds,
            mainCompletion: frameStats.cpuMainCompletionTimeSeconds,
            workerEncode: frameStats.cpuWorkerEncodeTimeSeconds
        )
        frameStats.cpuActiveFrameTimeSeconds = max(
            0,
            frameStats.cpuMainPreparationTimeSeconds
                + frameStats.cpuMainCompletionTimeSeconds
                + frameStats.cpuWorkerEncodeTimeSeconds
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

    /// The environment cube the path tracer shows and gathers behind a procedural-sky or cubemap background:
    /// the one the raster sky samples, at the same intensity.
    private var pathTracerEnvironmentCube: MetalPathTracerPass.EnvironmentCube? {
        guard let texture = environmentCoordinator.environmentTexture, texture.textureType == .typeCube else {
            return nil
        }
        return MetalPathTracerPass.EnvironmentCube(texture: texture, intensity: environmentCoordinator.intensity)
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
    private func prepareAtmosphereLUTIfNeeded(
        cameraPosition: Vector3,
        lights: [RenderLight],
        sceneEnvironment: SceneEnvironment
    ) {
        let authoredSunDirection: Vector3
        switch sceneEnvironment.background {
        case .proceduralSky(let sky):
            authoredSunDirection = sky.sunDirection.length() > 1e-6
                ? sky.sunDirection.normalized() : Vector3(0, 1, 0)
        case .cubemap:
            authoredSunDirection = ProceduralSky().sunDirection.normalized()
        case .rendererDefault, .color:
            authoredSunDirection = Vector3(0, 1, 0)
        }
        // Match MetalSkyRenderer: a directional light overrides the authored procedural Sun; when
        // there is no light, the view LUT must use the same authored direction as the inline path.
        let sunDirection = lights.first(where: { $0.type == .directional })
            .map { (-$0.direction).normalized() } ?? authoredSunDirection
        environmentCoordinator.prepareAtmosphereLUTIfNeeded(
            settings: atmosphere,
            cameraPosition: cameraPosition,
            sunDirection: sunDirection,
            commandQueue: queue)
    }

    func forwardEnvironmentBindings() -> MetalForwardRenderPass.EnvironmentBindings {
        environmentCoordinator.forwardEnvironmentBindings()
    }

    func forwardRenderOptions() -> MetalForwardRenderPass.RenderOptions {
        RasterPassBundle.forwardRenderOptions(from: forwardRenderSettingsSnapshot())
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
        settings.objectHighlights = objectHighlights
        settings.usesInstancedMeshDrawing = usesInstancedMeshDrawing
        settings.probeVolume = probeVolumeStorage
        settings.lightmap = lightmapStorage
        settings.surfaceChannelView = surfaceChannelView
        return settings
    }

    /// Whether `texture` is a drawable of a view whose size in pixels is `size`. The view drops the fraction of a size
    /// a host gave it, so less than a pixel apart is the same size.
    private nonisolated static func isTexture(_ texture: MTLTexture, ofDrawableSize size: CGSize) -> Bool {
        abs(CGFloat(texture.width) - size.width) < 1 && abs(CGFloat(texture.height) - size.height) < 1
    }

    private func forwardRenderTargetSnapshot(drawableSize: CGSize) -> RenderFrameTargetSnapshot {
        RenderFrameTargetSnapshot(
            width: max(1, Int(drawableSize.width.rounded())),
            height: max(1, Int(drawableSize.height.rounded())),
            sampleCount: sampleCount,
            colorFormat: configuration.colorFormat,
            depthStencilFormat: .depth32Float
        )
    }

    /// Encodes and submits one live frame synchronously on the CPU, without waiting for GPU
    /// completion. Uses the active camera; inspect `stats.gpuCompletionPending` for pending execution.
    public func render(scene: Scene) {
        render(scene: scene, cameraOverride: nil)
    }

    /// Encodes and submits one live frame synchronously on the CPU with an optional camera override.
    /// GPU completion remains asynchronous; use the completion overload for its validated outcome.
    public func render(scene: Scene, cameraOverride: Node?) {
        renderFrame(scene: scene, cameraOverride: cameraOverride, allowsAsyncWorkerSubmission: false) { _ in }
    }

    /// Calls completion exactly once on MainActor after CPU bookkeeping and every submitted frame
    /// command completes. Presentation requires successful GPU execution; skips and failures never
    /// report `.presented`. A reset/teardown invalidates old publication and returns `.skipped`.
    /// No live GPU wait blocks MainActor; `stats` may describe a newer pending submission.
    public func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping (RenderFrameOutcome) -> Void) {
        renderFrame(scene: scene, cameraOverride: cameraOverride, allowsAsyncWorkerSubmission: true, completion: completion)
    }

    // MARK: - Render-graph inspection capture (read-only diagnostics)

    /// One-shot latch: capture the next compiled frame graph's inspection snapshot.
    private var wantsRenderGraphInspectionCapture = false
    /// The most recently captured inspection snapshot, cleared on read.
    private var capturedRenderGraphInspection: RenderGraphInspectionSnapshot?

    /// Arms a one-shot read-only capture of the next compiled frame graph, for `atomic graph render`
    /// style diagnostics. Render one frame (e.g. via ``renderAccumulatedImage(scene:camera:size:frames:)``),
    /// then read the result with ``takeRenderGraphInspection()``. The capture is built after
    /// `RenderGraph.compile()` and before execution, is side-effect free, and adds no cost when unarmed.
    public func armRenderGraphInspectionCapture() {
        wantsRenderGraphInspectionCapture = true
        capturedRenderGraphInspection = nil
    }

    /// Returns and clears the most recently captured render-graph inspection snapshot, or `nil` if no
    /// armed capture has produced one.
    public func takeRenderGraphInspection() -> RenderGraphInspectionSnapshot? {
        let snapshot = capturedRenderGraphInspection
        capturedRenderGraphInspection = nil
        return snapshot
    }

    /// Collection and, for raster frames, the worker-safe snapshot of one live frame: everything a
    /// frame reads from the scene, taken without touching pass state, so it can be taken while the
    /// previous frame still encodes.
    private struct LiveFrameCapture {
        let scene: ObjectIdentifier
        let cameraNode: Node
        let cameraWorldMatrix: Matrix4x4
        let renderMode: RendererMode
        let revisions: [UInt64]
        let settings: RenderFrameSettingsSnapshot
        let target: RenderFrameTargetSnapshot
        let submission: SceneRenderSubmission
        /// `nil` for path-traced frames, which draw from the submission.
        let snapshot: RenderFrameSnapshot?
        let captureStart: CFTimeInterval
        let collectSeconds: CFTimeInterval
        /// Set when collection rebuilt its items (not a cache hit).
        let collectItemsSeconds: CFTimeInterval?
        let collectSortSeconds: CFTimeInterval?
        let snapshotSeconds: CFTimeInterval
    }

    private static func revisions(of scene: Scene) -> [UInt64] {
        [scene.revisions.contentRevision, scene.revisions.geometryRevision,
         scene.revisions.renderTransformRevision, scene.revisions.renderSettingsRevision]
    }

    /// Advances shader time to `captureStart`, collects `scene` and, for a raster frame, captures its
    /// snapshot. Reads the scene, the collector, the material capture cache and value settings only.
    private func captureLiveFrame(
        scene: Scene,
        cameraNode: Node,
        camera: CameraComponent,
        captureStart: CFTimeInterval
    ) -> LiveFrameCapture {
        // Advance shader time by real elapsed time so it is frame-rate independent.
        if let lastFrameTimestamp {
            time += min(max(captureStart - lastFrameTimestamp, 0), 0.1)
        }
        lastFrameTimestamp = captureStart

        sceneRenderCollector.cullsLightsOutsideFrustum = cullsLightsOutsideFrustum
        sceneRenderCollector.useSpatialIndex = useSpatialIndex
        sceneRenderCollector.incrementalIndexUpdatesEnabled = incrementalIndexUpdatesEnabled
        // Only the path-tracer path consumes `sceneItems` — plus the hybrid RT-on-raster consumers
        // (SSR ray-traced miss fallback, ray-traced shadows), whose shared acceleration structures
        // build from the full pre-cull set. The realtime raster draw path itself reads
        // `renderItems`, so skip building the full set otherwise (big per-frame ARC saving).
        let ssrRayTracedFallbackActive = screenSpaceReflection.isEnabled
            && screenSpaceReflection.isRayTracedFallbackEnabled
            && pathTracerCoordinator.supportsHardwareRayTracing
        sceneRenderCollector.collectsSceneItems = renderMode == .pathTracer
            || ssrRayTracedFallbackActive
            || collectsSceneItemsForRayTracedShadows
            || probeVolumeTraceActive
            || lightmapTraceActive
        let collectStart = CACurrentMediaTime()
        var submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        applyShadowTechniqueOverride(to: &submission)
        let collectSeconds = CACurrentMediaTime() - collectStart
        let rebuilt = !sceneRenderCollector.lastCollectWasCacheHit
        let collectItemsSeconds = rebuilt ? submission.collectItemsSeconds : nil
        let collectSortSeconds = rebuilt ? submission.collectSortSeconds : nil
        // Ray-traced shadows also need `sceneItems` (TLAS input), but unlike the SSR fallback the
        // decision depends on the *light set*, which is only known after collection: the frame that
        // first discovers a `.rayTraced` caster re-collects once, and the sticky flag keeps
        // steady-state RT frames single-collect. No `.rayTraced` caster keeps the historical
        // skip-`sceneItems` path byte-identical.
        var wantsRayTracedShadows = false
        if renderMode != .pathTracer {
            // Cheap pre-gate before the plan (which allocates its layer arrays): a light set with
            // no `.rayTraced` caster can never produce an active plan, so the default frame stays
            // allocation-free here.
            wantsRayTracedShadows = (tracesSkyOnSurfaces || submission.lights.contains(
                where: { $0.castsShadows && $0.shadowTechnique == .rayTraced }
            )) && planRayTracedShadows(lights: submission.lights, settings: shadowSettings).isActive
            if wantsRayTracedShadows && !sceneRenderCollector.collectsSceneItems {
                sceneRenderCollector.collectsSceneItems = true
                submission = sceneRenderCollector.collect(scene: scene, camera: camera)
                applyShadowTechniqueOverride(to: &submission)
            }
            collectsSceneItemsForRayTracedShadows = wantsRayTracedShadows
        }

        let drawableSize = accumulatedStillTarget
            .map { CGSize(width: $0.width, height: $0.height) }
            ?? view?.drawableSize ?? .zero
        let settings = forwardRenderSettingsSnapshot()
        let target = forwardRenderTargetSnapshot(drawableSize: drawableSize)
        var snapshot: RenderFrameSnapshot?
        let snapshotStart = CACurrentMediaTime()
        if renderMode != .pathTracer {
            snapshot = captureRasterFrameSnapshot(
                submission: submission, camera: camera, settings: settings, target: target,
                capturesRayTracedSnapshot: ssrRayTracedFallbackActive || wantsRayTracedShadows
                    || probeVolumeTraceActive || lightmapTraceActive)
        }
        return LiveFrameCapture(
            scene: ObjectIdentifier(scene), cameraNode: cameraNode, cameraWorldMatrix: cameraNode.worldMatrix,
            renderMode: renderMode, revisions: Self.revisions(of: scene), settings: settings, target: target,
            submission: submission, snapshot: snapshot, captureStart: captureStart,
            collectSeconds: collectSeconds, collectItemsSeconds: collectItemsSeconds,
            collectSortSeconds: collectSortSeconds,
            snapshotSeconds: snapshot == nil ? 0 : CACurrentMediaTime() - snapshotStart)
    }

    /// Whether a capture taken ahead of admission still describes the frame: same scene, camera and
    /// mode, no scene revision or renderer setting changed, and the same target. Only the previous
    /// frame's completion ran in between, so this guards against a completion handler editing state.
    /// The raster frame's snapshot of `submission`. A collector hit is only a reuse candidate: snapshot capture
    /// verifies that its geometry identity matches the previous live frame, compares material values/revisions, and
    /// refreshes lights, particles and RT scalars even while geometry stores stay shared.
    private func captureRasterFrameSnapshot(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        settings: RenderFrameSettingsSnapshot,
        target: RenderFrameTargetSnapshot,
        capturesRayTracedSnapshot: Bool
    ) -> RenderFrameSnapshot {
        let snapshot: RenderFrameSnapshot
        if sceneRenderCollector.lastCollectWasCacheHit,
           let previous = lastCapturedRasterFrameSnapshot,
           capturesRayTracedSnapshot == (previous.rayTracedSceneSnapshot != nil) {
            snapshot = RenderFrameSnapshot(
                reusingItemStoresFrom: previous, submission: submission, camera: camera,
                settings: settings, target: target, time: Float(time),
                materialCache: rasterMaterialCaptureCache)
        } else {
            snapshot = RenderFrameSnapshot(
                submission: submission, camera: camera, settings: settings, target: target,
                time: Float(time), capturesRayTracedSceneSnapshot: capturesRayTracedSnapshot,
                materialCache: rasterMaterialCaptureCache)
        }
        lastCapturedRasterFrameSnapshot = snapshot
        return snapshot
    }

    private func liveFrameCaptureIsCurrent(_ capture: LiveFrameCapture, scene: Scene, cameraNode: Node) -> Bool {
        let drawableSize = accumulatedStillTarget
            .map { CGSize(width: $0.width, height: $0.height) }
            ?? view?.drawableSize ?? .zero
        return capture.scene == ObjectIdentifier(scene)
            && capture.cameraNode === cameraNode
            && capture.cameraWorldMatrix.simdMatrix == cameraNode.worldMatrix.simdMatrix
            && capture.renderMode == renderMode
            && capture.revisions == Self.revisions(of: scene)
            && capture.settings == forwardRenderSettingsSnapshot()
            && capture.target == forwardRenderTargetSnapshot(drawableSize: drawableSize)
    }

    /// Puts a frame off where starting it would hold the main thread; false where it can start now.
    private func postponeIfBusy(scene: Scene, cameraOverride: Node?,
                                completion: @MainActor @escaping (RenderFrameOutcome) -> Void) -> Bool {
        if postponedFrame != nil {
            // The waiting frame shows what this one would: its capture is taken again where the scene went on.
            postponedFrame?.scene = scene
            postponedFrame?.cameraOverride = cameraOverride
            completion(.coalesced)
            return true
        }
        let isEncoding = renderWorker.hasAsyncFrameInFlight
        guard isEncoding || !framePacer.hasFreeSlot else { return false }

        var capture: LiveFrameCapture?
        let now = CACurrentMediaTime()
        if isEncoding, sceneKeepsWhilePostponed, framePacer.hasFreeSlot, library != nil, forwardPass.isReady,
           let cameraNode = cameraOverride ?? scene.activeCamera,
           let camera = cameraNode.getComponent(CameraComponent.self) {
            capture = captureLiveFrame(scene: scene, cameraNode: cameraNode, camera: camera, captureStart: now)
        }
        postponedFrame = PostponedFrame(scene: scene, cameraOverride: cameraOverride, capture: capture,
                                        view: PostponedView(scene: scene, cameraOverride: cameraOverride),
                                        postponedAt: CACurrentMediaTime(), completion: completion)
        if !isEncoding { resumePostponedFrame() }
        return true
    }

    /// Starts the postponed frame if nothing holds it any more; else it is tried again once that is over.
    private func resumePostponedFrame() {
        guard let frame = postponedFrame, !renderWorker.hasAsyncFrameInFlight else { return }
        guard framePacer.hasFreeSlot else {
            framePacer.whenSlotIsFree { [weak self] in self?.resumePostponedFrame() }
            return
        }

        postponedFrame = nil
        sceneKeepsWhilePostponed = frame.view == PostponedView(scene: frame.scene, cameraOverride: frame.cameraOverride)
        renderFrame(scene: frame.scene, cameraOverride: frame.cameraOverride, allowsAsyncWorkerSubmission: true,
                    postponed: frame, completion: frame.completion)
    }

    /// Gives a waiting frame up, for a renderer whose resources or host are going.
    private func dropPostponedFrame(_ outcome: RenderFrameOutcome) {
        guard let frame = postponedFrame else { return }

        postponedFrame = nil
        frame.completion(outcome)
    }

    private func renderFrame(
        scene: Scene,
        cameraOverride: Node?,
        allowsAsyncWorkerSubmission: Bool,
        isAccumulatedStillFrame: Bool = false,
        postponed: PostponedFrame? = nil,
        completion: @MainActor @escaping (RenderFrameOutcome) -> Void
    ) {
        guard !isTornDown, accumulatedStillTarget == nil || isAccumulatedStillFrame else {
            completion(.skipped); return
        }
        let usesAsyncWorkerSubmission = allowsAsyncWorkerSubmission && usesAsyncRenderWorker
        if !usesAsyncWorkerSubmission && renderWorker.hasAsyncFrameInFlight {
            renderWorker.waitUntilIdleEncoding()
        }
        if usesAsyncWorkerSubmission, postponesBusyFrames, overlapsFrameCaptureWithEncoding, postponed == nil,
           postponeIfBusy(scene: scene, cameraOverride: cameraOverride, completion: completion) {
            return
        }
        // Frame pipelining: while the previous asynchronous frame still encodes, collect and capture
        // this one — that reads only the scene, the collector and value settings, never pass state —
        // then finish the previous frame (wait for its encoding, run its main completion in order)
        // before anything below touches pass state. A frame then costs the worker's encoding plus the
        // rest of preparation, not all of preparation plus encoding, and no tick is dropped.
        var aheadCapture = postponed?.capture
        var pipelineWaitSeconds = postponed.map { CACurrentMediaTime() - $0.postponedAt } ?? 0
        if usesAsyncWorkerSubmission, overlapsFrameCaptureWithEncoding, renderWorker.hasAsyncFrameInFlight {
            if library != nil, forwardPass.isReady,
               let cameraNode = cameraOverride ?? scene.activeCamera,
               let camera = cameraNode.getComponent(CameraComponent.self) {
                aheadCapture = captureLiveFrame(scene: scene, cameraNode: cameraNode, camera: camera,
                                                captureStart: CACurrentMediaTime())
            }
            let waitStart = CACurrentMediaTime()
            renderWorker.finishInFlightFrameNow()
            pipelineWaitSeconds = CACurrentMediaTime() - waitStart
        }
        // Read after finishing the previous frame: its completion may have reset the epoch.
        let frameResourceEpoch = resourceEpoch
        let frameStart = aheadCapture?.captureStart ?? CACurrentMediaTime()
        // The stats recorder owns the begin/skip/finalize/publish transitions. It
        // seeds this frame's row from the last published one (advancing the index, carrying fps) and
        // hands back a lifecycle token: the `defer` finalizes+publishes unless the token opted out
        // (coalesced frame → `skipPublish`, worker-submitted frame → `deferToAsyncCompletion`).
        var (frameStats, statsRecording) = statsRecorder.begin()
        let previousStats = statsRecording.previousStats
        // What this call did, reported to `completion` for every path that finishes synchronously
        // (worker-submitted frames report `.presented` from the worker completion instead). Every
        // early exit below downgrades this before returning.
        var frameOutcome: RenderFrameOutcome?
        var gpuCompletion: MetalCommandCompletionGroup?
        defer {
            frameStats.gpuCompletionPending = gpuCompletion != nil
            statsRecording.finish(&frameStats) { [self] frameStats, previousStats in
                finalizeFrameStats(&frameStats, previousStats: previousStats, frameStart: frameStart)
            }
            if !statsRecording.finishedAsynchronously {
                completeLiveFrame(status: frameStats.frameStatus, override: frameOutcome,
                    frameIndex: frameStats.frameIndex, epoch: frameResourceEpoch,
                    gpuCompletion: gpuCompletion, completion: completion)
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

        guard library != nil, forwardPass.isReady else {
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

        applySceneBackgroundEnvironment(scene.environment.background)

        let viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
        let cameraPosition = cameraNode.worldPosition
        // The capture taken ahead of admission, when nothing it read has changed since; otherwise
        // capture now (the in-line path takes no capture ahead).
        let capture: LiveFrameCapture
        if let aheadCapture, liveFrameCaptureIsCurrent(aheadCapture, scene: scene, cameraNode: cameraNode) {
            capture = aheadCapture
            frameStats.pipelinedFrameCapture = true
        } else {
            if aheadCapture != nil { retakenAheadCaptureCount += 1 }
            capture = captureLiveFrame(scene: scene, cameraNode: cameraNode, camera: camera,
                                       captureStart: aheadCapture == nil ? frameStart : CACurrentMediaTime())
        }
        // A frame put off with no capture began only now: its wait is in none of its times.
        if aheadCapture != nil { frameStats.cpuPipelineWaitTimeSeconds = pipelineWaitSeconds }
        let submission = capture.submission
        frameStats.cpuCollectTimeSeconds = capture.collectSeconds
        if let itemsSeconds = capture.collectItemsSeconds, let sortSeconds = capture.collectSortSeconds {
            frameStats.cpuCollectItemsTimeSeconds = itemsSeconds
            frameStats.cpuCollectSortTimeSeconds = sortSeconds
        }
        frameStats.visitedNodeCount = submission.visitedNodeCount
        frameStats.culledMeshCount = submission.culledMeshCount
        recordIndexCounters(of: submission, into: &frameStats)
        frameStats.sceneVertexCount = submission.sceneVertexCount
        frameStats.sceneTriangleCount = submission.sceneTriangleCount
        frameStats.lightCount = submission.lights.count
        // Unlike the index counters above, a retained (cache-hit) submission's drop count is still true
        // of the frame being presented — the same lights were selected from the same scene.
        frameStats.droppedLightCount = submission.droppedLightCount
        // Drain cumulative diagnostics; individual encodes count writes into this frame's stats.
        _ = forwardPass.takeLightRingWriteCount()
        forwardPass.beginFrame(waitsForShaderMaterials: isAccumulatedStillFrame)
        frameStats.lightSelectionChangeCount = submission.lightSelectionChangeCount

        // The path tracer starts once every material is in: until then the raster picture draws in its place.
        let pathTracerSnapshot = renderMode == .pathTracer
            ? SceneRenderSnapshot(submission: submission, camera: camera, volumetric: volumetric)
            : nil
        isPathTracerWaitingForMaterials = pathTracerSnapshot.map { snapshot in
            pathTracerAwaitsHostMaterials || !pathTracerCoordinator.prepareMaterialTextures(
                for: snapshot, settings: pathTracerSettings, resourceCache: resourceCache)
        } ?? false
        if let pathTracerSnapshot, !isPathTracerWaitingForMaterials {
            let scheduledAsynchronously = renderPathTracerPreview(
                scene: scene,
                snapshot: pathTracerSnapshot,
                submission: submission,
                camera: camera,
                usesAsyncWorkerSubmission: usesAsyncWorkerSubmission,
                previousStats: previousStats,
                frameStart: frameStart,
                stats: &frameStats,
                gpuCompletion: &gpuCompletion,
                completion: { status, index, group in
                    self.completeLiveFrame(status: status, frameIndex: index, epoch: frameResourceEpoch,
                        gpuCompletion: group, completion: completion)
                }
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
            framePacer.abandonSlot(frameSlot)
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
                framePacer.abandonSlot(frameSlot)
                frameStats.cpuDrawableWaitTimeSeconds += cpuDrawableWaitSeconds
                frameStats.frameStatus = .skippedDrawableUnavailable
                return
            }
        }

        // Every path past this point must commit `cmd` so the completion handler
        // releases the acquired frame slot.
        let gpuFrameTime = self.gpuFrameTime
        let lightTilingObservation = lightTilingHandler.map {
            MetalLightTilingObservation(frameIndex: frameStats.frameIndex, handler: $0)
        }
        let readTiling: (@Sendable (MTLCommandBuffer) -> Void)?
        let publishTiling: (@Sendable () -> Void)?
        if let lightTilingObservation {
            readTiling = { command in lightTilingObservation.readCompleted(command) }
            publishTiling = { lightTilingObservation.publish() }
        } else {
            readTiling = nil
            publishTiling = nil
        }
        if adaptsRasterResolution { resolutionMeter.measure(cmd) }
        framePacer.installSlotCompletionHandler(on: cmd, frameSlot: frameSlot,
            beforeSlotRelease: readTiling, afterSlotRelease: publishTiling)
        gpuCompletion = MetalCommandCompletionGroup(commands: [(cmd, "live raster")], policy: commandCompletionPolicy,
            gpuFrameTime: gpuFrameTime)
        // A path-traced capture has no raster snapshot; the raster picture drawn while the path tracer waits for
        // its materials takes one now.
        let rasterSnapshotStart = CACurrentMediaTime()
        let capturedRasterFrameSnapshot = capture.snapshot ?? captureRasterFrameSnapshot(
            submission: submission, camera: camera, settings: capture.settings, target: capture.target,
            capturesRayTracedSnapshot: probeVolumeTraceActive || lightmapTraceActive
                || (screenSpaceReflection.isEnabled && screenSpaceReflection.isRayTracedFallbackEnabled
                    && pathTracerCoordinator.supportsHardwareRayTracing))
        frameStats.cpuSnapshotCaptureTimeSeconds = capture.snapshot == nil
            ? CACurrentMediaTime() - rasterSnapshotStart : capture.snapshotSeconds
        let usesHiZCullingThisFrame = usesHiZVisibilityCulling
        let workerFrame = renderWorker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: capturedRasterFrameSnapshot,
            frameSlot: frameSlot,
            buildsHiZPyramid: buildsHiZPyramid,
            usesHiZVisibilityCulling: usesHiZCullingThisFrame
        ))
        let rasterFrameSnapshot = workerFrame.input.snapshot
        // A live view keeps its cascades' texels while the camera moves (`DirectionalShadowCache`);
        // offscreen stills draw theirs whole unless `stillsReuseCascadeTexels` says otherwise.
        let shadowFrame = shadowPass.makeFrame(from: rasterFrameSnapshot, wraps: cacheStaticShadows)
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
        let meshPrepareStart = CACurrentMediaTime()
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
        frameStats.cpuMeshPrepareTimeSeconds = CACurrentMediaTime() - meshPrepareStart
        frameResourcePreparer.prepareSelectionWireResources(
            settings: rasterFrameSnapshot.settings.objectOutlines,
            submission: submission,
            snapshot: rasterFrameSnapshot
        )
        // Inline transparency only: a reduced-resolution shell draws in its own side pass
        // whenever the composite pass exists, so it must not open the inline transparent encoder —
        // an encoder that then ends with no GPU work (debug-layer validation warning).
        let hasRasterTransparentMainItems = forwardPass.hasRasterTransparentMainItems(
            in: rasterFrameSnapshot,
            separatesReducedResolution: reducedResolutionCompositePass != nil
        )
        let hasRasterShaderAlphaBlendMainItems = forwardPass.hasRasterShaderAlphaBlendMainItems(in: rasterFrameSnapshot)
        let postProcessReady = rasterPostProcessPass.isReady
        // Additive surfaces never draw into the OIT targets (they get their own scene-colour draw), so
        // a frame whose only transparent surfaces add keeps sorted transparency.
        let hasWeightedOITPipeline = !hasRasterShaderAlphaBlendMainItems
            && forwardPass.transparentWeightedOITPipelineForRenderPass() != nil
            && forwardPass.hasRasterNonAdditiveTransparentMainItems(in: rasterFrameSnapshot)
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

        // MARK: HDR ordering + TAA frame decision
        //
        // Decided *here*, before the forward attachments and the render-pass descriptor are prepared:
        // with `hdrOrdering == .always` the forward colour attachment itself becomes
        // `hdrSceneColorFormat` (a multisampled one under MSAA, resolving into the HDR scene-colour
        // transient), so the allocation below must already know the format. Everything read here is
        // main-actor state settled while no worker frame is in flight (the coalescing guard above), so
        // the passes are never mutated mid-encode.
        //
        // TAA is active when requested and the frame runs the HDR scene-color pipeline in the shaded
        // view; the velocity + TAA resolve nodes are added by the graph assembly.
        let taaActive = taaRequested
            && sceneColorActive
            && velocityPass.isReady
            && temporalAAPass.isReady
            && rasterFrameSnapshot.settings.debugViewMode.usesShadedPipeline
        // HDR ordering: the scene-color pipeline runs scene-referred HDR — the transient becomes
        // `Self.hdrSceneColorFormat`, the forward/sky/particle writers defer exposure + tone mapping
        // (frame-uniform flag), OIT composes into the HDR scene color before the resolve, TAA
        // accumulates/clamps HDR, and the post composite tone-maps at the end. Required whenever TAA
        // runs (it accumulates in scene-referred HDR); `.always` additionally opts every other shaded
        // scene-color frame in, MSAA included. Requires the format-matched stock pipeline variants for
        // this frame's sample count; if any build fails (allocation) the frame falls back to the
        // display-referred space, which is always correct — just lower precision.
        let hdrOrderingRequested = taaActive
            || (hdrOrdering == .always
                && sceneColorActive
                && rasterFrameSnapshot.settings.debugViewMode.usesShadedPipeline)
        let hdrForwardSampleCount = useMSAA ? sampleCount : 1
        var hdrOrderingActive = hdrOrderingRequested
        var hdrForwardPipeline: MTLRenderPipelineState?
        if hdrOrderingActive {
            hdrForwardPipeline = forwardPass.formatMatchedOpaquePipeline(
                colorFormat: Self.hdrSceneColorFormat, sampleCount: hdrForwardSampleCount)
            if hdrForwardPipeline == nil { hdrOrderingActive = false }
        }
        if hdrOrderingActive, useMSAA {
            // Under MSAA the HDR attachment is multisampled, so *every* writer sharing the forward
            // encoder needs a variant matched to (rgba16Float, sampleCount) — not just the opaque
            // pipeline. Pre-flight them together: a partial set would abort the frame mid-encode,
            // whereas falling back here still produces a correct display-referred frame.
            let variantsReady = forwardPass.formatMatchedSkyboxPipeline(
                    colorFormat: Self.hdrSceneColorFormat, sampleCount: hdrForwardSampleCount) != nil
                && forwardPass.formatMatchedLightVisualPipeline(
                    colorFormat: Self.hdrSceneColorFormat, sampleCount: hdrForwardSampleCount) != nil
                && forwardPass.formatMatchedGridPlanePipeline(
                    colorFormat: Self.hdrSceneColorFormat, sampleCount: hdrForwardSampleCount) != nil
                && forwardPass.reducedTargetTransparentPipeline(
                    colorFormat: Self.hdrSceneColorFormat, sampleCount: hdrForwardSampleCount) != nil
            if !variantsReady {
                hdrOrderingActive = false
                hdrForwardPipeline = nil
            }
        }
        // The forward colour attachment's format: the HDR scene-colour format while HDR ordering is
        // active (the MSAA attachment then resolves into the HDR transient), else the drawable format.
        let forwardColorFormat: MTLPixelFormat? = hdrOrderingActive ? Self.hdrSceneColorFormat : nil

        // Realtime render scale (`rasterResolutionScale`): when `< 1`, the whole raster scene+post
        // pipeline (forward + transparent/refraction/OIT + SSR + volumetrics + post) renders at
        // `scale × native` into renderer-owned reduced targets, then a final upscale writes the
        // full-resolution drawable; editor chrome (foreground + grid/gizmo/selection/overlays/handles)
        // draws at full drawable resolution on top, so it stays crisp. Requires the HDR scene-color
        // path (post ready) so the reduced scene color has somewhere to land before the upscale; at
        // full scale (`1`) or without it, this is byte-identical to the native path. The reduced size
        // is at least 1×1, and clamped so a rounded scale of 1 short-circuits to the native path.
        let motionTime = CACurrentMediaTime()
        let isCameraMoving = cameraMotion.isMoving(to: viewProjectionMatrix, size: drawableSize, at: motionTime)
        let isSceneMoving = sceneMotion.isMoving(to: scene.revisions.renderTransformRevision, at: motionTime)
        let motionScale = adaptsRasterResolution && usesAsyncWorkerSubmission
            ? resolutionMeter.scale(isMoving: isCameraMoving || isSceneMoving, at: motionTime) : 1
        drewReducedForMotion = motionScale < 1
        // As bilinear upscaling does, MetalFX takes a frame the resolution of a busy view has been lowered for, but no
        // smaller than it can rebuild.
        let upscalesTemporally = rasterUpscaling == .temporal && taaActive && hdrOrderingActive
            && accumulatedStillTarget == nil && reducedResolutionCompositePass != nil
            && MetalRasterTemporalUpscaler.supports(device)
        let rasterScale = max(rasterResolutionScaleStorage * motionScale,
                              upscalesTemporally ? MetalRasterTemporalUpscaler.minimumScale : 0)
        let drawableWidth = rasterFrameSnapshot.target.width
        let drawableHeight = rasterFrameSnapshot.target.height
        let scaledRenderWidth = max(1, Int((Float(drawableWidth) * rasterScale).rounded()))
        let scaledRenderHeight = max(1, Int((Float(drawableHeight) * rasterScale).rounded()))
        let scaledTargets: RasterTargetSet.ScaledForwardTargets? = (
            rasterScale < 1
            && sceneColorActive
            && reducedResolutionCompositePass != nil
            && (scaledRenderWidth < drawableWidth || scaledRenderHeight < drawableHeight)
        ) ? rasterTargets.scaledForwardTargets(
                width: scaledRenderWidth,
                height: scaledRenderHeight,
                sampleCount: useMSAA ? sampleCount : 1,
                colorFormat: forwardColorFormat)
          : nil
        let usesRasterRenderScale = scaledTargets != nil
        if !upscalesTemporally { rasterTemporalUpscaler.reset() }
        let jitterSequenceLength = upscalesTemporally
            ? MetalRasterTemporalUpscaler.jitterSequenceLength(scale: rasterResolutionScaleStorage)
            : MetalTemporalAAPass.jitterSequenceLength
        /// Frames the picture takes to settle: a cycle of the jitter and what the history still holds after it.
        let settleFrameCount = Int(jitterSequenceLength) + Self.taaSettleMargin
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
            ? rasterTargets.scaledChromeDepthTexture(width: drawableWidth, height: drawableHeight)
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
            guard let targets = rasterTargets.nativeForwardTargets(
                width: drawableWidth,
                height: drawableHeight,
                sampleCount: useMSAA ? sampleCount : 1,
                colorFormat: forwardColorFormat
            ) else {
                frameStats.frameStatus = .skippedRendererNotReady
                cmd.commit()
                return
            }
            rpd = rasterTargets.makeLiveForwardRenderPassDescriptor(
                targets: targets,
                useMSAA: useMSAA,
                clearColor: clearColor(for: submission.environment.background)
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
        context.lightTilingObservation = lightTilingObservation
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
            let hiZForwardDepth = rasterTargets.updateHiZForwardDepthTexture(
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
            // Only the Hi-Z builder reads the samples themselves; everything after the forward pass reads
            // the resolved depth. Storing them anyway writes sample-count times the depth to memory.
            rpd.depthAttachment.storeAction = hiZDepthSource == nil ? .multisampleResolve : .storeAndMultisampleResolve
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
        prepareAtmosphereLUTIfNeeded(
            cameraPosition: cameraPosition,
            lights: submission.lights,
            sceneEnvironment: submission.environment)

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
        // `taaActive` / `hdrOrderingActive` / `hdrForwardPipeline` were decided at the top of the
        // frame (the forward attachment allocation depends on the HDR colour format); the temporal
        // bookkeeping below consumes them.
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
        /// Something changed that settles into the history over the window below.
        var contentSettles = false
        if taaRequested {
            /// Restarts accumulation and re-arms the bounded settle window. SSGI and the SSR
            /// stabilizer share the TAA invalidation triggers (same discontinuities invalidate
            /// all three histories).
            func restartTemporalHistory() {
                velocityPass.invalidateHistory()
                temporalAAPass.invalidateHistory()
                rasterTemporalUpscaler.invalidateHistory()
                ssgiPass.invalidateHistory()
                screenSpaceReflectionPass.invalidateHistory()
                taaPreviousViewProjection = nil
                taaSettleFramesRemaining = settleFrameCount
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
            // SSR settings changed since the last frame: drop only its history (same deferred,
            // race-free frame-top scheme), so parameter edits restart accumulation cleanly.
            if ssrHistoryInvalidationPending {
                ssrHistoryInvalidationPending = false
                screenSpaceReflectionPass.invalidateHistory()
            }
            // Content discontinuities: another scene or a camera teleport restarts accumulation
            // instead of reprojecting across the cut (per-pixel off-screen rejection and the
            // neighborhood clamp cover anything below the teleport threshold). A scene put in place of
            // the last one shows the same model: accumulation carries on, and the settle window below
            // lets in what changed.
            let sceneIdentity = ObjectIdentifier(scene)
            if taaContinuityID != scene.continuityID {
                if taaContinuityID != nil {
                    sceneCutCountForTesting += 1
                    restartTemporalHistory()
                }
                taaContinuityID = scene.continuityID
            } else if taaSceneIdentity != sceneIdentity {
                contentSettles = true
            }
            taaSceneIdentity = sceneIdentity
            // A frame at another scale takes the accumulated one over and settles to its own sharpness.
            if taaRenderWidth != renderWidth { contentSettles = true }
            taaRenderWidth = renderWidth
            if let previousPosition = taaPreviousCameraPosition,
               (cameraPosition - previousPosition).length() > antiAliasingStorage.temporalCameraTeleportDistance {
                restartTemporalHistory()
            }
            taaPreviousCameraPosition = cameraPosition
            // Lighting discontinuities: new render settings or environment show at once; moved or
            // changed lights settle in over the window below.
            let lightingKey = TemporalLightingKey(snapshot: rasterFrameSnapshot)
            if let previousKey = taaLightingKey, previousKey != lightingKey {
                if previousKey.restartsHistory(toward: lightingKey) {
                    restartTemporalHistory()
                } else {
                    contentSettles = true
                }
            }
            taaLightingKey = lightingKey
        }
        if taaActive {
            // Settle window: re-arm while history is converging (camera or object motion, or a
            // restart above), decrement once per rendered static frame. Compared on the
            // *unjittered* matrix so jitter itself never re-arms the window.
            let cameraMoved = taaPreviousViewProjection.map { $0.simdMatrix != viewProjectionMatrix.simdMatrix } ?? true
            if cameraMoved || velocityPass.hadObjectMotionLastEncode || contentSettles {
                taaSettleFramesRemaining = settleFrameCount
            } else if taaSettleFramesRemaining > 0 {
                taaSettleFramesRemaining -= 1
            }
            taaPreviousViewProjection = viewProjectionMatrix
            taaJitter = MetalTemporalAAPass.jitterOffset(index: taaFrameIndex, sequenceLength: jitterSequenceLength)
            temporalDitherFrame = Float(taaFrameIndex % 1024)
            taaFrameIndex &+= 1
        } else {
            taaSettleFramesRemaining = 0
            if taaWasActiveLastFrame {
                // TAA bypassed this frame (mode switch, debug view, missing scene color): drop
                // the history so a later frame never reprojects stale content. SSGI and the SSR
                // stabilizer depend on the TAA chain, so their histories drop with it.
                velocityPass.invalidateHistory()
                temporalAAPass.invalidateHistory()
                ssgiPass.invalidateHistory()
                screenSpaceReflectionPass.invalidateHistory()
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

        let contentPlanStart = collectsDetailedStats ? CACurrentMediaTime() : nil
        let contentPlan = RasterContentPlan(snapshot: rasterFrameSnapshot,
            shadowFrame: shadowFrame, shadowStage: shadowStage,
            supportsRayTracing: device.supportsRaytracing, environment: forwardEnvironmentBindings())
        if let contentPlanStart {
            statsBox.stats.cpuRasterContentPlanTimeSeconds = CACurrentMediaTime() - contentPlanStart
        }
        let graphInputs = MetalFrameGraphBuilder.FrameGraphInputs(
            incrementalShadows: accumulatedStillTarget == nil,
            displayInterval: displayInterval,
            isCameraMoving: isCameraMoving,
            commandBuffer: cmd,
            renderPassDescriptor: rpd,
            content: contentPlan,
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
            restingResolutionShare: usesRasterRenderScale ? motionScale : 1,
            chromeDepthTexture: chromeDepthTexture,
            postForwardDepth: postForwardDepth,
            forwardPipeline: hdrForwardPipeline ?? forwardPipeline,
            taaActive: taaActive,
            temporalUpscale: upscalesTemporally ? MetalFrameGraphBuilder.TemporalUpscale(
                jitter: taaJitter,
                restingWidth: max(renderWidth, Int((Float(drawableWidth) * rasterResolutionScaleStorage).rounded())),
                restingHeight: max(renderHeight, Int((Float(drawableHeight) * rasterResolutionScaleStorage).rounded())))
                : nil,
            taaFeedback: antiAliasingStorage.temporalFeedback,
            temporalDitherFrame: temporalDitherFrame,
            unjitteredViewProjectionMatrix: viewProjectionMatrix,
            hdrOrderingActive: hdrOrderingActive,
            outputDithering: outputDithering,
            ssgiActive: ssgiActive,
            specializesOpaqueShading: accumulatedStillTarget == nil || specializesAccumulatedStills
        )
        let graphBuilder = MetalFrameGraphBuilder(passes: rasterPasses, inputs: graphInputs)
        let graphBuildStart = collectsDetailedStats ? CACurrentMediaTime() : nil
        let graphBuildResult = graphBuilder.build(context: context, statsBox: statsBox)
        if let graphBuildStart {
            statsBox.stats.cpuRasterGraphBuildTimeSeconds = CACurrentMediaTime() - graphBuildStart
        }
        guard let compiledGraph = graphBuildResult else {
            frameStats = statsBox.stats
            cmd.commit()
            return
        }

        // Read-only diagnostics: capture the compiled graph's inspection snapshot after compile and
        // before execution when armed. Pure and MainActor-local; no effect on the rendered frame.
        // The feature decisions read the gate booleans already computed above, so their state is
        // authoritative and only the reason is derived.
        if wantsRenderGraphInspectionCapture {
            var inspection = compiledGraph.graph.makeInspectionSnapshot(plan: compiledGraph.plan)
            inspection.featureDecisions = RenderFeatureDecisionEvaluator.evaluate(RenderFeatureGateInputs(
                taaRequested: taaRequested,
                sceneColorActive: sceneColorActive,
                velocityReady: velocityPass.isReady,
                taaResolveReady: temporalAAPass.isReady,
                shadedView: rasterFrameSnapshot.settings.debugViewMode.usesShadedPipeline,
                taaActive: taaActive,
                hdrOrderingActive: hdrOrderingActive,
                ssgiEnabled: globalIlluminationStorage.screenSpaceGI.isEnabled,
                ssgiReady: ssgiPass.isReady,
                ssgiActive: ssgiActive,
                ssrEnabled: screenSpaceReflection.isEnabled
            ))
            // Transient memory: the backend supplies bytes-per-pixel (the scheduling graph is
            // format-agnostic); logical/physical/aliasing-saved fall out of the descriptors + slots.
            let physicalSlots = compiledGraph.plan.slotDescriptors.map {
                RenderGraphInspectionSnapshot.Descriptor(width: $0.width, height: $0.height, format: $0.format, usage: $0.usage)
            }
            inspection.fillMemory(
                bytesPerPixel: { MetalPixelFormatBytes.bytesPerPixel(forRawValue: $0) },
                physicalSlots: physicalSlots
            )
            capturedRenderGraphInspection = inspection
            wantsRenderGraphInspectionCapture = false
        }

        // Worker-side acquisition closure: runs on the render worker, acquires the drawable via
        // `CAMetalLayer.nextDrawable()` (may block; may return nil when the pool is exhausted), and binds
        // its texture into the RPD colour slot + `context` — the two frame-graph sites that need it. The
        // drawable it creates is used (bound), rendered into, and presented entirely inside the worker
        // body (see `MetalFramePacer.submit`), so it never crosses a thread boundary. Returns nil on a nil
        // `nextDrawable()`, which the pacer maps to a `.skippedDrawableUnavailable` frame. `nil` closure ⇒
        // the drawable was acquired + bound on main above.
        // A view resized since `drawableSize` was read hands the worker a drawable of the new size. The frame's
        // attachments, viewports and scissor rects are of the old one, so it is skipped the same way: the resize
        // has asked for a frame of its own.
        let acquireDrawableOnWorker: (() -> (any CAMetalDrawable)?)?
        if acquiresDrawableOnWorker, let drawableLayer {
            acquireDrawableOnWorker = {
                guard let workerDrawable = drawableLayer.nextDrawable(),
                      Self.isTexture(workerDrawable.texture, ofDrawableSize: drawableSize) else { return nil }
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
                - statsBox.stats.cpuPipelineWaitTimeSeconds
        )

        // Hand the built frame to the pacer, which owns the worker-vs-main submission policy and
        // present/commit-on-worker. The renderer supplies only the frame-specific hooks (buffer upload,
        // drawable acquisition, cache prune, async stats finalize) as closures; the pacer commits `cmd`
        // exactly once.
        #if DEBUG
        let injectedEncodingFailure = debugFrameEncodingFailure
        #endif
        let rasterGPUCompletion = gpuCompletion
        let submitRequest = MetalFramePacer.SubmitRequest(
            commandBuffer: cmd,
            drawable: acquiresDrawableOnWorker ? nil : acquiredDrawable,
            acquireDrawableOnWorker: acquireDrawableOnWorker,
            statsBox: statsBox,
            context: context,
            framePlan: framePlan,
            async: usesAsyncWorkerSubmission,
            rendersOffscreenTarget: accumulatedStillTarget != nil,
            presentationObservation: presentationHandler.map {
                MetalPresentationObservation(frameIndex: statsBox.stats.frameIndex, handler: $0)
            },
            resolutionMeter: adaptsRasterResolution ? resolutionMeter : nil,
            displayInterval: displayInterval,
            minimumPresentationDuration: view.flatMap { view in
                MetalFramePacer.minimumPresentationDuration(
                    preferredFPS: view.preferredFramesPerSecond,
                    maximumFPS: view.window?.screen?.maximumFramesPerSecond ?? 0,
                    displaySyncEnabled: (view.layer as? CAMetalLayer)?.displaySyncEnabled == true)
            },
            uploadBuffers: {
                guard self.resourceCache.uploadBuffers(
                    for: meshUploadRequests,
                    frameSlot: frameSlot,
                    stats: &statsBox.stats
                ) else {
                    context.pipelineFailure = .failedRenderEncoding
                    return
                }
            },
            runGraph: {
                // Encoding ownership is acquired before this closure runs, on either the worker or
                // main thread. Never read/reset mutable pass diagnostics during main preparation.
                self.forwardPass.resetOverflowDiagnostics()
                defer {
                    statsBox.stats.forwardTileLightOverflowCount = self.forwardPass.lastTileLightOverflowCount
                }
                // The frame's dynamic textures are prepared on its command buffer, after its mesh
                // uploads, in the same synchronous section that encodes the graph and ends their
                // preparation however it exits: the material bindings find them by this thread.
                self.resourceCache.prepareDynamicTextures(
                    retaining: rasterFrameSnapshot.activeTextureReferences,
                    commandBuffer: cmd,
                    scope: .liveFrameSlot(frameSlot),
                    stats: &statsBox.stats
                )
                defer { self.resourceCache.finishDynamicTexturePreparation() }
                #if DEBUG
                if let failure = injectedEncodingFailure { context.pipelineFailure = failure; return }
                #endif
                compiledGraph.execute()
            },
            prune: {
                guard self.resourceEpoch == frameResourceEpoch else { return }
                self.pruneRendererCachesIfNeeded(scene: scene, submission: submission, stats: &statsBox.stats)
            },
            finalizeAsyncStats: {
                guard self.resourceEpoch == frameResourceEpoch else { return }
                statsBox.stats.gpuCompletionPending = true
                statsRecording.finishFromAsyncCompletion(&statsBox.stats) { [self] frameStats, previousStats in
                    finalizeFrameStats(&frameStats, previousStats: previousStats, frameStart: frameStart)
                }
            },
            markEncodedFrame: { rasterGPUCompletion?.markEncodedFrame() },
            completion: {
                self.completeLiveFrame(status: statsBox.stats.frameStatus, frameIndex: statsBox.stats.frameIndex,
                    epoch: frameResourceEpoch, gpuCompletion: rasterGPUCompletion, completion: completion)
            }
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

    private func invalidateFailedRender(_ failure: RenderFailure) {
        clearResourceCache()
        invalidateTemporalAAHistory()
        pointShadowPass.invalidateCachedContents()
        spotShadowPass.invalidateCachedContents()
        skyOcclusionPass.invalidateCachedContents()
        probeVolumePass.invalidateCachedContents()
        lightmapPass.invalidateCachedContents()
        rtShadowPass?.surfaceCache.invalidate()
        lastRenderFailure = failure
    }

    private func completeLiveFrame(
        status: RendererFrameStatus,
        override: RenderFrameOutcome? = nil,
        frameIndex: UInt64,
        epoch: UUID,
        gpuCompletion: MetalCommandCompletionGroup?,
        completion: @MainActor @escaping (RenderFrameOutcome) -> Void
    ) {
        let finish: @MainActor @Sendable (RenderFailure?) -> Void = { [self] gpuFailure in
            guard resourceEpoch == epoch else { completion(.skipped); return }
            let encodingFailure: RenderFailure?
            switch status {
            case .failedRenderEncoding, .failedRenderGraphCompile, .failedTransientAllocation:
                encodingFailure = RenderFailure(stage: "frame encoding", message: String(describing: status))
            default: encodingFailure = nil
            }
            if let failure = gpuFailure ?? encodingFailure {
                // Drain CPU encoding before replacing any failed history/cache. Subsequent commands
                // retain old resources, but their old-epoch callbacks cannot publish them as success.
                invalidateFailedRender(failure)
                stats.gpuCompletionPending = false
                stats.didRenderFrame = false
                stats.frameStatus = gpuFailure == nil ? status : .failedGPUExecution
                completion(.failed(failure))
                return
            }
            if stats.frameIndex == frameIndex { stats.gpuCompletionPending = false }
            let outcome = override ?? (status == .rendered ? .presented : .skipped)
            if outcome == .presented { lastRenderFailure = nil }
            completion(outcome)
        }
        if let gpuCompletion { gpuCompletion.notify(finish) } else { finish(nil) }
    }

    /// Captures explicit pass owners and configuration before CPU worker handoff.
    /// No service retains this facade; optional passes reflect their state at capture.
    var rasterPasses: RasterPassBundle {
        RasterPassBundle(
            shadowPass: shadowPass,
            pointShadowPass: pointShadowPass,
            spotShadowPass: spotShadowPass,
            skyOcclusionPass: skyOcclusionPass,
            probeVolumePass: probeVolumePass,
            lightmapPass: lightmapPass,
            selectionOutlinePass: selectionOutlinePass,
            selectionWirePass: selectionWirePass,
            viewportOverlayPass: viewportOverlayPass,
            screenSpaceReflectionPass: screenSpaceReflectionPass,
            pathTracerCoordinator: pathTracerCoordinator,
            rtShadowPass: rtShadowPass,
            forwardPass: forwardPass,
            hiZPyramidPass: hiZPyramidPass,
            hiZVisibilityPass: hiZVisibilityPass,
            hiZCullingCoordinator: hiZCullingCoordinator,
            velocityPass: velocityPass,
            temporalAAPass: temporalAAPass,
            rasterTemporalUpscaler: rasterTemporalUpscaler,
            ssgiPass: ssgiPass,
            ambientOcclusionPass: ambientOcclusionPass,
            volumetricPass: volumetricPass,
            reducedResolutionCompositePass: reducedResolutionCompositePass,
            rasterPostProcessPass: rasterPostProcessPass,
            particlePass: particlePass,
            environmentCoordinator: environmentCoordinator,
            rasterTargets: rasterTargets,
            resourceCache: resourceCache,
            graphTransientPool: graphTransientPool,
            sampleCount: sampleCount,
            useGPULightTiling: useGPULightTiling,
            configuration: configuration,
            screenSpaceReflection: screenSpaceReflection,
            forwardDepthOnlyPipeline: forwardDepthOnlyPipeline,
            forwardDepthOnlyCutoutPipeline: forwardDepthOnlyCutoutPipeline
        )
    }

    /// `updatesShadowSlotOwners` must be true for live viewport frames (slot ownership advances to
    /// the next frame) and false for offscreen stills, which reuse the live assignment without
    /// disturbing it.
    private func makeShadowStagePlan(
        from snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        updatesShadowSlotOwners: Bool = true,
        cachesPointShadows: Bool? = nil,
        reusesCascadeTexels: Bool? = nil
    ) -> RasterShadowStagePlan {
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
                    id: light.nodeID,
                    sourceRadius: light.sourceRadius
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

        return RasterShadowStagePlan(
            settings: settings,
            pointLights: pointLights,
            spotLights: spotLights,
            pointShadowSlices: pointShadowSlices,
            spotShadowSlices: spotShadowSlices,
            spotShadowNormalOffset: spotShadowNormalOffset,
            spotShadowAreaRadii: spotShadowAreaRadii,
            needsShadowMeshes: settings.isEnabled
                && (shadowFrame.isEnabled || !spotLights.isEmpty || !pointLights.isEmpty),
            cacheStaticShadows: cachesPointShadows ?? cacheStaticShadows,
            reusesCascadeTexels: reusesCascadeTexels ?? cacheStaticShadows
        )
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
    ) -> Bool {
        // Depth-aware compositing needs the prelude depth; if it is unavailable (degenerate drawable)
        // the whole preview frame is already degenerate, so skip rather than draw depth-untested.
        guard !batches.isEmpty else { return true }
        guard let depthTexture else { return false }
        guard let encoder = RasterPassBundle.makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            commandBuffer: commandBuffer
        ) else {
            return false
        }
        let encoded = particlePass.encode(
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
        return encoded
    }

    /// Live path-tracer preview frame. Returns `true` when the frame was scheduled asynchronously on
    /// the render worker (the caller must then skip its synchronous finalize — the worker's completion
    /// finalizes stats and calls `completion`), `false` when the frame finished synchronously.
    private func renderPathTracerPreview(
        scene: Scene,
        snapshot: SceneRenderSnapshot,
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        usesAsyncWorkerSubmission: Bool,
        previousStats: RendererStats,
        frameStart: CFTimeInterval,
        stats: inout RendererStats,
        gpuCompletion: inout MetalCommandCompletionGroup?,
        completion: @MainActor @escaping (RendererFrameStatus, UInt64, MetalCommandCompletionGroup) -> Void
    ) -> Bool {
        let frameResourceEpoch = resourceEpoch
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
            framePacer.abandonSlot(frameSlot)
            stats.frameStatus = .skippedDrawableUnavailable
            return false
        }
        stats.cpuDrawableWaitTimeSeconds += CACurrentMediaTime() - drawableWaitStart
        // The slot-completion handler (GPU frame time + frames-in-flight release) rides the chrome buffer,
        // the last one committed, so the slot is released only after the full frame's GPU work completes.
        framePacer.installSlotCompletionHandler(
            on: cmd,
            frameSlot: frameSlot)
        let completionGroup = MetalCommandCompletionGroup(
            commands: [(ptCommandBuffer, "path tracer image"), (cmd, "path tracer chrome")],
            policy: commandCompletionPolicy, gpuFrameTime: gpuFrameTime)
        gpuCompletion = completionGroup

        let presentationObservation = presentationHandler.map {
            MetalPresentationObservation(frameIndex: stats.frameIndex, handler: $0)
        }
        let drawableSize = view.drawableSize
        let requestedWidth = max(1, Int(drawableSize.width.rounded()))
        let requestedHeight = max(1, Int(drawableSize.height.rounded()))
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
            clearColor: clearColor(for: submission.environment.background),
            environmentCube: pathTracerEnvironmentCube
        )

        let chromePasses = rasterPasses
        let chromeEnvironment = forwardEnvironmentBindings()
        let rasterChromeSnapshot = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            volumetric: volumetric,
            settings: forwardRenderSettingsSnapshot(),
            target: forwardRenderTargetSnapshot(drawableSize: drawableSize),
            time: Float(time)
        )
        // The PT image owns material texturing through its atlas. Raster chrome binds only transient
        // particle textures; preflighting the full scene set here would upload large cloud atlases into
        // every live frame slot even though neither the depth prelude nor outlines sample them.
        let particleTextureIdentities = Set(
            rasterChromeSnapshot.particleBatches.compactMap(\.texture))
        let chromeDynamicTextureReferences = Set(
            rasterChromeSnapshot.activeTextureReferences.filter {
                particleTextureIdentities.contains($0)
            })
        var chromeFrameUniforms = forwardPass.makeFrameUniforms(
            snapshot: rasterChromeSnapshot,
            viewProjection: snapshot.camera.viewProjectionMatrix.metalSIMD,
            cameraPosition: snapshot.camera.position,
            time: Float(time),
            shadowFrame: .disabled,
            environment: chromeEnvironment,
            shadows: rasterPasses.forwardShadowBindings(),
            options: forwardRenderOptions()
        )

        // Live chrome resource preparation stays on the caller thread, ahead of the worker handoff —
        // the worker contract is "preload live GPU resources before entering the queue"; encoding then
        // reads only the snapshot, the prepared caches, and the captured frame locals.
        // Particle compositing depth-tests against the chrome depth prelude's rasterized scene depth,
        // so when particle batches are present *all* visible meshes need raster buffers resident — in a
        // PT-only session they were never uploaded (the PT image path has its own resource pipeline)
        // and the depth prepass would silently rasterize nothing, leaving particles un-occluded.
        // Without particles the prelude only needs the outlined and highlighted objects (the grid tolerates missing
        // depth), preserving the previous upload behavior. Uploads are cached, so the steady-state
        // per-frame cost is a cache sweep.
        let markedTargetIDs = (objectOutlines?.targetIDs ?? []).union(objectHighlights?.targetIDs ?? [])
        let particleCompositeNeedsSceneDepth = !rasterChromeSnapshot.particleBatches.isEmpty
        if particleCompositeNeedsSceneDepth || !markedTargetIDs.isEmpty {
            var chromeUploadRequestKeys = Set<RenderMeshResourceKey>()
            let chromeUploadRequests = frameResourcePreparer.prepareVisibleMeshes(
                submission: submission,
                snapshot: rasterChromeSnapshot,
                culledObjectIDs: nil,
                targetIDs: particleCompositeNeedsSceneDepth ? nil : markedTargetIDs,
                requestedKeys: &chromeUploadRequestKeys,
                stats: &stats
            )
            guard resourceCache.uploadBuffers(for: chromeUploadRequests, stats: &stats) else {
                stats.frameStatus = .failedRenderEncoding
                // Both commands are registered with the completion group. Commit without
                // presenting; chrome completion returns the slot and the caller reports failure.
                ptCommandBuffer.commit()
                cmd.commit()
                return false
            }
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
        #if DEBUG
        let injectedEncodingFailure = debugFrameEncodingFailure
        #endif
        let encodePathTracedImage = { [self] in
            #if DEBUG
            if injectedEncodingFailure != nil { encodingFailed = true; return }
            #endif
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
            // Chrome (especially particle textures) shares the exact raster snapshot contract. Prepare
            // its dynamic references on the chrome command buffer and on this encoding thread so material
            // binding never falls back to an immediate cross-queue update. The live frame-slot allocation
            // is safe to rewrite because the pacer returned this slot only after its prior GPU completion.
            resourceCache.prepareDynamicTextures(
                retaining: chromeDynamicTextureReferences,
                commandBuffer: cmd,
                scope: .liveFrameSlot(frameSlot),
                stats: &ptStats)
            defer { resourceCache.finishDynamicTexturePreparation() }
            // PT-specific chrome depth prelude (depth-only pre-pass + viewport grid) — owned by the
            // driver; see `MetalPathTracerPreviewDriver.encodeChromeDepthPrelude`. Returns the depth
            // texture the shared chrome composite depth-tests against.
            guard let previewDepthTexture = pathTracerPreviewDriver.encodeChromeDepthPrelude(
                chromeSnapshot: rasterChromeSnapshot,
                frameUniforms: &chromeFrameUniforms,
                viewportGrid: viewportGrid,
                depthOnlyPipeline: forwardDepthOnlyPipeline,
                depthOnlyCutoutPipeline: forwardDepthOnlyCutoutPipeline,
                drawableTexture: drawable.texture,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                stats: &ptStats
            ) else { encodingFailed = true; return }
            // Particle batches composite over the traced image in this same chrome command buffer,
            // depth-tested against the prelude's rasterized primary-hit depth — so particles occlude
            // and are occluded correctly against scene geometry. They never touch the PT image or its
            // accumulation (that lives in the already-committed `ptCommandBuffer`), so an animating
            // burst cannot reset progressive accumulation.
            guard encodePathTracerParticleComposite(
                batches: rasterChromeSnapshot.particleBatches,
                frameUniforms: chromeFrameUniforms,
                cameraRight: snapshot.camera.right,
                cameraUp: snapshot.camera.up,
                drawableTexture: drawable.texture,
                depthTexture: previewDepthTexture,
                commandBuffer: cmd,
                stats: &ptStats
            ) else { encodingFailed = true; return }
            // Selection outline + wire + viewport overlays via the shared chrome stage the raster path
            // uses; resource prep already ran on the caller thread (`encodeEditorChrome` composites but
            // does not upload chrome resources).
            chromePasses.encodeEditorChrome(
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
                    // Mark before either command commits; only the complete successful pair counts.
                    if !encodingFailed { completionGroup.markEncodedFrame() }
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
                        presentationObservation?.observe(drawable)
                        cmd.present(drawable)
                        cmd.commit()
                    }
                },
                completion: { [self] in
                    guard resourceEpoch == frameResourceEpoch else {
                        completion(ptStats.frameStatus, ptStats.frameIndex, completionGroup); return
                    }
                    if !encodingFailed {
                        pruneRendererCachesIfNeeded(scene: scene, submission: submission, stats: &ptStats)
                    }
                    // The path-tracer async frame is submitted after `renderFrame` deferred its token
                    // to this completion, so it publishes explicitly (the recorder token stays with the
                    // synchronous raster path).
                    finalizeFrameStats(&ptStats, previousStats: previousStats, frameStart: frameStart)
                    ptStats.gpuCompletionPending = true
                    statsRecorder.publish(ptStats)
                    completion(ptStats.frameStatus, ptStats.frameIndex, completionGroup)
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
        if !encodingFailed { completionGroup.markEncodedFrame() }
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
        presentationObservation?.observe(drawable)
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

    /// Renders a still image after successful GPU completion. Returns nil on preparation/encoding,
    /// GPU failure or task cancellation; `lastRenderFailure` describes a rejected Metal export.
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

        return await renderRasterStill(.scene(scene, camera: cameraNode), size: size, options: options)
    }

    /// Renders a still of a direct frame: the stock raster path draws the frame's values, with no
    /// ``Scene`` collected (see ``DirectRenderFrame``). Returns nil, describing why in ``lastRenderFailure``,
    /// in path-tracer mode, when a mesh of the frame is not resident, when a material is not yet
    /// supported by direct frames, on an encoding or GPU failure and on task cancellation. A failed frame
    /// uploads, releases and clears nothing.
    public func renderImage(_ frame: DirectRenderFrame, size: CGSize,
                            options: RenderImageOptions = RenderImageOptions()) async -> RenderedImage? {
        guard renderMode == .realtime else {
            lastRenderFailure = RenderFailure(stage: "direct frame",
                                              message: "Direct frames render through the raster path only.")
            return nil
        }

        return await renderRasterStill(.direct(frame), size: size, options: options)
    }

    /// A raster still. The scene and the renderer's settings are read when its turn comes, before the first
    /// suspension when no other still is under way; then the main actor is free until the GPU is done.
    private func renderRasterStill(_ input: RasterStillInput, size: CGSize,
                                   options: RenderImageOptions) async -> RenderedImage? {
        await stillQueue.enter()
        defer { stillQueue.leave() }
        let cancellation = RenderFailure(stage: "raster still cancellation", message: "Render task was cancelled.")
        guard !Task.isCancelled else {
            lastRenderFailure = cancellation
            return nil
        }
        guard let still = encodeRasterOutput(input, size: size, options: options) else {
            return nil
        }

        // Render views may encode, and the caches may be reset, while the GPU works.
        var stillStats = lastOffscreenRasterStats
        let encodedEpoch = resourceEpoch
        if let failure = await offscreenImageRenderer.execute(still, completionPolicy: commandCompletionPolicy) {
            if resourceEpoch == encodedEpoch {
                invalidateFailedRender(failure)
            } else {
                lastRenderFailure = failure
            }
            stillStats.frameStatus = .failedRenderEncoding
            lastOffscreenRasterStats = stillStats
            return nil
        }

        let image = await offscreenImageRenderer.image(of: still)
        guard !Task.isCancelled else {
            lastRenderFailure = cancellation
            return nil
        }

        stillStats.didRenderFrame = true
        stillStats.frameStatus = .rendered
        lastOffscreenRasterStats = stillStats
        lastRenderFailure = nil
        return image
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
    ///   from a renderer that is not concurrently presenting). Any failed/skipped contributing frame,
    ///   failed readback or task cancellation rejects the export and records `lastRenderFailure`.
    /// - Note: Intended for export/headless renderers. It temporarily resizes the renderer-owned
    ///   frame attachments to `size` and restores the view's drawable size afterwards.
    public func renderAccumulatedImage(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        frames: Int
    ) async -> RenderedImage? {
        lastRenderFailure = nil
        var producedImage = false
        defer {
            if !producedImage, lastRenderFailure == nil {
                lastRenderFailure = RenderFailure(stage: "accumulated preparation",
                    message: "Required realtime mode, idle renderer, camera or render target was unavailable.")
            }
        }
        guard !Task.isCancelled else {
            lastRenderFailure = RenderFailure(stage: "accumulated still cancellation", message: "Render task was cancelled.")
            return nil
        }
        guard accumulatedStillTarget == nil, renderMode == .realtime else { return nil }
        guard (try? loadCoreResourcesIfNeeded()) != nil, forwardPass.isReady else { return nil }
        guard !renderWorker.hasAsyncFrameInFlight else { return nil }
        guard let camera = cameraNode.getComponent(CameraComponent.self) else { return nil }

        let width = max(1, Int(size.width.rounded()))
        let height = max(1, Int(size.height.rounded()))
        let targetDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: configuration.metalColorPixelFormat,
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

        let exportEpoch = resourceEpoch
        let allFramesSucceeded = await withCheckedContinuation { continuation in
            var remaining = max(1, frames)
            var succeeded = true
            for _ in 0..<max(1, frames) {
                renderFrame(scene: scene, cameraOverride: cameraNode, allowsAsyncWorkerSubmission: false,
                            isAccumulatedStillFrame: true) { outcome in
                    succeeded = succeeded && outcome == .presented
                    remaining -= 1
                    if remaining == 0 { continuation.resume(returning: succeeded) }
                }
            }
        }
        guard allFramesSucceeded, resourceEpoch == exportEpoch, !Task.isCancelled else {
            if lastRenderFailure == nil {
                lastRenderFailure = RenderFailure(stage: "accumulated still", message: "A contributing frame was skipped, reset or cancelled.")
            }
            return nil
        }

        // Read the final frame back through a shared copy. The queue is FIFO, so the blit fences all
        // accumulation frames.
        let readbackDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: configuration.metalColorPixelFormat,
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

        if let failure = commandCompletionPolicy.failure(for: readbackBuffer, stage: "accumulated readback") {
            invalidateFailedRender(failure)
            return nil
        }
        guard resourceEpoch == exportEpoch, !Task.isCancelled else {
            lastRenderFailure = RenderFailure(stage: "accumulated still", message: "Render was reset or cancelled before readback.")
            return nil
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
        if configuration.metalColorPixelFormat == .bgra8Unorm || configuration.metalColorPixelFormat == .bgra8Unorm_srgb {
            BGRAReadback.swapRedAndBlue(&pixels, width: width, height: height)
        }
        producedImage = true
        lastRenderFailure = nil
        return RenderedImage(width: width, height: height, rgba8Pixels: pixels, gpuTimeSeconds: nil)
    }

    /// Allocates one persistent private color/depth pair for an interactive camera view.
    /// Returns nil after terminal teardown or if the target cannot be allocated.
    public func makeRenderViewSurface(size: CGSize) -> RenderViewSurface? {
        guard (try? loadCoreResourcesIfNeeded()) != nil,
              let downsamplePipeline else {
            return nil
        }
        guard let surface = offscreenImageRenderer.makeRenderViewSurface(
            size: size,
            colorPixelFormat: configuration.metalColorPixelFormat,
            presentationPipeline: downsamplePipeline
        ) else { return nil }
        surface.releaseDynamicTextureResourceScope = { [weak resourceCache] surfaceID in
            resourceCache?.releaseSerialSurface(surfaceID)
        }
        return surface
    }

    /// Renders an interactive view through the raster path regardless of the main viewport's active
    /// render mode. Drains admitted CPU encoding, then commits without a GPU wait or pixel readback.
    /// Returns false without advancing revision when this surface is busy, all three shared surface
    /// slots are in flight, teardown is terminal, or preparation fails. Retry busy requests later.
    @discardableResult
    public func renderView(scene: Scene, camera cameraNode: Node, to surface: RenderViewSurface) -> Bool {
        guard !isTornDown, surface.canSubmitRender(), let slot = renderViewSlots.tryBeginFrame() else { return false }
        var submitted = false
        defer { if !submitted { renderViewSlots.signalFrameCompleted(slot: slot) } }
        let previousRevision = surface.revision
        _ = encodeRasterOutput(
            .scene(scene, camera: cameraNode),
            size: CGSize(width: surface.width, height: surface.height),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false),
            renderViewSurface: surface,
            frameSlot: Self.renderViewSlotOffset + slot,
            willSubmitRenderView: { [renderViewSlots] command in
                command.addCompletedHandler { _ in renderViewSlots.signalFrameCompleted(slot: slot) }
                submitted = true
            }
        )
        return surface.revision != previousRevision
    }

    /// Encodes the raster path offscreen: a still, returned for its caller to commit, or a render view,
    /// committed here. Nil when nothing is left to commit.
    /// Sweeps of the lightmap bake one offscreen command buffer runs: short enough that no command buffer
    /// nears the GPU watchdog on a large atlas.
    private static let lightmapStillSweepsPerCommandBuffer = 16
    /// Command buffers a still may spend on the lightmap bake before it shades with what it has.
    private static let lightmapStillCommandBufferLimit = 512

    /// Runs the lightmap bake to the end before a still shades, in command buffers of its own committed
    /// ahead of the still's.
    private func settleLightmapBake(plan: RasterContentPlan, passes: RasterPassBundle) {
        guard plan.snapshot.settings.lightmap.isEnabled, lightmapPass.isSupported else { return }
        for _ in 0..<Self.lightmapStillCommandBufferLimit {
            guard let commandBuffer = queue.makeCommandBuffer() else { return }
            commandBuffer.label = "Lightmap Bake (Still)"
            var stats = RendererStats()
            let sweepsBefore = lightmapPass.totalSweeps
            passes.encodeLightmap(snapshot: plan.snapshot, environment: plan.environment,
                                  budget: .sweeps(Self.lightmapStillSweepsPerCommandBuffer),
                                  commandBuffer: commandBuffer, stats: &stats)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            // Stop when done, failed, or when nothing could be traced (no acceleration structure).
            if !lightmapPass.isBakePending || commandBuffer.status == .error
                || lightmapPass.totalSweeps == sweepsBefore {
                return
            }
        }
    }

    private func encodeRasterOutput(
        _ input: RasterStillInput,
        size: CGSize,
        options: RenderImageOptions,
        renderViewSurface: RenderViewSurface? = nil,
        frameSlot: Int = MetalDrawUniformRing.offscreenFrameSlot,
        willSubmitRenderView: ((MTLCommandBuffer) -> Void)? = nil
    ) -> MetalOffscreenImageRenderer.EncodedStill? {

        lastRenderFailure = nil
        var encodedStill = false
        defer {
            if renderViewSurface == nil, !encodedStill, lastRenderFailure == nil {
                lastRenderFailure = RenderFailure(stage: "raster preparation", message: "Required camera, pipeline, encoder or render target was unavailable.")
            }
        }
        guard accumulatedStillTarget == nil else { return nil }

        // Finish admitted live CPU encoding before the offscreen path, which encodes here, uses shared
        // preparation state or prunes generations. GPU work may overlap: its buffers are immutable.
        renderWorker.waitUntilIdleEncoding()
        lastOffscreenRasterStats = RendererStats()
        forwardPass.resetOverflowDiagnostics()
        forwardPass.beginFrame(waitsForShaderMaterials: true)

        guard (try? loadCoreResourcesIfNeeded()) != nil,
              let pipeline = forwardPass.singleSamplePipeline,
              let downsamplePipeline else {
            return nil
        }
        // A scene draws through its camera node's camera; a direct frame brings its own.
        var sceneCamera: CameraComponent?
        if case .scene(_, let cameraNode) = input {
            guard let camera = cameraNode.getComponent(CameraComponent.self) else { return nil }
            sceneCamera = camera
        }
        guard !options.includesPostProcessing || rasterPostProcessPass.isReady else {
            return nil
        }
        if case .direct(let frame) = input, let failure = directFrameFailure(frame) {
            lastRenderFailure = failure
            return nil
        }

        applySceneBackgroundEnvironment(input.environment.background)
        let colorFormat = configuration.metalColorPixelFormat
        let dynamicTextureScope: DynamicTexturePreparationScope
        if let renderViewSurface {
            dynamicTextureScope = .serialSurface(renderViewSurface.dynamicTextureResourceScopeID)
        } else {
            dynamicTextureScope = .isolated
        }

        // HDR ordering on the offscreen still path (``RendererHDROrderingMode/always``): the
        // supersampled content texture and the post-composite target become scene-referred
        // `rgba16Float`, the forward writers defer exposure + tone mapping (as they do live), the post
        // composite applies the view transform, and the supersample downsample performs the single
        // 8-bit quantisation into the readback target. This is the path every app visual gate and photo
        // export renders through, so it is where the double-quantisation banding actually shows.
        //
        // Requires post processing (without it there is no composite to apply the view transform, so
        // the content texture would stay scene-referred all the way to readback), the shaded view, and
        // the format-matched stock pipeline variants. Anything missing keeps the display-referred path
        // byte-identical.
        let stillContentFormat: MTLPixelFormat
        let stillOpaquePipeline: MTLRenderPipelineState
        let stillTransparentPipeline: MTLRenderPipelineState?
        if hdrOrdering == .always,
           options.includesPostProcessing,
           debugViewMode.usesShadedPipeline,
           let hdrOpaque = forwardPass.formatMatchedOpaquePipeline(colorFormat: Self.hdrSceneColorFormat),
           let hdrTransparent = forwardPass.reducedTargetTransparentPipeline(
               colorFormat: Self.hdrSceneColorFormat) {
            stillContentFormat = Self.hdrSceneColorFormat
            stillOpaquePipeline = hdrOpaque
            stillTransparentPipeline = hdrTransparent
        } else {
            stillContentFormat = colorFormat
            stillOpaquePipeline = pipeline
            stillTransparentPipeline = forwardPass.transparentPipelineForRenderPass(useMSAA: false)
        }
        let stillHDROrdering = stillContentFormat != colorFormat
        // Which stage performs the last 8-bit quantisation — and therefore owns the output dither.
        // HDR ordering: the composite writes float, so the downsample dithers. Classic: the composite
        // already writes the 8-bit intermediate, so it dithers and the downsample must not (double
        // dithering would just add noise). Amplitude 0 keeps both byte-identical when off.
        let stillTargetDitherAmplitude = outputDithering
            ? Self.outputDitherAmplitude(for: colorFormat)
            : 0
        let stillDownsampleDither = stillHDROrdering ? stillTargetDitherAmplitude : 0
        let stillCompositeDither = stillHDROrdering ? 0 : stillTargetDitherAmplitude

        let still = offscreenImageRenderer.encodeImage(
            size: size,
            options: options,
            colorPixelFormat: colorFormat,
            downsamplePipeline: downsamplePipeline,
            renderViewSurface: renderViewSurface,
            contentPixelFormat: stillHDROrdering ? stillContentFormat : nil,
            downsampleDitherAmplitude: stillDownsampleDither,
            willSubmitRenderView: willSubmitRenderView,
            onFailure: { self.invalidateFailedRender($0) }
        ) { [self] commandBuffer, target in
            var stats = RendererStats()
            stats.rasterRenderWidth = target.renderWidth
            stats.rasterRenderHeight = target.renderHeight
            stats.rasterSampleCount = 1
            var frameSettings = forwardRenderSettingsSnapshot()
            if renderViewSurface != nil {
                // Preserve the existing scalar render-view path. Its leased slot now isolates
                // light/tile/depth/shadow resources; enabling instancing needs separate measurement.
                frameSettings.usesInstancedMeshDrawing = false
            }
            if let toneMappingMode = options.toneMappingMode {
                frameSettings.toneMappingMode = toneMappingMode
            }
            let frameTarget = RenderFrameTargetSnapshot(
                width: target.renderWidth,
                height: target.renderHeight,
                sampleCount: 1,
                colorFormat: configuration.colorFormat,
                depthStencilFormat: .depth32Float
            )

            // A scene is collected now; a direct frame is captured as it is. Either way the passes below
            // read only the snapshot.
            var submission: SceneRenderSubmission?
            let rasterFrameSnapshot: RenderFrameSnapshot
            switch input {
            case .scene(let scene, _):
                guard let sceneCamera else { return false }
                let collected = captureSceneStill(scene, camera: sceneCamera, target: target,
                                                  settings: frameSettings, frameTarget: frameTarget,
                                                  options: options, stats: &stats)
                submission = collected.submission
                rasterFrameSnapshot = collected.snapshot
            case .direct(let frame):
                rasterFrameSnapshot = RenderFrameSnapshot(
                    direct: frame,
                    camera: frame.camera.snapshot(width: target.targetWidth, height: target.targetHeight),
                    ambientLight: directAmbientLight(frame.environment),
                    settings: frameSettings,
                    target: frameTarget)
                stats.sceneTriangleCount = rasterFrameSnapshot.sceneTriangleCount
            }
            let viewProjectionMatrix = rasterFrameSnapshot.camera.viewProjectionMatrix
            let cameraPosition = rasterFrameSnapshot.camera.position
            defer {
                // Only a scene's frame decides residency: a direct frame neither hands off preparation
                // pins nor releases what the scene keeps.
                if let submission, case .scene(let scene, _) = input {
                    pruneRendererCachesIfNeeded(scene: scene, submission: submission, stats: &stats)
                }
                if collectsDetailedStats {
                    stats.meshBufferCacheCount = resourceCache.meshBufferCacheCount
                    stats.meshBufferMemoryByteCount = resourceCache.meshBufferMemoryByteCount
                    stats.textureResourceCacheCount = resourceCache.textureResourceCacheCount
                    stats.textureResourceMemoryByteCount = resourceCache.textureResourceMemoryByteCount()
                }
                stats.forwardTileLightOverflowCount = forwardPass.lastTileLightOverflowCount
                lastOffscreenRasterStats = stats
            }
            // Resolve the exact dynamic revisions retained by this still snapshot, not whichever live
            // revisions happen to exist when encoding begins. Upload + mip generation remain ordered on
            // the still's command buffer, and material binding reuses this prepared allocation throughout.
            resourceCache.prepareDynamicTextures(
                retaining: rasterFrameSnapshot.activeTextureReferences,
                commandBuffer: commandBuffer,
                scope: dynamicTextureScope,
                stats: &stats
            )
            defer { resourceCache.finishDynamicTexturePreparation() }
            // Beauty exports may opt into the same material-directed reduced-resolution shell split as
            // the live graph. The legacy offscreen path remains full-resolution by default.
            let reducedScale = options.honorsReducedResolutionMaterials
                ? forwardPass.reducedResolutionScale(in: rasterFrameSnapshot)
                : nil
            let reducedUpsampleFilter = reducedScale != nil
                ? forwardPass.reducedResolutionUpsampleFilter(in: rasterFrameSnapshot)
                : .bilinear
            let reducedWidth = max(1, Int((Float(target.renderWidth) * (reducedScale ?? 1)).rounded()))
            let reducedHeight = max(1, Int((Float(target.renderHeight) * (reducedScale ?? 1)).rounded()))
            let reducedColorTexture: MTLTexture? = {
                guard reducedScale != nil else { return nil }
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .rgba16Float,
                    width: reducedWidth,
                    height: reducedHeight,
                    mipmapped: false
                )
                descriptor.storageMode = .private
                descriptor.usage = [.renderTarget, .shaderRead]
                let texture = device.makeTexture(descriptor: descriptor)
                texture?.label = "Atomic Offscreen Reduced Shell Color"
                return texture
            }()
            let reducedDepthTexture: MTLTexture? = {
                guard reducedScale != nil else { return nil }
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .depth32Float,
                    width: reducedWidth,
                    height: reducedHeight,
                    mipmapped: false
                )
                descriptor.storageMode = .private
                descriptor.usage = [.renderTarget, .shaderRead]
                let texture = device.makeTexture(descriptor: descriptor)
                texture?.label = "Atomic Offscreen Reduced Shell Depth"
                return texture
            }()
            let usesReducedResolution = reducedScale != nil
                && reducedResolutionCompositePass != nil
                && reducedColorTexture != nil
                && reducedDepthTexture != nil
            if reducedScale != nil && !usesReducedResolution { return false }
            let shadowFrame = shadowPass.makeFrame(from: rasterFrameSnapshot, wraps: stillsReuseCascadeTexels)
            // Rebuild or restore the IBL maps if the HDR environment changed (cheap no-op otherwise).
            prepareEnvironmentIBLIfNeeded()
            prepareAtmosphereLUTIfNeeded(
                cameraPosition: cameraPosition,
                lights: rasterFrameSnapshot.lights,
                sceneEnvironment: rasterFrameSnapshot.environment)

            // Offscreen stills use the same snapshot shadow stage as the live path, but render point
            // shadows fresh so exports never reuse the live viewport's cached shadow slices, and
            // without advancing the live viewport's sticky slot ownership.
            let shadowStage = makeShadowStagePlan(
                from: rasterFrameSnapshot, shadowFrame: shadowFrame, updatesShadowSlotOwners: false,
                cachesPointShadows: false, reusesCascadeTexels: stillsReuseCascadeTexels
            )
            // A scene uploads what it lacks; a direct frame draws resident meshes only.
            if let submission {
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
                guard resourceCache.uploadBuffers(for: meshUploadRequests, frameSlot: frameSlot,
                                                  stats: &stats) else {
                    stats.frameStatus = .failedRenderEncoding
                    return false
                }
            } else if case .direct(let frame) = input, let failure = directFrameResidencyFailure(frame) {
                lastRenderFailure = failure
                stats.frameStatus = .failedRenderEncoding
                return false
            }

            let contentPlan = RasterContentPlan(snapshot: rasterFrameSnapshot,
                shadowFrame: shadowFrame, shadowStage: shadowStage,
                supportsRayTracing: device.supportsRaytracing, environment: forwardEnvironmentBindings())
            let contentPasses = rasterPasses
            let savedPointShadowCache = pointShadowPass.cacheStaticShadows
            let savedSpotShadowCache = spotShadowPass.cacheStaticShadows
            defer {
                pointShadowPass.cacheStaticShadows = savedPointShadowCache
                spotShadowPass.cacheStaticShadows = savedSpotShadowCache
            }
            // A still runs every pending probe cycle and the whole lightmap bake before it shades, unless it is
            // to draw with what they hold (a picture taken while editing).
            if options.settlesGatheredLight {
                settleLightmapBake(plan: contentPlan, passes: contentPasses)
            }
            var forwardShadows = contentPasses.encodeShadows(plan: contentPlan,
                frameSlot: frameSlot, probeCycles: options.settlesGatheredLight ? Int.max : 0,
                lightmapBudget: .sweeps(0),
                commandBuffer: commandBuffer, stats: &stats)

            updateShadowDiagnostics(
                snapshot: rasterFrameSnapshot,
                shadowFrame: shadowFrame,
                pointLights: shadowStage.pointLights,
                spotLights: shadowStage.spotLights,
                shadowSettings: shadowStage.settings
            )
            let forwardEnvironment = contentPlan.environment
            // Ray-traced shadows (offscreen still path): plan + trace the mask so goldens exercise the
            // feature. Inactive (default) leaves every light on the shadow-map path, byte-identical.
            let rtShadowPlan = contentPlan.rayTracedShadows
            let forwardOptions = contentPlan.options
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
            if stillHDROrdering {
                // Same contract as the live builder's shadows node: every world-content writer sharing
                // these frame uniforms emits scene-referred linear HDR, and the post composite applies
                // exposure + tone mapping once at the end. `yz` publish which transform that will be, so
                // a display-referred authored fragment can invert it (`atomic_invert_view_transform`).
                frameU.viewTransformOptions = SIMD4<Float>(
                    1,
                    rasterFrameSnapshot.settings.exposure,
                    Float(rasterFrameSnapshot.settings.toneMappingMode.rawValue),
                    0
                )
            }
            // AO darkens only indirect light: with the composite to apply it, opaque forward draws store its
            // share in the scene colour's alpha.
            frameU.viewTransformOptions.w = options.includesPostProcessing
                ? rasterFrameSnapshot.settings.ambientOcclusion.gpuWritesIndirectShare : 0
            if rtShadowPlan.isActive, let rtResult = contentPasses.encodeRayTracedShadowMask(
                plan: rtShadowPlan,
                snapshot: rasterFrameSnapshot,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                viewProjection: viewProjectionMatrix.metalSIMD,
                width: target.renderWidth,
                height: target.renderHeight,
                frameSlot: frameSlot,
                commandBuffer: commandBuffer,
                stats: &stats
            ) {
                forwardShadows.rtShadowMaskTexture = rtResult.mask
                forwardShadows.rtShadowCharts = rtResult.charts
                frameU.rtShadowOptions = SIMD4<Float>(1, Float(rtResult.layerCount), rtResult.charts == nil ? 0 : 1, 0)
                frameU.setSkyLayer(rtResult.skyLayer, weight: rtResult.skyWeight)
                stats.rayTracedShadowLightCount = rtResult.layerCount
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
                encoder: forwardEncoder,
                // Matched to the still's own target: once a view is attached the instance sky pipeline carries
                // the view's MSAA count, and binding it here asserted.
                targetColorFormat: target.colorTexture.pixelFormat,
                sampleCount: target.colorTexture.sampleCount
            )
            forwardPass.encodeForwardPass(
                snapshot: rasterFrameSnapshot,
                frameUniforms: &frameU,
                pipeline: stillOpaquePipeline,
                transparentPipeline: stillTransparentPipeline,
                viewportSize: CGSize(width: target.renderWidth, height: target.renderHeight),
                drawsViewportGrid: false,
                separateReducedResolution: usesReducedResolution,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                encoder: forwardEncoder,
                stats: &stats,
                frameSlot: frameSlot,
                sampleCount: 1,
                targetColorFormat: stillHDROrdering ? stillContentFormat : nil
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
                targetColorFormat: stillContentFormat,
                sampleCount: 1
            )
            let particlesEncoded = particlePass.encode(
                batches: rasterFrameSnapshot.particleBatches,
                frameUniforms: frameU,
                cameraRight: rasterFrameSnapshot.camera.right,
                cameraUp: rasterFrameSnapshot.camera.up,
                colorFormat: stillContentFormat,
                depthFormat: .depth32Float,
                sampleCount: 1,
                resourceCache: resourceCache,
                stats: &stats,
                encoder: forwardEncoder
            )
            forwardEncoder.endEncoding()
            guard particlesEncoded else { return false }

            if usesReducedResolution,
               let reducedColorTexture,
               let reducedDepthTexture,
               let transparentPipeline = forwardPass.transparentPipelineForRenderPass(useMSAA: false),
               let forwardDepthOnlyPipeline {
                // Metal requires the transparent side pass to test against depth at the same pixel grid,
                // so re-rasterize only opaque main-layer geometry into a reduced depth attachment.
                let reducedDepthDescriptor = MTLRenderPassDescriptor()
                reducedDepthDescriptor.depthAttachment.texture = reducedDepthTexture
                reducedDepthDescriptor.depthAttachment.loadAction = .clear
                reducedDepthDescriptor.depthAttachment.storeAction = .store
                reducedDepthDescriptor.depthAttachment.clearDepth = 1.0
                guard let reducedDepthEncoder = commandBuffer.makeRenderCommandEncoder(
                    descriptor: reducedDepthDescriptor
                ) else {
                    return false
                }
                var reducedDepthFrameU = frameU
                forwardPass.encodeDepthPrepass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &reducedDepthFrameU,
                    pipeline: forwardDepthOnlyPipeline,
                    cutoutPipeline: forwardDepthOnlyCutoutPipeline,
                    viewportSize: CGSize(width: reducedWidth, height: reducedHeight),
                    encoder: reducedDepthEncoder,
                    stats: &stats,
                    frameSlot: frameSlot
                )
                reducedDepthEncoder.endEncoding()

                let reducedDescriptor = MTLRenderPassDescriptor()
                reducedDescriptor.colorAttachments[0].texture = reducedColorTexture
                reducedDescriptor.colorAttachments[0].loadAction = .clear
                reducedDescriptor.colorAttachments[0].storeAction = .store
                reducedDescriptor.colorAttachments[0].clearColor = MTLClearColor(
                    red: 0, green: 0, blue: 0, alpha: 0)
                reducedDescriptor.depthAttachment.texture = reducedDepthTexture
                reducedDescriptor.depthAttachment.loadAction = .load
                // Generic ShaderMaterial reduction currently resolves to bilinear, so composite does
                // not sample side depth after this pass.
                reducedDescriptor.depthAttachment.storeAction = .dontCare
                guard let reducedEncoder = commandBuffer.makeRenderCommandEncoder(
                    descriptor: reducedDescriptor
                ) else {
                    return false
                }
                var reducedFrameU = frameU
                forwardPass.encodeForwardPass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &reducedFrameU,
                    pipeline: transparentPipeline,
                    transparentPipeline: transparentPipeline,
                    viewportSize: CGSize(width: reducedWidth, height: reducedHeight),
                    drawsViewportGrid: false,
                    separateReducedResolution: true,
                    environment: forwardEnvironment,
                    shadows: forwardShadows,
                    options: forwardOptions,
                    encoder: reducedEncoder,
                    stats: &stats,
                    frameSlot: frameSlot,
                    layerMode: .reducedResolutionOnly,
                    sampleCount: 1,
                    targetColorFormat: reducedColorTexture.pixelFormat
                )
                reducedEncoder.endEncoding()
                reducedResolutionCompositePass?.encode(
                    source: reducedColorTexture,
                    sourceDepth: reducedDepthTexture,
                    fullDepth: target.depthTexture,
                    target: target.colorTexture,
                    filter: reducedUpsampleFilter,
                    depthSigma: 0.01,
                    commandBuffer: commandBuffer
                )
            }

            contentPasses.encodeScreenSpaceReflections(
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
                frameSlot: frameSlot,
                commandBuffer: commandBuffer,
                stats: &stats
            )

            let foregroundDrawableSize = CGSize(width: target.renderWidth, height: target.renderHeight)
            let drawsForegroundLayer = Self.hasForegroundLayerItems(in: rasterFrameSnapshot)
            let foregroundDepthTexture = drawsForegroundLayer
                ? rasterTargets.updateForegroundDepthTexture(to: foregroundDrawableSize)
                : nil
            guard Self.encodeForegroundLayer(
                snapshot: rasterFrameSnapshot,
                frameUniforms: frameU,
                drawableTexture: target.colorTexture,
                drawableSize: foregroundDrawableSize,
                depthTexture: foregroundDepthTexture,
                forwardPass: forwardPass,
                pipeline: stillOpaquePipeline,
                transparentPipeline: stillTransparentPipeline,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                precomputedTileBindings: nil,
                frameSlot: frameSlot,
                commandBuffer: commandBuffer,
                stats: &stats,
                targetColorFormat: stillHDROrdering ? stillContentFormat : nil
            ) else {
                return false
            }
            return true
        } encodePostProcessing: { [self] commandBuffer, sourceTexture, targetTexture, depthTexture in
            var postSettings = forwardRenderSettingsSnapshot()
            // The still's tone-map override must reach the composite too: with HDR ordering the view
            // transform runs *here*, so reading the renderer-wide mode would silently ignore it.
            if let toneMappingMode = options.toneMappingMode {
                postSettings.toneMappingMode = toneMappingMode
            }
            // The still's aspect override has been restored by the scene-encode closure by now, but
            // the world-radius AO terms only read aspect-independent projection entries (P11 and
            // the depth column), so the live-aspect projection matrix is safe here.
            let postProjectionMatrix = sceneCamera?.projectionMatrix
                ?? input.directCameraProjectionMatrix ?? Matrix4x4.identity()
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
                // HDR ordering (offscreen still): the content texture is scene-referred HDR, so the
                // composite applies exposure + tone mapping at the end — exactly as the live builder
                // does. `w` carries the output-dither amplitude, which is non-zero only on the classic
                // path where *this* store is the 8-bit one. `.zero` = the historical composite.
                viewTransformParams: stillHDROrdering
                    ? SIMD4<Float>(1,
                                   postSettings.exposure,
                                   Float(postSettings.toneMappingMode.rawValue),
                                   stillCompositeDither)
                    : SIMD4<Float>(0, 0, 0, stillCompositeDither),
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
        encodedStill = still != nil
        if !encodedStill {
            lastOffscreenRasterStats.didRenderFrame = false
            lastOffscreenRasterStats.frameStatus = .failedRenderEncoding
        }
        return still
    }

    /// Collects `scene` for a still into `target` and captures its frame. The camera takes the output's
    /// aspect while the frame is captured and gets its own back after, so a live viewport is unaffected.
    private func captureSceneStill(
        _ scene: Scene,
        camera: CameraComponent,
        target: MetalOffscreenImageRenderer.RenderTarget,
        settings: RenderFrameSettingsSnapshot,
        frameTarget: RenderFrameTargetSnapshot,
        options: RenderImageOptions,
        stats: inout RendererStats
    ) -> (submission: SceneRenderSubmission, snapshot: RenderFrameSnapshot) {
        let savedAspect = camera.aspect
        camera.setAspect(width: Float(target.targetWidth), height: Float(target.targetHeight))
        defer { camera.aspect = savedAspect }

        sceneRenderCollector.cullsLightsOutsideFrustum = cullsLightsOutsideFrustum
        sceneRenderCollector.useSpatialIndex = useSpatialIndex
        sceneRenderCollector.collectsSceneItems = true
        var submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        stats.sceneTriangleCount = submission.sceneTriangleCount
        recordIndexCounters(of: submission, into: &stats)
        applyShadowTechniqueOverride(to: &submission)
        let tracesRays = (screenSpaceReflection.isEnabled
            && screenSpaceReflection.isRayTracedFallbackEnabled
            && pathTracerCoordinator.supportsHardwareRayTracing)
            || submission.lights.contains(where: { $0.castsShadows && $0.shadowTechnique == .rayTraced })
            || tracesSkyOnSurfaces
            || probeVolumeTraceActive
            || lightmapTraceActive
        let frame = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            settings: settings,
            target: frameTarget,
            time: options.shaderTimeOverride ?? Float(time),
            capturesRayTracedSceneSnapshot: tracesRays
        )
        return (submission, frame)
    }

    // MARK: - Direct frames

    /// Why `frame` cannot render, checked before anything is encoded; nil when it can.
    private func directFrameFailure(_ frame: DirectRenderFrame) -> RenderFailure? {
        frame.failure(isResident: resourceCache.hasValidBuffers(for:))
    }

    /// The failure of a frame whose meshes are not all resident; nil when they are.
    private func directFrameResidencyFailure(_ frame: DirectRenderFrame) -> RenderFailure? {
        frame.residencyFailure(isResident: resourceCache.hasValidBuffers(for:))
    }

    /// The ambient fill a direct frame's environment resolves to, as a scene's collection resolves it.
    private func directAmbientLight(_ environment: SceneEnvironment) -> Vector3 {
        environment.resolvedAmbientLight(rendererDefault: sceneRenderCollector.defaultAmbientLight)
    }

    /// The settings a direct view draws with, as they are now.
    var directViewLook: DirectViewLook {
        var settings = forwardRenderSettingsSnapshot()
        // Its lookup tables belong to the renderer's own passes; without them the sun would be black.
        settings.atmosphere.isEnabled = false

        return DirectViewLook(
            settings: settings, defaultAmbientLight: sceneRenderCollector.defaultAmbientLight,
            defaultClearColor: configuration.metalClearColor, colorFormat: configuration.colorFormat)
    }

    /// The format direct views and stills draw their output in.
    var directColorPixelFormat: MTLPixelFormat { configuration.metalColorPixelFormat }

    /// `setup` as this device can draw it, its graph checked.
    func directViewPassKey(for setup: DirectRenderSetup) throws(DirectPassError) -> DirectViewPassKey {
        try setup.passes.check()
        return DirectViewPassKey(sampleCount: Self.supportedRasterSampleCount(setup.sampleCount, device: device),
                                 hostPasses: setup.passes)
    }

    /// Makes what takes a direct view's frames to the GPU, on a command queue of its own.
    func makeDirectFrameDriver(
        setup: DirectRenderSetup, admission: DirectFrameAdmission? = nil, source: @escaping DirectFrameSource,
        eventHandler: (@Sendable (DirectFrameEvent) -> Void)?
    ) throws -> DirectFrameDriver {
        let passKey = try directViewPassKey(for: setup)
        let driver = DirectFrameDriver(
            resources: try makeDirectResources(queueLabel: "Atomic Direct View"),
            admission: admission ?? directViewAdmission, look: directViewLook, passKey: passKey,
            completionPolicy: commandCompletionPolicy, source: source, eventHandler: eventHandler)
        directFrameDrivers.removeAll { $0.driver == nil }
        directFrameDrivers.append(WeakDirectFrameDriver(driver: driver))
        return driver
    }

    /// Makes what draws a still with a direct view's passes, on a command queue of its own.
    func makeDirectStill(width: Int, height: Int, setup: DirectRenderSetup) throws -> DirectStill {
        let passKey = try directViewPassKey(for: setup)
        guard configuration.colorFormat != .extendedLinear else {
            throw RenderFailure(stage: "direct still", message: "Stills of extended linear output are not supported.")
        }

        return DirectStill(resources: try makeDirectResources(queueLabel: "Atomic Direct Still"), look: directViewLook,
                           passKey: passKey, completionPolicy: commandCompletionPolicy, width: width, height: height)
    }

    /// What direct passes are built from: this renderer's device, shaders and meshes, and a queue of their own.
    private func makeDirectResources(queueLabel: String) throws -> DirectFrameDriver.Resources {
        guard !isTornDown else { throw MetalRendererError.rendererTornDown }
        guard let queue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }

        queue.label = queueLabel
        return DirectFrameDriver.Resources(device: device, queue: queue, library: try shaderLibrary(),
                                           cache: resourceCache, colorPixelFormat: directColorPixelFormat)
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
        lastRenderFailure = nil
        while await still.wantsMoreSamples {
            guard await still.accumulateSample() else {
                lastRenderFailure = await still.failure
                return nil
            }
            if let onSampleProgress, await onSampleProgress(still.progress) == false {
                // Caller cancelled between samples — yield the partial (current-accumulation) image.
                break
            }
        }
        let image = await still.makeImage()
        lastRenderFailure = await still.failure
        return image
    }

    /// Caller-driven progressive PT still (the primary form — see the `Renderer` protocol docs). The
    /// scene/camera are snapshotted here; the camera aspect is matched to the render target for the
    /// snapshot and restored immediately (per-sample submissions read only the snapshot). A failed
    /// sample/readback makes the handle terminal; inspect its `failure` and create a new session.
    public func beginPathTracerStillRender(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        options: RenderImageOptions
    ) async -> PathTracerStillRender? {
        lastRenderFailure = nil
        var createdSession = false
        defer {
            if !createdSession, lastRenderFailure == nil {
                lastRenderFailure = RenderFailure(stage: "path tracer still preparation",
                    message: "Required path-tracer mode, camera, pipeline or session resource was unavailable.")
            }
        }
        guard !Task.isCancelled else {
            lastRenderFailure = RenderFailure(stage: "path tracer still cancellation", message: "Render task was cancelled.")
            return nil
        }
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
        // A realtime frame before this one left the set the tracer needs out of the collection.
        sceneRenderCollector.collectsSceneItems = true
        let snapshot = SceneRenderSnapshot.make(
            scene: scene,
            camera: camera,
            collector: sceneRenderCollector,
            volumetric: volumetric
        )
        camera.aspect = savedAspect

        // A `.cubemap` background loads its cube here too: a still may be the first frame that needs it.
        applySceneBackgroundEnvironment(scene.environment.background)
        let environmentCube = pathTracerEnvironmentCube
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

        let completionPolicy = commandCompletionPolicy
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
                postProcess: postProcess,
                environmentCube: environmentCube,
                completionPolicy: completionPolicy
            )
        }
        guard let session else {
            return nil
        }
        createdSession = true
        return PathTracerStillRender(
            wantsMoreSamples: { await session.wantsMoreSamples },
            progress: { await session.progress },
            accumulateSample: { await session.accumulateSample() == .accumulated },
            failure: { await session.failure },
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
    func renderPathTracerPreviewImageForTesting(scene: Scene, camera cameraNode: Node, size: CGSize, observeStats: ((RendererStats) -> Void)? = nil) -> RenderedImage? {
        guard let camera = cameraNode.getComponent(CameraComponent.self),
              (try? loadCoreResourcesIfNeeded()) != nil,
              let downsamplePipeline else {
            return nil
        }
        return offscreenImageRenderer.renderImage(
            size: size,
            options: RenderImageOptions(supersampleFactor: 1),
            colorPixelFormat: configuration.metalColorPixelFormat,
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
                clearColor: clearColor(for: submission.environment.background),
                environmentCube: pathTracerEnvironmentCube
            )
            var stats = RendererStats()
            let encoded = pathTracerPreviewDriver.encode(
                snapshot: snapshot,
                input: input,
                downsamplePipeline: downsamplePipeline,
                targetTexture: target.colorTexture,
                resourceCache: resourceCache,
                commandBuffer: commandBuffer,
                stats: &stats
            )
            observeStats?(stats)
            return encoded
        }
    }

    nonisolated static func hasForegroundLayerItems(in snapshot: RenderFrameSnapshot) -> Bool {
        snapshot.settings.foregroundLayer.isEnabled
            && snapshot.visibleItems.hot.contains { $0.renderLayer == .foreground }
    }

    nonisolated static func encodeForegroundLayer(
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
        stats: inout RendererStats,
        targetColorFormat: MTLPixelFormat? = nil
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
            sampleCount: 1,
            // HDR ordering on the offscreen still path: the foreground layer draws into the
            // scene-referred `rgba16Float` content texture (before post), so its registered-material
            // pipelines need that format. `nil` — the live path, where the foreground draws into the
            // display-referred drawable after post — keeps the configured format.
            targetColorFormat: targetColorFormat
        )
        encoder.endEncoding()
        return true
    }

    nonisolated static func makeForegroundLayerRenderPassDescriptor(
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
        background.metalClearColor(rendererDefault: configuration.metalClearColor)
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
    func debugSubmitOwnershipProbe(snapshot: RenderFrameSnapshot,
                                   body: @escaping () -> Void,
                                   completion: @escaping () -> Void) -> Bool {
        let frame = renderWorker.beginFrame(.init(snapshot: snapshot, frameSlot: 0,
            buildsHiZPyramid: false, usesHiZVisibilityCulling: false))
        let plan = renderWorker.makeFramePlan(for: frame, capabilities: .init(postProcessReady: false,
            hasRasterTransparentMainItems: false, hasWeightedOITPipeline: false, usesMSAA: false))
        return renderWorker.submitFrameIfIdle(for: plan, body, completion: completion)
    }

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
