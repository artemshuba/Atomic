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
    /// Atmospheric distance fog applied in the forward pass (also affects raster stills). Sanitized
    /// on assignment; default disabled.
    public var fog: RendererFogSettings {
        didSet { fog = fog.sanitized() }
    }
    /// Participating media / volumetric light scattering. Sanitized on assignment; default disabled.
    public var volumetric: RendererVolumetricSettings {
        didSet { volumetric = volumetric.sanitized() }
    }
    /// Live raster bloom controls. Sanitized on assignment; defaults preserve the historical bloom.
    public var bloom: RendererBloomSettings {
        didSet { bloom = bloom.sanitized() }
    }
    /// Final-image color grading applied in the raster post pass. Sanitized on assignment; default
    /// identity/disabled.
    public var colorGrading: RendererColorGradeSettings {
        didSet { colorGrading = colorGrading.sanitized() }
    }
    /// Live raster screen-space ambient occlusion. Sanitized on assignment; default disabled.
    public var ambientOcclusion: RendererAmbientOcclusionSettings {
        didSet { ambientOcclusion = ambientOcclusion.sanitized() }
    }
    /// Realtime raster specular anti-aliasing. Sanitized on assignment; default enabled.
    public var specularAntialiasing: RendererSpecularAntialiasingSettings {
        didSet { specularAntialiasing = specularAntialiasing.sanitized() }
    }
    /// Realtime raster foreground mesh layer settings.
    public var foregroundLayer: RendererForegroundLayerSettings
    /// Optional shader-generated viewport grid settings.
    public var viewportGrid: RendererViewportGridSettings?
    /// Optional editor/helper overlay settings composited over the scene.
    public var viewportOverlays: RendererViewportOverlaySettings?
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
        didSet {
            let oldIdentifier = oldValue.map(ObjectIdentifier.init)
            let newIdentifier = environmentTexture.map(ObjectIdentifier.init)
            guard oldIdentifier != newIdentifier else { return }
            if environmentTexture == nil {
                environmentSourceURL = nil
                environmentSourceTextureIdentifier = nil
                environmentIBLPreparationState = .none
            } else {
                environmentIBLPreparationState = .preparing
            }
            environmentIBLPass.invalidatePreparedEnvironment()
        }
    }
    /// Directory used to cache generated IBL textures for the current environment.
    public var environmentCacheDirectory: URL? {
        didSet {
            guard oldValue != environmentCacheDirectory, environmentTexture != nil else { return }
            environmentIBLPreparationState = .preparing
            environmentIBLPass.invalidatePreparedEnvironment()
        }
    }
    public private(set) var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState = .none
    /// Intensity multiplier for environment lighting and background contribution.
    public var environmentIntensity: Float = 1.0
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
    public var shadowSettings: RendererShadowSettings {
        didSet {
            let previousMapSize = oldValue.mapSize
            let previousSpotMapSize = oldValue.spotShadowMapSize
            shadowSettings = shadowSettings.sanitized()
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
    public private(set) var stats = RendererStats()
    /// Selects the realtime raster colour-pipeline backend (forward → transparent → post → editor
    /// chrome). When true (the default), it is orchestrated through `RenderGraph`; set it to false to
    /// fall back to the classic inline sequence. The two are visually identical and within ~0.4% CPU
    /// of each other (validated by A/B profiling); the classic path is retained as an escape hatch and
    /// is slated for removal after a soak release. Realistic-preview is unaffected by this flag.
    public var useRenderGraph = true
    /// Encode live raster frames on the render worker when the host uses the completion-based render
    /// entry point (e.g. `SceneRuntime`/`RenderLoop`). Direct `render(scene:)` calls remain
    /// synchronous for source-compatible host behavior. Enabled by default; disable as an escape hatch
    /// while validating off-main rendering on a host app.
    public var usesAsyncRenderWorker = true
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
    public var wantsContinuousRendering: Bool {
        if renderWorker.hasAsyncFrameInFlight {
            return true
        }
        guard renderMode == .pathTracer else { return false }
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

    /// Sub-pixel jitter offset the megakernel applied for `sampleIndex`, fed to the MetalFX temporal
    /// scaler so it can resolve sub-pixel detail. Mirrors `preview_pixel_jitter`/`preview_halton` in
    /// PathTracer.metal exactly (Halton base 2/3, centered on the pixel) — keep the two in sync.
    nonisolated static func pathTracerJitterOffset(sampleIndex: Int) -> SIMD2<Float> {
        guard sampleIndex > 0 else { return .zero }
        func halton(_ index: Int, _ base: Int) -> Float {
            var result: Float = 0
            var fraction = 1 / Float(base)
            var value = index
            while value > 0 {
                result += Float(value % base) * fraction
                value /= base
                fraction /= Float(base)
            }
            return result
        }
        return SIMD2<Float>(halton(sampleIndex, 2) - 0.5, halton(sampleIndex, 3) - 0.5)
    }
    private static let maxLights = maxRasterForwardLights

    private struct ShadowStagePlan {
        var settings: RendererShadowSettings
        var pointLights: [MetalPointShadowPass.Light]
        var spotLights: [MetalSpotShadowPass.Light]
        var pointShadowSlices: [Int]
        var spotShadowSlices: [Int]
        var spotShadowNormalOffset: Float
        var needsShadowMeshes: Bool
        var cacheStaticShadows: Bool
    }

    /// Metal device used by all renderer resources.
    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    private let configuration: RenderConfiguration
    /// MSAA sample count for the live viewport (1 = disabled). The offscreen still render
    /// stays single-sample and relies on supersampling instead.
    private let sampleCount: Int

    private var downsamplePipeline: MTLRenderPipelineState?
    /// Depth-only raster pipeline that fills the chrome depth buffer with real scene-geometry depth in
    /// the path-tracer viewport, so editor chrome occludes against rasterized depth like the raster path.
    private var forwardDepthOnlyPipeline: MTLRenderPipelineState?
    private var pathTracerDepthTexture: MTLTexture?
    /// Single-sample depth resolved from the MSAA forward pass, so the post-resolve passes
    /// (selection mask/outline, wire, overlays) keep their single-sample pipelines and depth.
    private var resolvedDepthTexture: MTLTexture?
    /// Single-sample depth used only by the foreground layer after the world image is composed.
    private var foregroundDepthTexture: MTLTexture?
    /// Shader-readable forward depth target used as the conservative Hi-Z source. Under MSAA this keeps
    /// all samples so `MetalHiZPyramidPass` can max-resolve them instead of relying on sample0 depth.
    private var hiZForwardDepthTexture: MTLTexture?
    private static let maxFramesInFlight = 3
    private let framesInFlight = MetalFramesInFlight(maxFramesInFlight: MetalRenderer.maxFramesInFlight)

    private weak var view: MTKView?
    private var library: MTLLibrary?
    private var time: Float = 0.0
    private var lastFrameTimestamp: CFTimeInterval?
    private let sceneRenderCollector: SceneRenderCollector
    private let resourceCache: MetalResourceCache
    private let materialBinder: MetalMaterialBinder
    private let forwardPass: MetalForwardRenderPass
    private let shadowPass: MetalShadowPass
    private let pointShadowPass: MetalPointShadowPass
    private let spotShadowPass: MetalSpotShadowPass
    /// Snapshot of the active shadow configuration, refreshed each rendered frame for host diagnostics.
    public private(set) var shadowDiagnostics = ShadowDiagnostics()
    private let selectionOutlinePass: MetalSelectionOutlinePass
    private let selectionWirePass: MetalSelectionWirePass
    private let particlePass: MetalParticlePass
    private let screenSpaceReflectionPass: MetalScreenSpaceReflectionPass
    private let viewportOverlayPass: MetalViewportOverlayPass
    private let rasterPostProcessPass: MetalRasterPostProcessPass
    private let environmentIBLPass: MetalEnvironmentIBLPass
    private let hiZPyramidPass: MetalHiZPyramidPass
    private let hiZVisibilityPass: MetalHiZVisibilityPass
    private var hiZCandidateCountsBySlot = Array(repeating: 0, count: MetalRenderer.maxFramesInFlight)
    private var hiZCullingSignaturesBySlot: [MetalHiZVisibilityCullingSignature?] =
        Array(repeating: nil, count: MetalRenderer.maxFramesInFlight)
    private var hiZVisibilityCandidates: [GPUVisibilityCandidate] = []
    private var hiZCulledObjectIDScratch = Set<UInt64>()
    private let offscreenImageRenderer: MetalOffscreenImageRenderer
    private var environmentSourceURL: URL?
    private var environmentSourceTextureIdentifier: ObjectIdentifier?
    private let pathTracerCoordinator: MetalPathTracerCoordinator
    private let spatialUpscaler: MetalSpatialUpscaler
    private let temporalUpscaler: MetalTemporalUpscaler
    private var frameTiming = MetalFrameTiming()
    private let gpuFrameTime = MetalGPUFrameTimeStore()
    /// Wall-clock (CACurrentMediaTime) when the current path-traced convergence produced its first
    /// sample. Used to pace `.timeBudget`; `nil` while no convergence is in flight.
    private var pathTracerConvergenceStartedAt: CFTimeInterval?
    /// Backs the render-graph path's intermediate targets (e.g. the scene-colour texture). The graph
    /// declares transients with descriptors; this pool realises them as `MTLTexture`s and reuses them
    /// across frames. Unused by the classic path. See `useRenderGraph`.
    private let graphTransientPool: MetalTransientTexturePool
    private let renderWorker: MetalRenderWorker
    private let frameResourcePreparer: MetalFrameResourcePreparer
    
    /// Creates and configures a Metal renderer.
    public init(configuration: RenderConfiguration = RenderConfiguration()) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }
        
        self.device = device
        self.queue = commandQueue
        self.configuration = configuration
        // 4x MSAA where supported (universal on Apple silicon); fall back to no MSAA.
        self.sampleCount = device.supportsTextureSampleCount(4) ? 4 : 1
        let pathTracerMaximumDimension = max(32, configuration.pathTracerMaximumDimension)
        self.renderMode = configuration.renderMode
        self.pathTracerBackend = configuration.pathTracerBackend
        self.pathTracerMaximumDimensionStorage = pathTracerMaximumDimension
        self.debugViewMode = configuration.debugViewMode
        self.qualityPreset = configuration.qualityPreset
        self.pathTracerSettings = configuration.pathTracerSettings.sanitized()
        self.exposure = configuration.exposure
        self.toneMappingMode = configuration.toneMappingMode
        self.fog = configuration.fog.sanitized()
        self.volumetric = configuration.volumetric.sanitized()
        self.bloom = configuration.bloom.sanitized()
        self.colorGrading = configuration.colorGrading.sanitized()
        self.ambientOcclusion = configuration.ambientOcclusion.sanitized()
        self.specularAntialiasing = configuration.specularAntialiasing.sanitized()
        self.foregroundLayer = configuration.foregroundLayer
        self.viewportGrid = nil
        self.viewportOverlays = nil
        self.objectOutlines = nil
        self.shadowSettings = configuration.shadowSettings.sanitized()
        self.sceneRenderCollector = SceneRenderCollector(maxLights: Self.maxLights)
        self.resourceCache = MetalResourceCache(device: device)
        self.graphTransientPool = MetalTransientTexturePool(device: device)
        self.renderWorker = MetalRenderWorker(maxFramesInFlight: Self.maxFramesInFlight)
        self.materialBinder = MetalMaterialBinder(resourceCache: resourceCache)
        self.forwardPass = MetalForwardRenderPass(
            device: device,
            materialBinder: materialBinder,
            resourceCache: resourceCache
        )
        self.shadowPass = MetalShadowPass(device: device)
        self.pointShadowPass = MetalPointShadowPass(device: device)
        self.spotShadowPass = MetalSpotShadowPass(device: device, mapSize: self.shadowSettings.spotShadowMapSize)
        self.selectionOutlinePass = MetalSelectionOutlinePass(device: device)
        self.selectionWirePass = MetalSelectionWirePass(device: device)
        self.particlePass = MetalParticlePass(device: device)
        self.screenSpaceReflectionPass = MetalScreenSpaceReflectionPass(device: device)
        self.viewportOverlayPass = MetalViewportOverlayPass(device: device, frameSlotCount: Self.maxFramesInFlight)
        self.rasterPostProcessPass = MetalRasterPostProcessPass(device: device)
        self.environmentIBLPass = MetalEnvironmentIBLPass(device: device)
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
    }

    /// Sets the HDR/environment texture and optional source URL used for IBL cache identity.
    ///
    /// The texture may be equirectangular 2D or a `.typeCube` cubemap; the kind is auto-detected from
    /// `textureType` (see ``environmentTexture``). For an explicit, validated cube entry point use
    /// ``setEnvironmentCubemap(_:sourceURL:)``.
    public func setEnvironmentTexture(_ texture: MTLTexture?, sourceURL: URL?) {
        let previousSourceURL = environmentSourceURL
        let previousSourceTextureIdentifier = environmentSourceTextureIdentifier
        let newSourceTextureIdentifier = texture.map(ObjectIdentifier.init)
        environmentTexture = texture
        environmentSourceURL = sourceURL
        environmentSourceTextureIdentifier = newSourceTextureIdentifier
        if texture == nil {
            environmentIBLPreparationState = .none
        } else if previousSourceTextureIdentifier != newSourceTextureIdentifier || previousSourceURL != sourceURL {
            environmentIBLPreparationState = .preparing
            if previousSourceTextureIdentifier == newSourceTextureIdentifier {
                environmentIBLPass.invalidatePreparedEnvironment()
            }
        }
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
        forwardDepthOnlyPipeline = try MetalPipelineFactory.makeForwardDepthOnlyPipelineState(
            device: device,
            library: lib
        )
        try rasterPostProcessPass.configure(library: lib, colorPixelFormat: configuration.colorPixelFormat)
        try shadowPass.configure(library: lib)
        try pointShadowPass.configure(library: lib)
        try spotShadowPass.configure(library: lib)
        try environmentIBLPass.configure(library: lib)
        particlePass.configure(library: lib)
        try screenSpaceReflectionPass.configure(library: lib, sceneColorPixelFormat: configuration.colorPixelFormat)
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

    /// Notifies the renderer that the drawable size changed.
    public func updateDrawableSize(to size: CGSize) {
        selectionOutlinePass.updateDrawableSize(to: size)
        updateResolvedDepthTexture(to: size)
        updateForegroundDepthTexture(to: size)
        hiZForwardDepthTexture = nil
    }

    @discardableResult
    private func updatePathTracerDepthTexture(to size: CGSize) -> MTLTexture? {
        guard size.width > 0, size.height > 0 else {
            pathTracerDepthTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0 else {
            pathTracerDepthTexture = nil
            return nil
        }
        guard pathTracerDepthTexture?.width != width || pathTracerDepthTexture?.height != height else {
            return pathTracerDepthTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget]
        pathTracerDepthTexture = device.makeTexture(descriptor: descriptor)
        return pathTracerDepthTexture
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

    /// Clears cached GPU resources and resets transient render state.
    public func clearResourceCache() {
        resourceCache.clear()
        pathTracerCoordinator.reset()
        spatialUpscaler.reset()
        temporalUpscaler.reset()
        rasterPostProcessPass.reset()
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
        frameStats.meshBufferCacheCount = resourceCache.meshBufferCacheCount
        frameStats.textureResourceCacheCount = resourceCache.textureResourceCacheCount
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
        // Track when the current path-traced convergence began so `.timeBudget` can pace by wall-clock.
        // Sample 1 is a fresh convergence (camera/scene changed → accumulation reset); 0 means no
        // preview, so there is no window to time.
        if frameStats.pathTracerSampleCount <= 1 {
            pathTracerConvergenceStartedAt = frameStats.pathTracerSampleCount == 1 ? frameEnd : nil
        }
        stats = frameStats
    }

    private func prepareEnvironmentIBLIfNeeded() {
        let sourceURL: URL?
        if let environmentTexture,
           let environmentSourceTextureIdentifier,
           ObjectIdentifier(environmentTexture) == environmentSourceTextureIdentifier {
            sourceURL = environmentSourceURL
        } else {
            sourceURL = nil
        }

        environmentIBLPreparationState = environmentIBLPass.build(
            from: environmentTexture,
            sourceURL: sourceURL,
            cacheDirectory: environmentCacheDirectory,
            commandQueue: queue
        )
    }

    private func forwardEnvironmentBindings() -> MetalForwardRenderPass.EnvironmentBindings {
        // A `.typeCube` environment is sampled directly by the sky pass; any other texture type is
        // treated as an equirectangular lat-long source. IBL (irradiance/prefiltered) is built from
        // either kind, so the lit-geometry bindings are identical regardless of source.
        let isCube = environmentTexture?.textureType == .typeCube
        return MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: isCube ? nil : environmentTexture,
            environmentCubeTexture: isCube ? environmentTexture : nil,
            environmentIsCube: isCube,
            intensity: environmentIntensity,
            irradianceTexture: environmentIBLPass.irradianceTexture,
            prefilteredTexture: environmentIBLPass.prefilteredTexture,
            brdfLUTTexture: environmentIBLPass.brdfLUTTexture,
            hasDiffuseIBL: environmentIBLPass.hasDiffuseIBL,
            hasSpecularIBL: environmentIBLPass.hasSpecularIBL,
            maxSpecularMip: environmentIBLPass.maxSpecularMip
        )
    }

    private func forwardShadowBindings(
        pointShadowSlices: [Int] = [],
        spotShadowSlices: [Int] = [],
        spotShadowNormalOffset: Float = 0
    ) -> MetalForwardRenderPass.ShadowBindings {
        MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: shadowPass.depthTexture,
            pointShadowCubeArray: pointShadowPass.cubeArray,
            pointShadowSlices: pointShadowSlices,
            spotShadowDepthArray: spotShadowPass.depthArray,
            spotShadowSlices: spotShadowSlices,
            spotShadowViewProjections: spotShadowPass.sliceViewProjections,
            spotShadowTexelSize: spotShadowPass.texelSize,
            spotShadowNormalOffset: spotShadowNormalOffset
        )
    }

    private func forwardShadowBindings(for shadowStage: ShadowStagePlan) -> MetalForwardRenderPass.ShadowBindings {
        forwardShadowBindings(
            pointShadowSlices: shadowStage.pointShadowSlices,
            spotShadowSlices: shadowStage.spotShadowSlices,
            spotShadowNormalOffset: shadowStage.spotShadowNormalOffset
        )
    }

    private func forwardRenderOptions() -> MetalForwardRenderPass.RenderOptions {
        forwardRenderOptions(from: forwardRenderSettingsSnapshot())
    }

    private func forwardRenderOptions(from settings: RenderFrameSettingsSnapshot) -> MetalForwardRenderPass.RenderOptions {
        MetalForwardRenderPass.RenderOptions(
            debugViewMode: settings.debugViewMode,
            exposure: settings.exposure,
            toneMappingMode: settings.toneMappingMode,
            fog: settings.fog,
            volumetric: settings.volumetric,
            specularAntialiasing: settings.specularAntialiasing,
            foregroundLayer: settings.foregroundLayer,
            shadowSettings: settings.shadowSettings,
            viewportGrid: settings.viewportGrid,
            isWireframeModeEnabled: settings.isWireframeModeEnabled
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
                layerMode: .opaqueOnly,
                sampleCount: 1)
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
        RenderFrameSettingsSnapshot(
            debugViewMode: debugViewMode,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            fog: fog,
            volumetric: volumetric,
            bloom: bloom,
            colorGrading: colorGrading,
            ambientOcclusion: ambientOcclusion,
            specularAntialiasing: specularAntialiasing,
            foregroundLayer: foregroundLayer,
            shadowSettings: shadowSettings,
            viewportGrid: viewportGrid,
            viewportOverlays: viewportOverlays,
            objectOutlines: objectOutlines,
            isWireframeModeEnabled: isWireframeModeEnabled
        )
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
        renderFrame(scene: scene, cameraOverride: cameraOverride, allowsAsyncWorkerSubmission: false) {}
    }

    /// Renders one live frame and calls `completion` after presentation work is queued.
    public func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping () -> Void) {
        renderFrame(scene: scene, cameraOverride: cameraOverride, allowsAsyncWorkerSubmission: true, completion: completion)
    }

    private func renderFrame(
        scene: Scene,
        cameraOverride: Node?,
        allowsAsyncWorkerSubmission: Bool,
        completion: @MainActor @escaping () -> Void
    ) {
        let usesAsyncWorkerSubmission = allowsAsyncWorkerSubmission && usesAsyncRenderWorker
        let frameStart = CACurrentMediaTime()
        let previousStats = stats
        var frameStats = RendererStats(
            frameIndex: stats.frameIndex + 1,
            framesPerSecond: previousStats.framesPerSecond
        )
        var finishesAsynchronously = false
        var publishesFrameStats = true
        defer {
            if !finishesAsynchronously {
                if publishesFrameStats {
                    finalizeFrameStats(&frameStats, previousStats: previousStats, frameStart: frameStart)
                }
                completion()
            }
        }

        guard let cameraNode = cameraOverride ?? scene.activeCamera,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            if previousStats.frameIndex.isMultiple(of: 120) {
                Self.logger.warning(
                    "Skipping frame without camera override='\(cameraOverride?.name ?? "nil", privacy: .public)' sceneActiveCamera='\(scene.activeCamera?.name ?? "nil", privacy: .public)'"
                )
            }
            frameStats.frameStatus = .skippedNoActiveCamera
            return
        }

        guard forwardPass.isReady else {
            frameStats.frameStatus = .skippedRendererNotReady
            return
        }

        guard !usesAsyncWorkerSubmission || !renderWorker.hasAsyncFrameInFlight else {
            // The render loop may tick again while the previous async frame is still encoding.
            // Coalesce that request without publishing a synthetic "not ready" frame: replacing the
            // last real stats row makes diagnostics flicker and can cause SwiftUI overlay churn.
            publishesFrameStats = false
            return
        }

        // Advance shader time by real elapsed time so it is frame-rate independent.
        if let lastFrameTimestamp {
            time += Float(min(max(frameStart - lastFrameTimestamp, 0), 0.1))
        }
        lastFrameTimestamp = frameStart

        let viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
        let vp = viewProjectionMatrix.metalSIMD
        let cameraPosition = cameraNode.worldPosition
        sceneRenderCollector.cullsLightsOutsideFrustum = cullsLightsOutsideFrustum
        sceneRenderCollector.useSpatialIndex = useSpatialIndex
        // Only the path-tracer path consumes `sceneItems`; the realtime raster path draws from
        // `renderItems`, so skip building the full pre-cull set otherwise (big per-frame ARC saving).
        sceneRenderCollector.collectsSceneItems = renderMode == .pathTracer
        let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        frameStats.visitedNodeCount = submission.visitedNodeCount
        frameStats.culledMeshCount = submission.culledMeshCount
        frameStats.sceneVertexCount = submission.sceneVertexCount
        frameStats.sceneTriangleCount = submission.sceneTriangleCount
        frameStats.lightCount = submission.lights.count

        if renderMode == .pathTracer {
            renderPathTracerPreview(submission: submission, camera: camera, stats: &frameStats)
            return
        }

        let drawableWaitStart = CACurrentMediaTime()
        guard let drawable = view?.currentDrawable,
              let rpd = view?.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer()
        else {
            frameStats.frameStatus = .skippedDrawableUnavailable
            return
        }
        frameStats.cpuDrawableWaitTimeSeconds += CACurrentMediaTime() - drawableWaitStart

        // Every path past this point must commit `cmd` so the completion handler
        // releases the acquired frame slot.
        let frameThrottleStart = CACurrentMediaTime()
        let frameSlot = framesInFlight.beginFrame()
        frameStats.cpuFrameThrottleTimeSeconds += CACurrentMediaTime() - frameThrottleStart
        let framesInFlight = self.framesInFlight
        let gpuFrameTime = self.gpuFrameTime
        cmd.addCompletedHandler { completedBuffer in
            gpuFrameTime.record(seconds: completedBuffer.gpuEndTime - completedBuffer.gpuStartTime)
            framesInFlight.signalFrameCompleted()
        }

        let drawableSize = view?.drawableSize ?? .zero
        let capturedRasterFrameSnapshot = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            settings: forwardRenderSettingsSnapshot(),
            target: forwardRenderTargetSnapshot(drawableSize: drawableSize),
            time: time
        )
        let usesHiZCullingThisFrame = usesHiZVisibilityCulling && useRenderGraph
        let workerFrame = renderWorker.beginFrame(MetalRenderWorker.FrameInput(
            snapshot: capturedRasterFrameSnapshot,
            frameSlot: frameSlot,
            usesRenderGraph: useRenderGraph,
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
        let hiZCullingSignature: MetalHiZVisibilityCullingSignature?
        let hiZCulledObjectIDs: Set<UInt64>?
        if usesHiZCullingThisFrame {
            let currentHiZSignature = MetalHiZVisibilityCullingGate.makeSignature(
                snapshot: rasterFrameSnapshot,
                viewProjectionMatrix: viewProjectionMatrix
            )
            hiZCullingSignature = currentHiZSignature
            let previousHiZCandidateCount = hiZCandidateCountsBySlot.indices.contains(frameSlot)
                ? hiZCandidateCountsBySlot[frameSlot]
                : 0
            let previousHiZSignature = hiZCullingSignaturesBySlot.indices.contains(frameSlot)
                ? hiZCullingSignaturesBySlot[frameSlot]
                : nil
            let canConsumeHiZCulling = MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
                isEnabled: true,
                previousSignature: previousHiZSignature,
                currentSignature: currentHiZSignature
            )
            if canConsumeHiZCulling && previousHiZCandidateCount > 0 {
                hiZVisibilityPass.fillOccludedObjectIDs(
                    frameSlot: frameSlot,
                    candidateCount: previousHiZCandidateCount,
                    into: &hiZCulledObjectIDScratch
                )
                hiZCulledObjectIDs = hiZCulledObjectIDScratch.isEmpty ? nil : hiZCulledObjectIDScratch
            } else {
                hiZCulledObjectIDScratch.removeAll(keepingCapacity: true)
                hiZCulledObjectIDs = nil
            }
        } else {
            hiZCullingSignature = nil
            hiZCulledObjectIDScratch.removeAll(keepingCapacity: true)
            hiZCulledObjectIDs = nil
        }
        if hiZCandidateCountsBySlot.indices.contains(frameSlot) {
            hiZCandidateCountsBySlot[frameSlot] = 0
            hiZCullingSignaturesBySlot[frameSlot] = nil
        }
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
        let postProcessReady = rasterPostProcessPass.isReady
        let hasWeightedOITPipeline = forwardPass.transparentWeightedOITPipelineForRenderPass() != nil
        let useMSAA = sampleCount > 1 && forwardPass.hasMultisamplePipeline && resolvedDepthTexture != nil
        let framePlan = renderWorker.makeFramePlan(
            for: workerFrame,
            capabilities: MetalRenderWorker.FrameCapabilities(
                postProcessReady: postProcessReady,
                hasRasterTransparentMainItems: hasRasterTransparentMainItems,
                hasWeightedOITPipeline: hasWeightedOITPipeline,
                usesMSAA: useMSAA
            )
        )
        // The raster post pass's own intermediate targets back the classic path only. The graph path
        // owns its intermediates in the transient pool, so it does not allocate these here — that
        // avoids a transitional double-allocation in graph mode.
        let rasterSceneColorTexture = framePlan.allocatesClassicSceneColorTarget
            ? rasterPostProcessPass.sceneColorTarget(to: drawableSize, pixelFormat: configuration.colorPixelFormat)
            : nil
        let refractionSourceTexture = framePlan.allocatesClassicRefractionSourceTarget
            ? rasterPostProcessPass.refractionSourceTarget(to: drawableSize, pixelFormat: configuration.colorPixelFormat)
            : nil
        let weightedOITTargets = framePlan.allocatesClassicWeightedOITTargets
            ? rasterPostProcessPass.weightedOITTargets(to: drawableSize)
            : nil
        // Effect decisions: the classic path keys off whether its textures actually allocated; the
        // graph path keys off availability (its textures are realised from the pool after compile).
        let usesRefractionSplit: Bool
        let usesWeightedOIT: Bool
        if framePlan.usesRenderGraph {
            usesRefractionSplit = framePlan.wantsRefractionSplit
            usesWeightedOIT = framePlan.wantsWeightedOIT
        } else {
            usesRefractionSplit = rasterSceneColorTexture != nil && refractionSourceTexture != nil
            usesWeightedOIT = usesRefractionSplit && weightedOITTargets != nil && hasWeightedOITPipeline
        }

        rpd.colorAttachments[0].clearColor = clearColor(for: submission.environment.background)

        // MTKView gives an MSAA colour + depth attachment (auto-resolving colour to the
        // drawable). We additionally resolve the depth into a single-sample texture so the
        // post-resolve passes (raster bloom, selection mask/outline, wire, overlays) depth-test
        // against a matching texture. Raster bloom resolves scene colour to an intermediate
        // texture first, then composites into the drawable before editor chrome.
        let runsHiZPyramid = framePlan.runsHiZPyramid
        let runsHiZVisibility = framePlan.runsHiZVisibility
        let needsHiZDepthSource = framePlan.needsHiZDepthSource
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
        if let rasterSceneColorTexture {
            if useMSAA {
                rpd.colorAttachments[0].storeAction = .multisampleResolve
                rpd.colorAttachments[0].resolveTexture = rasterSceneColorTexture
            } else {
                rpd.colorAttachments[0].texture = rasterSceneColorTexture
                rpd.colorAttachments[0].resolveTexture = nil
                rpd.colorAttachments[0].storeAction = .store
            }
        }
        if useMSAA {
            rpd.depthAttachment.storeAction = .storeAndMultisampleResolve
            rpd.depthAttachment.resolveTexture = resolvedDepthTexture
            rpd.depthAttachment.depthResolveFilter = .sample0
        } else {
            rpd.depthAttachment.storeAction = .store
        }
        let postForwardDepth = useMSAA ? resolvedDepthTexture : rpd.depthAttachment.texture
        guard let forwardPipeline = forwardPass.pipelineForRenderPass(useMSAA: useMSAA) else {
            frameStats.frameStatus = .skippedRendererNotReady
            cmd.commit()
            return
        }

        // Rebuild or restore the IBL maps if the HDR environment changed (cheap no-op otherwise).
        prepareEnvironmentIBLIfNeeded()

        // Shadows + frame uniforms are built per backend below: the classic path runs them inline
        // before its forward pass, the graph path runs them in a dedicated "shadows" node (they must
        // precede the colour passes because spot view-projections are uploaded into FrameUniforms).
        if framePlan.usesRenderGraph {
            // Render-graph orchestration of the realtime raster colour pipeline (forward + sky ->
            // transparent/refraction OIT -> raster post -> editor chrome). Built inline so the pass
            // nodes capture the locals prepared above; the graph orders them by their declared
            // resource reads/writes and runs them in compiled order.
            //
            // The colour pipeline's intermediate targets (scene colour, refraction source, weighted-OIT
            // accumulation/revealage) are owned by the graph's transient pool: each is declared as a
            // transient with a descriptor, the graph is compiled, the pool realises the planned slots,
            // and the textures are bound before the pass closures run. In graph mode prep does not
            // allocate the raster post pass's own copies, so there is no double-allocation.
            var pipelineFailure: RendererFrameStatus?
            let sceneColorActive = framePlan.sceneColorActive
            var graphSceneColor: MTLTexture?
            var graphRefraction: MTLTexture?
            // GPU-built per-tile light lists (when useGPULightTiling); computed once in the forward
            // node before its render encoder, reused by the transparent node. nil -> CPU tiling.
            var graphLightTiles: MetalForwardRenderPass.ForwardLightTileBindings?
            var graphOITTargets: MetalRasterPostProcessPass.WeightedOITTargets?

            let graph = RenderGraph()
            let drawableResource = graph.importResource("drawable")
            let graphWidth = rasterFrameSnapshot.target.width
            let graphHeight = rasterFrameSnapshot.target.height
            let drawsForegroundLayer = hasForegroundLayerItems(in: rasterFrameSnapshot)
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
            let sceneColorResource: RenderGraph.ResourceHandle? = sceneColorActive
                ? graph.declareTransient("sceneColor", descriptor: transientDescriptor(configuration.colorPixelFormat, [.renderTarget, .shaderRead]))
                : nil
            let refractionResource: RenderGraph.ResourceHandle? = usesRefractionSplit
                ? graph.declareTransient("refractionSource", descriptor: transientDescriptor(configuration.colorPixelFormat, [.shaderRead]))
                : nil
            let oitAccumulationResource: RenderGraph.ResourceHandle? = usesWeightedOIT
                ? graph.declareTransient("oitAccumulation", descriptor: transientDescriptor(.rgba16Float, [.renderTarget, .shaderRead]))
                : nil
            let oitRevealageResource: RenderGraph.ResourceHandle? = usesWeightedOIT
                ? graph.declareTransient("oitRevealage", descriptor: transientDescriptor(.r8Unorm, [.renderTarget, .shaderRead]))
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
            var forwardEnvironment: MetalForwardRenderPass.EnvironmentBindings! = nil
            var forwardShadows: MetalForwardRenderPass.ShadowBindings! = nil
            var forwardOptions: MetalForwardRenderPass.RenderOptions! = nil
            var frameU: GPUFrameUniforms! = nil

            graph.addPass("shadows", writes: [shadowMapsResource]) { [self] in
                guard pipelineFailure == nil else { return }
                encodeShadows(
                    snapshot: rasterFrameSnapshot,
                    shadowFrame: shadowFrame,
                    shadowStage: shadowStage,
                    commandBuffer: cmd,
                    stats: &frameStats
                )
                forwardEnvironment = forwardEnvironmentBindings()
                forwardShadows = forwardShadowBindings(for: shadowStage)
                forwardOptions = forwardRenderOptions(from: rasterFrameSnapshot.settings)
                frameU = forwardPass.makeFrameUniforms(
                    snapshot: rasterFrameSnapshot, viewProjection: vp, cameraPosition: cameraPosition,
                    time: rasterFrameSnapshot.time,
                    shadowFrame: shadowFrame, environment: forwardEnvironment, shadows: forwardShadows, options: forwardOptions
                )
            }

            let forwardWrites = [forwardTarget, forwardDepthResource]
                + (sceneColorResource == nil ? [worldColorCompleteResource] : [])
            graph.addPass("forward", reads: [shadowMapsResource], writes: forwardWrites) { [self] in
                guard pipelineFailure == nil else { return }
                // GPU light tiling (opt-in): build the per-tile light lists via a compute pass on cmd
                // before the forward render encoder; the transparent node reuses the same bindings.
                if useGPULightTiling, graphLightTiles == nil {
                    graphLightTiles = forwardPass.computeForwardLightTilesGPU(
                        snapshot: rasterFrameSnapshot,
                        viewProjection: vp,
                        viewportSize: drawableSize,
                        commandBuffer: cmd
                    )
                    frameStats.usedGPULightTiling = graphLightTiles != nil
                }
                if sceneColorActive {
                    guard let graphSceneColor else {
                        pipelineFailure = .skippedDrawableUnavailable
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
                    pipelineFailure = .skippedDrawableUnavailable
                    return
                }
                forwardPass.drawSkyIfNeeded(
                    sceneEnvironment: submission.environment,
                    environment: forwardEnvironment,
                    frameUniforms: frameU,
                    viewProjection: viewProjectionMatrix,
                    cameraPosition: cameraPosition,
                    encoder: enc
                )
                // frameU is an IUO captured var (assigned by the shadows node); take a local for the
                // inout call, then write it back so the transparent node sees this pass's mutations.
                var forwardFrameU = frameU!
                forwardPass.encodeForwardPass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &forwardFrameU,
                    pipeline: forwardPipeline,
                    transparentPipeline: forwardPass.transparentPipelineForRenderPass(useMSAA: useMSAA),
                    viewportSize: drawableSize,
                    drawsViewportGrid: true,
                    environment: forwardEnvironment,
                    shadows: forwardShadows,
                    options: forwardOptions,
                    encoder: enc,
                    stats: &frameStats,
                    layerMode: usesRefractionSplit ? .opaqueOnly : .all,
                    precomputedTileBindings: graphLightTiles,
                    hiZCulledObjectIDs: hiZCulledObjectIDs,
                    sampleCount: useMSAA ? sampleCount : 1
                )
                frameU = forwardFrameU
                particlePass.encode(
                    batches: rasterFrameSnapshot.particleBatches,
                    frameUniforms: forwardFrameU,
                    cameraRight: rasterFrameSnapshot.camera.right,
                    cameraUp: rasterFrameSnapshot.camera.up,
                    colorFormat: configuration.colorPixelFormat,
                    depthFormat: .depth32Float,
                    sampleCount: useMSAA ? sampleCount : 1,
                    resourceCache: resourceCache,
                    stats: &frameStats,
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
                    guard pipelineFailure == nil else { return }
                    hiZPyramidPass.build(source: hizDepth, commandBuffer: cmd)
                    frameStats.hizPyramidWidth = hiZPyramidPass.width
                    frameStats.hizPyramidHeight = hiZPyramidPass.height
                    frameStats.hizPyramidMipCount = hiZPyramidPass.mipCount
                }

                if runsHiZVisibility {
                    // Classify each frustum-visible render item against the pyramid (visible /
                    // occluded / unknown) on the GPU. Ordered after hizBuild (reads the pyramid);
                    // imported output so the compiler keeps it. This only runs when culling consumes
                    // previous-frame visibility; standalone pyramid builds stay cheap otherwise.
                    let hizVisibilityResource = graph.importResource("hizVisibility")
                    graph.addPass("hizVisibility", reads: [hizPyramidResource], writes: [hizVisibilityResource]) { [self] in
                        guard pipelineFailure == nil, let pyramid = hiZPyramidPass.pyramidTexture else { return }
                        let projector = ScreenSpaceProjector(
                            viewProjectionMatrix: viewProjectionMatrix,
                            width: hiZPyramidPass.width, height: hiZPyramidPass.height)
                        MetalHiZVisibilityPass.fillCandidates(
                            snapshot: rasterFrameSnapshot, projector: projector,
                            width: hiZPyramidPass.width, height: hiZPyramidPass.height,
                            into: &hiZVisibilityCandidates)
                        hiZVisibilityPass.classify(
                            candidates: hiZVisibilityCandidates, pyramid: pyramid,
                            mip0Width: hiZPyramidPass.width, mip0Height: hiZPyramidPass.height,
                            mipCount: hiZPyramidPass.mipCount, frameSlot: frameSlot, commandBuffer: cmd)
                        if hiZCandidateCountsBySlot.indices.contains(frameSlot) {
                            hiZCandidateCountsBySlot[frameSlot] = hiZVisibilityCandidates.count
                            hiZCullingSignaturesBySlot[frameSlot] = hiZCullingSignature
                        }
                        frameStats.hizVisibleCount = Int(hiZVisibilityPass.lastCounts.visible)
                        frameStats.hizOccludedCount = Int(hiZVisibilityPass.lastCounts.occluded)
                        frameStats.hizUnknownCount = Int(hiZVisibilityPass.lastCounts.unknown)
                    }
                }
            }

            if usesRefractionSplit,
               let sceneColorResource,
               let refractionResource {
                let transparentWrites = [sceneColorResource, refractionResource]
                    + [oitAccumulationResource, oitRevealageResource].compactMap { $0 }
                graph.addPass("transparent", reads: [sceneColorResource], writes: transparentWrites) { [self] in
                    guard pipelineFailure == nil else { return }
                    guard let graphSceneColor,
                    let graphRefraction,
                    rasterPostProcessPass.copySceneColorToRefractionSource(
                        sceneColorTexture: graphSceneColor,
                        refractionSourceTexture: graphRefraction,
                        commandBuffer: cmd
                    ),
                    let singleSamplePipeline = forwardPass.singleSamplePipeline,
                    let postForwardDepth,
                    let transparentPipeline = usesWeightedOIT
                        ? forwardPass.transparentWeightedOITPipelineForRenderPass()
                        : forwardPass.transparentPipelineForRenderPass(useMSAA: false) else {
                        pipelineFailure = .skippedDrawableUnavailable
                        return
                    }

                    let transparentDescriptor: MTLRenderPassDescriptor
                    if usesWeightedOIT, let graphOITTargets {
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
                        pipelineFailure = .skippedDrawableUnavailable
                        return
                    }

                    var transparentFrameU = frameU!
                    forwardPass.encodeForwardPass(
                        snapshot: rasterFrameSnapshot,
                        frameUniforms: &transparentFrameU,
                        pipeline: usesWeightedOIT ? transparentPipeline : singleSamplePipeline,
                        transparentPipeline: transparentPipeline,
                        viewportSize: drawableSize,
                        drawsViewportGrid: false,
                        environment: forwardEnvironment,
                        shadows: forwardShadows,
                        options: forwardOptions,
                        encoder: transparentEncoder,
                        stats: &frameStats,
                        layerMode: .transparentOnly,
                        refractionTexture: graphRefraction,
                        precomputedTileBindings: graphLightTiles,
                        sampleCount: 1,
                        usesWeightedOIT: usesWeightedOIT
                    )
                    frameU = transparentFrameU
                    transparentEncoder.endEncoding()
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
                        guard pipelineFailure == nil, let graphSceneColor else { return }
                        var ssrFrameUniforms = frameU!
                        encodeScreenSpaceReflections(
                            snapshot: rasterFrameSnapshot,
                            frameUniforms: &ssrFrameUniforms,
                            colorTexture: graphSceneColor,
                            width: graphWidth,
                            height: graphHeight,
                            viewProjection: viewProjectionMatrix,
                            cameraPosition: cameraPosition,
                            environment: forwardEnvironment,
                            shadows: forwardShadows,
                            options: forwardOptions,
                            commandBuffer: cmd,
                            stats: &frameStats)
                    }
                }

                let postReads = [sceneColorResource]
                    + [oitAccumulationResource, oitRevealageResource].compactMap { $0 }
                graph.addPass("post", reads: postReads, writes: [drawableResource, worldColorCompleteResource]) { [self] in
                    guard pipelineFailure == nil else { return }
                    guard let graphSceneColor else {
                        pipelineFailure = .skippedDrawableUnavailable
                        return
                    }
                    if !rasterPostProcessPass.render(
                        sceneColorTexture: graphSceneColor,
                        drawableTexture: drawable.texture,
                        weightedOITTargets: usesWeightedOIT ? graphOITTargets : nil,
                        depthTexture: rasterPostDepthTexture,
                        postUniforms: GPURasterPostUniforms(
                            tintAndSaturation: rasterFrameSnapshot.settings.colorGrading.gpuTintAndSaturation,
                            gradeParams: rasterFrameSnapshot.settings.colorGrading.gpuParams,
                            aoParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuParams,
                            bloomParams: rasterFrameSnapshot.settings.bloom.gpuParams,
                            bloomOptions: rasterFrameSnapshot.settings.bloom.gpuOptions
                        ),
                        commandBuffer: cmd
                    ) {
                        pipelineFailure = .skippedDrawableUnavailable
                    }
                }
            }

            if drawsForegroundLayer, let foregroundCompleteResource {
                graph.addPass("foreground", reads: [worldColorCompleteResource], writes: [drawableResource, foregroundCompleteResource]) { [self] in
                    guard pipelineFailure == nil else { return }
                    guard encodeForegroundLayer(
                        snapshot: rasterFrameSnapshot,
                        frameUniforms: frameU,
                        drawableTexture: drawable.texture,
                        drawableSize: drawableSize,
                        environment: forwardEnvironment,
                        shadows: forwardShadows,
                        options: forwardOptions,
                        precomputedTileBindings: graphLightTiles,
                        commandBuffer: cmd,
                        stats: &frameStats
                    ) else {
                        pipelineFailure = .skippedDrawableUnavailable
                        return
                    }
                }
            }

            let chromeInputResource = foregroundCompleteResource ?? worldColorCompleteResource
            graph.addPass("editorChrome", reads: [chromeInputResource], writes: [drawableResource]) { [self] in
                guard pipelineFailure == nil else { return }
                encodeEditorChrome(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: frameU,
                    viewProjectionMatrix: viewProjectionMatrix,
                    drawableTexture: drawable.texture,
                    depthTexture: postForwardDepth,
                    drawableSize: drawableSize,
                    frameSlot: frameSlot,
                    commandBuffer: cmd,
                    stats: &frameStats
                )
            }

            // Compile first so the transient pool can realise the planned slots, then bind the
            // graph-owned intermediate textures before executing the pass closures.
            do {
                let plan = try graph.compile()
                let slotTextures = graphTransientPool.textures(for: plan.slotDescriptors)
                if !plan.slotDescriptors.isEmpty && slotTextures == nil {
                    frameStats.frameStatus = .skippedDrawableUnavailable
                    cmd.commit()
                    return
                }
                func resolve(_ handle: RenderGraph.ResourceHandle?) -> MTLTexture? {
                    guard let handle,
                          let slot = plan.transientSlots[handle],
                          let slotTextures,
                          slot < slotTextures.count else { return nil }
                    return slotTextures[slot]
                }
                graphSceneColor = resolve(sceneColorResource)
                graphRefraction = resolve(refractionResource)
                if let accumulation = resolve(oitAccumulationResource),
                   let revealage = resolve(oitRevealageResource) {
                    graphOITTargets = MetalRasterPostProcessPass.WeightedOITTargets(
                        accumulationTexture: accumulation,
                        revealageTexture: revealage
                    )
                }
                func finishGraphFrame() {
                    if let pipelineFailure {
                        frameStats.frameStatus = pipelineFailure
                        cmd.commit()
                        return
                    }

                    resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs)
                    resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &frameStats)
                    selectionWirePass.pruneBufferCache(retaining: submission.activeMeshIDs)

                    frameStats.usedRenderGraph = true
                    frameStats.didRenderFrame = true
                    frameStats.frameStatus = .rendered
                    cmd.present(drawable)
                    cmd.commit()
                }

                if usesAsyncWorkerSubmission {
                    let didSchedule = renderWorker.submitFrameIfIdle(
                        for: framePlan,
                        {
                            self.resourceCache.uploadBuffers(for: meshUploadRequests, stats: &frameStats)
                            graph.execute(plan)
                        },
                        completion: { [self] in
                            finishGraphFrame()
                            self.finalizeFrameStats(
                                &frameStats,
                                previousStats: previousStats,
                                frameStart: frameStart
                            )
                            completion()
                        }
                    )
                    guard didSchedule else {
                        frameStats.frameStatus = .skippedRendererNotReady
                        cmd.commit()
                        return
                    }
                    finishesAsynchronously = true
                    return
                }

                renderWorker.encodeFrame(for: framePlan) {
                    self.resourceCache.uploadBuffers(for: meshUploadRequests, stats: &frameStats)
                    graph.execute(plan)
                }
                finishGraphFrame()
                return
            } catch {
                pipelineFailure = .skippedDrawableUnavailable
            }

            if let pipelineFailure {
                frameStats.frameStatus = pipelineFailure
                cmd.commit()
            }
            return
        }

        // Classic path: spot-light perspective shadows must be resolved before the frame uniforms are
        // built (each spot's view-projection is uploaded in FrameUniforms.spotShadowViewProj).
        var classicFailure: RendererFrameStatus?
        func encodeClassicFrame() {
            encodeShadows(
                snapshot: rasterFrameSnapshot,
                shadowFrame: shadowFrame,
                shadowStage: shadowStage,
                commandBuffer: cmd,
                stats: &frameStats
            )
            let forwardEnvironment = forwardEnvironmentBindings()
            let forwardShadows = forwardShadowBindings(for: shadowStage)
            let forwardOptions = forwardRenderOptions(from: rasterFrameSnapshot.settings)
            var frameU = forwardPass.makeFrameUniforms(
                snapshot: rasterFrameSnapshot,
                viewProjection: vp,
                cameraPosition: cameraPosition,
                time: rasterFrameSnapshot.time,
                shadowFrame: shadowFrame,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions
            )

            guard let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
                classicFailure = .skippedDrawableUnavailable
                return
            }

            // The procedural sky fills the background before geometry (depth writes off), so the
            // scene draws over it where it exists and the sky shows through everywhere else.
            forwardPass.drawSkyIfNeeded(
                sceneEnvironment: submission.environment,
                environment: forwardEnvironment,
                frameUniforms: frameU,
                viewProjection: viewProjectionMatrix,
                cameraPosition: cameraPosition,
                encoder: enc
            )

            forwardPass.encodeForwardPass(
                snapshot: rasterFrameSnapshot,
                frameUniforms: &frameU,
                pipeline: forwardPipeline,
                transparentPipeline: forwardPass.transparentPipelineForRenderPass(useMSAA: useMSAA),
                viewportSize: drawableSize,
                drawsViewportGrid: true,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                encoder: enc,
                stats: &frameStats,
                layerMode: usesRefractionSplit ? .opaqueOnly : .all,
                sampleCount: useMSAA ? sampleCount : 1
            )
            particlePass.encode(
                batches: rasterFrameSnapshot.particleBatches,
                frameUniforms: frameU,
                cameraRight: rasterFrameSnapshot.camera.right,
                cameraUp: rasterFrameSnapshot.camera.up,
                colorFormat: configuration.colorPixelFormat,
                depthFormat: .depth32Float,
                sampleCount: useMSAA ? sampleCount : 1,
                resourceCache: resourceCache,
                stats: &frameStats,
                encoder: enc
            )
            enc.endEncoding()

            if usesRefractionSplit,
               let rasterSceneColorTexture,
               let refractionSourceTexture {
                guard rasterPostProcessPass.copySceneColorToRefractionSource(
                    sceneColorTexture: rasterSceneColorTexture,
                    refractionSourceTexture: refractionSourceTexture,
                    commandBuffer: cmd
                ),
                let singleSamplePipeline = forwardPass.singleSamplePipeline,
                let postForwardDepth,
                let transparentPipeline = usesWeightedOIT
                    ? forwardPass.transparentWeightedOITPipelineForRenderPass()
                    : forwardPass.transparentPipelineForRenderPass(useMSAA: false) else {
                    classicFailure = .skippedDrawableUnavailable
                    return
                }

                let transparentDescriptor: MTLRenderPassDescriptor
                if usesWeightedOIT, let weightedOITTargets {
                    transparentDescriptor = rasterPostProcessPass.makeWeightedOITRenderPassDescriptor(
                        targets: weightedOITTargets,
                        depthTexture: postForwardDepth
                    )
                } else {
                    transparentDescriptor = makeDrawableLoadRenderPassDescriptor(
                        drawableTexture: rasterSceneColorTexture,
                        depthTexture: postForwardDepth
                    )
                }
                guard let transparentEncoder = cmd.makeRenderCommandEncoder(descriptor: transparentDescriptor) else {
                    classicFailure = .skippedDrawableUnavailable
                    return
                }

                forwardPass.encodeForwardPass(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &frameU,
                    pipeline: usesWeightedOIT ? transparentPipeline : singleSamplePipeline,
                    transparentPipeline: transparentPipeline,
                    viewportSize: drawableSize,
                    drawsViewportGrid: false,
                    environment: forwardEnvironment,
                    shadows: forwardShadows,
                    options: forwardOptions,
                    encoder: transparentEncoder,
                    stats: &frameStats,
                    layerMode: .transparentOnly,
                    refractionTexture: refractionSourceTexture,
                    sampleCount: 1,
                    usesWeightedOIT: usesWeightedOIT
                )
                transparentEncoder.endEncoding()
            }

            if screenSpaceReflection.isEnabled, let rasterSceneColorTexture {
                // Reflect into the resolved scene color before post/bloom.
                encodeScreenSpaceReflections(
                    snapshot: rasterFrameSnapshot,
                    frameUniforms: &frameU,
                    colorTexture: rasterSceneColorTexture,
                    width: rasterSceneColorTexture.width,
                    height: rasterSceneColorTexture.height,
                    viewProjection: viewProjectionMatrix,
                    cameraPosition: cameraPosition,
                    environment: forwardEnvironment,
                    shadows: forwardShadows,
                    options: forwardOptions,
                    commandBuffer: cmd,
                    stats: &frameStats)
            }

            let rasterPostDepthTexture = postForwardDepth?.usage.contains(.shaderRead) == true
                ? postForwardDepth
                : nil
            if let rasterSceneColorTexture,
               !rasterPostProcessPass.render(
                sceneColorTexture: rasterSceneColorTexture,
                drawableTexture: drawable.texture,
                weightedOITTargets: usesWeightedOIT ? weightedOITTargets : nil,
                depthTexture: rasterPostDepthTexture,
                postUniforms: GPURasterPostUniforms(
                    tintAndSaturation: rasterFrameSnapshot.settings.colorGrading.gpuTintAndSaturation,
                    gradeParams: rasterFrameSnapshot.settings.colorGrading.gpuParams,
                    aoParams: rasterFrameSnapshot.settings.ambientOcclusion.gpuParams,
                    bloomParams: rasterFrameSnapshot.settings.bloom.gpuParams,
                    bloomOptions: rasterFrameSnapshot.settings.bloom.gpuOptions
                ),
                commandBuffer: cmd
               ) {
                classicFailure = .skippedDrawableUnavailable
                return
            }

            guard encodeForegroundLayer(
                snapshot: rasterFrameSnapshot,
                frameUniforms: frameU,
                drawableTexture: drawable.texture,
                drawableSize: drawableSize,
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                precomputedTileBindings: nil,
                commandBuffer: cmd,
                stats: &frameStats
            ) else {
                classicFailure = .skippedDrawableUnavailable
                return
            }

            encodeEditorChrome(
                snapshot: rasterFrameSnapshot,
                frameUniforms: frameU,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableTexture: drawable.texture,
                depthTexture: postForwardDepth,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                stats: &frameStats
            )
        }

        func finishClassicFrame() {
            if let classicFailure {
                frameStats.frameStatus = classicFailure
                cmd.commit()
                return
            }

            resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs)
            resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &frameStats)
            selectionWirePass.pruneBufferCache(retaining: submission.activeMeshIDs)

            frameStats.didRenderFrame = true
            frameStats.frameStatus = .rendered
            cmd.present(drawable)
            cmd.commit()
        }

        if usesAsyncWorkerSubmission {
            let didSchedule = renderWorker.submitFrameIfIdle(
                for: framePlan,
                {
                    self.resourceCache.uploadBuffers(for: meshUploadRequests, stats: &frameStats)
                    encodeClassicFrame()
                },
                completion: { [self] in
                    finishClassicFrame()
                    self.finalizeFrameStats(&frameStats, previousStats: previousStats, frameStart: frameStart)
                    completion()
                }
            )
            guard didSchedule else {
                frameStats.frameStatus = .skippedRendererNotReady
                cmd.commit()
                return
            }
            finishesAsynchronously = true
            return
        }

        renderWorker.encodeFrame(for: framePlan) {
            self.resourceCache.uploadBuffers(for: meshUploadRequests, stats: &frameStats)
            encodeClassicFrame()
        }
        finishClassicFrame()
    }

    private func makeShadowStagePlan(
        from snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame
    ) -> ShadowStagePlan {
        let settings = snapshot.settings.shadowSettings
        var pointShadowSlices = [Int](repeating: -1, count: snapshot.lights.count)
        var spotShadowSlices = [Int](repeating: -1, count: snapshot.lights.count)
        var spotShadowNormalOffset: Float = 0
        var pointLights: [MetalPointShadowPass.Light] = []
        var spotLights: [MetalSpotShadowPass.Light] = []

        if settings.isEnabled {
            let pointCasterIndices = Self.shadowCasterIndices(
                ofType: .point,
                in: snapshot.lights,
                limit: MetalPointShadowPass.maxLights
            )
            pointLights = pointCasterIndices.enumerated().map { slice, index in
                pointShadowSlices[index] = slice
                let light = snapshot.lights[index]
                return MetalPointShadowPass.Light(
                    position: light.position,
                    range: light.range,
                    slice: slice,
                    id: light.nodeID
                )
            }

            let spotCasterIndices = Self.shadowCasterIndices(
                ofType: .spot,
                in: snapshot.lights,
                limit: MetalSpotShadowPass.maxLights
            )
            var maxWorldPerTexel: Float = 0
            spotLights = spotCasterIndices.enumerated().map { slice, index in
                spotShadowSlices[index] = slice
                let light = snapshot.lights[index]
                let coneTangent = tan(min(max(light.outerConeAngle, 0.05), 1.39))
                maxWorldPerTexel = max(
                    maxWorldPerTexel,
                    2 * max(light.range, 0.001) * coneTangent * spotShadowPass.texelSize
                )
                return MetalSpotShadowPass.Light(
                    position: light.position,
                    direction: light.direction,
                    range: light.range,
                    outerConeAngle: light.outerConeAngle,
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
        var generation = UInt64(snapshot.shadowItems.count)
        for item in snapshot.shadowItems {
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

        if let overlayEncoder = makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            commandBuffer: commandBuffer
        ) {
            viewportOverlayPass.render(
                settings: snapshot.settings.viewportOverlays,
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

    private func renderPathTracerPreview(
        submission: SceneRenderSubmission,
        camera: CameraComponent,
        stats: inout RendererStats
    ) {
        guard let view, let downsamplePipeline else {
            stats.frameStatus = .skippedDrawableUnavailable
            return
        }

        let drawableWaitStart = CACurrentMediaTime()
        guard let drawable = view.currentDrawable,
              let cmd = queue.makeCommandBuffer() else {
            stats.frameStatus = .skippedDrawableUnavailable
            return
        }
        stats.cpuDrawableWaitTimeSeconds += CACurrentMediaTime() - drawableWaitStart

        let frameThrottleStart = CACurrentMediaTime()
        let frameSlot = framesInFlight.beginFrame()
        stats.cpuFrameThrottleTimeSeconds += CACurrentMediaTime() - frameThrottleStart
        let framesInFlight = self.framesInFlight
        let gpuFrameTime = self.gpuFrameTime
        cmd.addCompletedHandler { completedBuffer in
            gpuFrameTime.record(seconds: completedBuffer.gpuEndTime - completedBuffer.gpuStartTime)
            framesInFlight.signalFrameCompleted()
        }

        let drawableSize = view.drawableSize
        let requestedWidth = max(1, Int(drawableSize.width.rounded()))
        let requestedHeight = max(1, Int(drawableSize.height.rounded()))
        stats.pathTracerRequestedUpscaler = pathTracerSettings.upscalerMode
        stats.pathTracerAppliedUpscaler = .native
        stats.pathTracerPresentationWidth = requestedWidth
        stats.pathTracerPresentationHeight = requestedHeight
        let snapshot = SceneRenderSnapshot(submission: submission, camera: camera, volumetric: volumetric)
        let backend = pathTracerBackend
        let metalRTAccelerationFrame = pathTracerCoordinator.prepareMetalRTAccelerationIfNeeded(
            for: backend,
            snapshot: snapshot,
            commandBuffer: cmd,
            stats: &stats
        )
        var gpuPreviewFrame: MetalPathTracerFrame?
        if let metalRTAccelerationFrame {
            let metalRTFrame = pathTracerCoordinator.renderMetalRTFrame(
                snapshot: snapshot,
                requestedWidth: requestedWidth,
                requestedHeight: requestedHeight,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                resourceCache: resourceCache,
                accelerationFrame: metalRTAccelerationFrame,
                stats: &stats
            )
            if metalRTFrame != nil {
                stats.pathTracerResolvedBackend = .hardware
            }
            gpuPreviewFrame = metalRTFrame
        }

        if gpuPreviewFrame == nil, pathTracerCoordinator.shouldUseComputeFallback(for: backend) {
            let computeFrame = pathTracerCoordinator.renderGPUFrame(
                snapshot: snapshot,
                requestedWidth: requestedWidth,
                requestedHeight: requestedHeight,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                frameSlot: frameSlot,
                commandBuffer: cmd,
                resourceCache: resourceCache,
                stats: &stats
            )
            if computeFrame != nil {
                stats.pathTracerResolvedBackend = .compute
            }
            gpuPreviewFrame = computeFrame
        }

        var sourceTexture: MTLTexture?
        var sourceWidth: Int
        var sourceHeight: Int
        if let gpuPreviewFrame {
            sourceTexture = gpuPreviewFrame.texture
            sourceWidth = gpuPreviewFrame.width
            sourceHeight = gpuPreviewFrame.height
        } else {
            sourceTexture = nil
            sourceWidth = 1
            sourceHeight = 1
        }

        if let texture = sourceTexture, let gpuPreviewFrame,
           pathTracerSettings.upscalerMode == .temporal,
           let motionAOV = gpuPreviewFrame.motionTexture,
           let depthAOV = gpuPreviewFrame.depthTexture,
           let upscaledFrame = temporalUpscaler.encode(
               colorTexture: texture,
               depthTexture: depthAOV,
               motionTexture: motionAOV,
               sourceWidth: sourceWidth,
               sourceHeight: sourceHeight,
               outputWidth: requestedWidth,
               outputHeight: requestedHeight,
               jitterOffset: Self.pathTracerJitterOffset(sampleIndex: Int(gpuPreviewFrame.jitterIndex)),
               motionVectorScale: SIMD2<Float>(1, 1),
               resetHistory: gpuPreviewFrame.resetHistory,
               depthReversed: false,
               mode: pathTracerSettings.upscalerMode,
               commandBuffer: cmd
        ) {
            // MetalFX denoised temporal: reproject history via the motion AOV + denoise + upscale. Camera
            // motion stays clean because the scaler reprojects instead of resetting to 1 spp.
            sourceTexture = upscaledFrame.texture
            sourceWidth = upscaledFrame.width
            sourceHeight = upscaledFrame.height
            stats.pathTracerAppliedUpscaler = .temporal
        } else if let texture = sourceTexture,
           let upscaledFrame = spatialUpscaler.encodeSpatialUpscale(
               sourceTexture: texture,
               sourceWidth: sourceWidth,
               sourceHeight: sourceHeight,
               outputWidth: requestedWidth,
               outputHeight: requestedHeight,
               mode: pathTracerSettings.upscalerMode,
               commandBuffer: cmd
        ) {
            sourceTexture = upscaledFrame.texture
            sourceWidth = upscaledFrame.width
            sourceHeight = upscaledFrame.height
            stats.pathTracerAppliedUpscaler = pathTracerSettings.upscalerMode
        }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawable.texture
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = clearColor(for: submission.environment.background)

        guard let encoder = cmd.makeRenderCommandEncoder(descriptor: descriptor) else {
            stats.frameStatus = .skippedDrawableUnavailable
            cmd.commit()
            return
        }

        if let sourceTexture {
            encoder.setRenderPipelineState(downsamplePipeline)
            encoder.setFragmentTexture(sourceTexture, index: 0)
            var uniforms = GPUDownsampleUniforms(
                sourceTexelSize: SIMD2<Float>(1 / Float(sourceWidth), 1 / Float(sourceHeight)),
                factor: 1
            )
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUDownsampleUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            stats.drawCallCount = 1
        } else {
            stats.drawCallCount = 0
        }
        encoder.endEncoding()

        let previewDepthTexture = updatePathTracerDepthTexture(to: drawableSize)

        let chromeEnvironment = forwardEnvironmentBindings()
        let rasterChromeSnapshot = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            volumetric: volumetric,
            settings: forwardRenderSettingsSnapshot(),
            target: forwardRenderTargetSnapshot(drawableSize: drawableSize),
            time: time
        )
        var chromeFrameUniforms = forwardPass.makeFrameUniforms(
            snapshot: rasterChromeSnapshot,
            viewProjection: snapshot.camera.viewProjectionMatrix.metalSIMD,
            cameraPosition: snapshot.camera.position,
            time: time,
            shadowFrame: .disabled,
            environment: chromeEnvironment,
            shadows: forwardShadowBindings(),
            options: forwardRenderOptions()
        )

        // Fill the chrome depth buffer with a real depth-only raster pre-pass of the scene geometry, so
        // editor chrome (grid, gizmos, selection) depth-tests against the same rasterized depth the
        // raster path uses — instead of a depth reconstructed from ray hits, which mismatched the grid's
        // rasterized depth (z-fighting through the floor) and wobbled per sample (flicker).
        if let previewDepthTexture, let forwardDepthOnlyPipeline {
            let depthDescriptor = MTLRenderPassDescriptor()
            depthDescriptor.depthAttachment.texture = previewDepthTexture
            depthDescriptor.depthAttachment.loadAction = .clear
            depthDescriptor.depthAttachment.storeAction = .store
            depthDescriptor.depthAttachment.clearDepth = 1.0
            if let depthEncoder = cmd.makeRenderCommandEncoder(descriptor: depthDescriptor) {
                forwardPass.encodeDepthPrepass(
                    submission: submission,
                    frameUniforms: &chromeFrameUniforms,
                    pipeline: forwardDepthOnlyPipeline,
                    viewportSize: drawableSize,
                    encoder: depthEncoder,
                    stats: &stats
                )
                depthEncoder.endEncoding()
            }
        }

        if let previewDepthTexture,
           let gridEncoder = makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawable.texture,
            depthTexture: previewDepthTexture,
            commandBuffer: cmd
        ) {
            // The editor ground grid is coplanar with floor meshes at y=0. A separate-pass depth test
            // cannot resolve coplanar surfaces, so apply a slope-scaled polygon offset that pushes the
            // grid behind coplanar geometry (the standard editor-grid technique). The slope scale covers
            // grazing angles toward the horizon, where the depth gradient — and the z-fighting — is
            // largest. Raster avoids this entirely by drawing the grid before opaque geometry in one
            // pass (painter's order), which the path-tracer composite cannot reuse. Bias is tunable.
            gridEncoder.setDepthBias(8.0, slopeScale: 2.0, clamp: 0.0)
            forwardPass.drawViewportGridOverlayIfNeeded(
                settings: viewportGrid,
                frameUniforms: chromeFrameUniforms,
                encoder: gridEncoder
            )
            gridEncoder.endEncoding()
        }

        if let targetIDs = objectOutlines?.targetIDs, !targetIDs.isEmpty {
            var chromeUploadRequestKeys = Set<RenderMeshResourceKey>()
            let chromeUploadRequests = frameResourcePreparer.prepareVisibleMeshes(
                submission: submission,
                snapshot: rasterChromeSnapshot,
                culledObjectIDs: nil,
                targetIDs: targetIDs,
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
        selectionOutlinePass.render(
            settings: objectOutlines,
            snapshot: rasterChromeSnapshot,
            frameUniforms: chromeFrameUniforms,
            drawableTexture: drawable.texture,
            depthTexture: previewDepthTexture,
            drawableSize: drawableSize,
            commandBuffer: cmd,
            resourceCache: resourceCache,
            stats: &stats
        )

        selectionWirePass.render(
            settings: objectOutlines,
            snapshot: rasterChromeSnapshot,
            frameUniforms: chromeFrameUniforms,
            drawableTexture: drawable.texture,
            depthTexture: previewDepthTexture,
            drawableSize: drawableSize,
            commandBuffer: cmd
        )

        if let previewDepthTexture,
           let overlayEncoder = makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawable.texture,
            depthTexture: previewDepthTexture,
            commandBuffer: cmd
        ) {
            viewportOverlayPass.render(
                settings: viewportOverlays,
                frameUniforms: chromeFrameUniforms,
                viewProjectionMatrix: snapshot.camera.viewProjectionMatrix,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                depthReadOnlyState: forwardPass.depthReadOnlyState,
                depthAlwaysReadOnlyState: forwardPass.depthAlwaysReadOnlyState,
                encoder: overlayEncoder
            )
            overlayEncoder.endEncoding()
        }

        stats.drawnVertexCount = submission.sceneVertexCount
        stats.drawnTriangleCount = submission.sceneTriangleCount
        resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs)
        resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &stats)
        selectionWirePass.pruneBufferCache(retaining: submission.activeMeshIDs)
        stats.didRenderFrame = true
        stats.frameStatus = .rendered
        cmd.present(drawable)
        cmd.commit()
    }

    /// Renders a still image from `scene` using `cameraNode`.
    public func renderImage(scene: Scene, camera cameraNode: Node, size: CGSize, supersampleFactor: Int) -> RenderedImage? {
        renderImage(
            scene: scene,
            camera: cameraNode,
            size: size,
            options: RenderImageOptions(supersampleFactor: supersampleFactor)
        )
    }

    /// Renders a still image from `scene` using `cameraNode` and explicit still-render options.
    public func renderImage(scene: Scene, camera cameraNode: Node, size: CGSize, options: RenderImageOptions) -> RenderedImage? {
        if renderMode == .pathTracer {
            return renderPathTracerImage(
                scene: scene,
                camera: cameraNode,
                size: size,
                supersampleFactor: options.supersampleFactor
            )
        }

        guard (try? loadCoreResourcesIfNeeded()) != nil,
              let pipeline = forwardPass.singleSamplePipeline,
              let downsamplePipeline,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            return nil
        }
        guard !options.includesPostProcessing || rasterPostProcessPass.isReady else {
            return nil
        }

        let colorFormat = configuration.colorPixelFormat

        return offscreenImageRenderer.renderImage(
            size: size,
            options: options,
            colorPixelFormat: colorFormat,
            downsamplePipeline: downsamplePipeline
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
                time: time
            )
            let shadowFrame = shadowPass.makeFrame(from: rasterFrameSnapshot)
            // Rebuild or restore the IBL maps if the HDR environment changed (cheap no-op otherwise).
            prepareEnvironmentIBLIfNeeded()

            // Offscreen stills use the same snapshot shadow stage as the live path, but render point
            // shadows fresh so exports never reuse the live viewport's cached shadow slices.
            var shadowStage = makeShadowStagePlan(from: rasterFrameSnapshot, shadowFrame: shadowFrame)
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
            let forwardShadows = forwardShadowBindings(for: shadowStage)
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

            // Forward pass into the supersampled target, no editor chrome.
            let forwardDescriptor = MTLRenderPassDescriptor()
            forwardDescriptor.colorAttachments[0].texture = target.colorTexture
            forwardDescriptor.colorAttachments[0].loadAction = .clear
            forwardDescriptor.colorAttachments[0].storeAction = .store
            forwardDescriptor.colorAttachments[0].clearColor = clearColor(for: rasterFrameSnapshot.environment.background)
            forwardDescriptor.depthAttachment.texture = target.depthTexture
            forwardDescriptor.depthAttachment.loadAction = .clear
            forwardDescriptor.depthAttachment.clearDepth = 1.0
            forwardDescriptor.depthAttachment.storeAction = .dontCare

            guard let forwardEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: forwardDescriptor) else {
                return false
            }
            forwardPass.drawSkyIfNeeded(
                sceneEnvironment: rasterFrameSnapshot.environment,
                environment: forwardEnvironment,
                frameUniforms: frameU,
                viewProjection: viewProjectionMatrix,
                cameraPosition: cameraPosition,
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
                commandBuffer: commandBuffer,
                stats: &stats
            )

            guard encodeForegroundLayer(
                snapshot: rasterFrameSnapshot,
                frameUniforms: frameU,
                drawableTexture: target.colorTexture,
                drawableSize: CGSize(width: target.renderWidth, height: target.renderHeight),
                environment: forwardEnvironment,
                shadows: forwardShadows,
                options: forwardOptions,
                precomputedTileBindings: nil,
                commandBuffer: commandBuffer,
                stats: &stats
            ) else {
                return false
            }
            return true
        } encodePostProcessing: { [self] commandBuffer, sourceTexture, targetTexture, depthTexture in
            let postSettings = forwardRenderSettingsSnapshot()
            return rasterPostProcessPass.render(
                sceneColorTexture: sourceTexture,
                drawableTexture: targetTexture,
                depthTexture: depthTexture,
                postUniforms: GPURasterPostUniforms(
                    tintAndSaturation: postSettings.colorGrading.gpuTintAndSaturation,
                    gradeParams: postSettings.colorGrading.gpuParams,
                    aoParams: postSettings.ambientOcclusion.gpuParams,
                    bloomParams: postSettings.bloom.gpuParams,
                    bloomOptions: postSettings.bloom.gpuOptions
                ),
                commandBuffer: commandBuffer
            )
        }
    }

    private func renderPathTracerImage(
        scene: Scene,
        camera cameraNode: Node,
        size: CGSize,
        supersampleFactor: Int
    ) -> RenderedImage? {
        guard let camera = cameraNode.getComponent(CameraComponent.self) else {
            return nil
        }

        let targetWidth = max(1, Int(size.width.rounded()))
        let targetHeight = max(1, Int(size.height.rounded()))
        let factor = max(1, min(supersampleFactor, 4))
        let renderWidth = targetWidth * factor
        let renderHeight = targetHeight * factor

        let savedAspect = camera.aspect
        camera.setAspect(width: Float(renderWidth), height: Float(renderHeight))
        defer { camera.aspect = savedAspect }

        let snapshot = SceneRenderSnapshot.make(
            scene: scene,
            camera: camera,
            collector: sceneRenderCollector,
            volumetric: volumetric
        )
        if let library = try? loadCoreResourcesIfNeeded(),
           let gpuImage = MetalPathTracerStillImageRenderer(device: device, queue: queue).renderImage(
               snapshot: snapshot,
               backend: pathTracerBackend,
               targetWidth: targetWidth,
               targetHeight: targetHeight,
               supersampleFactor: factor,
               exposure: exposure,
               toneMappingMode: toneMappingMode,
               qualitySettings: pathTracerSettings,
               library: library,
               resourceCache: resourceCache
           ) {
            return gpuImage
        }

        // The realistic still image is GPU-only (the legacy CPU path tracer has been removed); if the GPU
        // still-image renderer is unavailable there is no fallback.
        return nil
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

    private func hasForegroundLayerItems(in snapshot: RenderFrameSnapshot) -> Bool {
        snapshot.settings.foregroundLayer.isEnabled
            && snapshot.visibleItems.contains { $0.renderLayer == .foreground }
    }

    private func encodeForegroundLayer(
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        drawableTexture: MTLTexture,
        drawableSize: CGSize,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        shadows: MetalForwardRenderPass.ShadowBindings,
        options: MetalForwardRenderPass.RenderOptions,
        precomputedTileBindings: MetalForwardRenderPass.ForwardLightTileBindings?,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Bool {
        guard hasForegroundLayerItems(in: snapshot),
              let pipeline = forwardPass.singleSamplePipeline,
              let depthTexture = updateForegroundDepthTexture(to: drawableSize) else {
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
            transparentPipeline: forwardPass.transparentPipelineForRenderPass(useMSAA: false),
            viewportSize: drawableSize,
            drawsViewportGrid: false,
            environment: environment,
            shadows: shadows,
            options: options,
            encoder: encoder,
            stats: &stats,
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

    private func makeForegroundLayerRenderPassDescriptor(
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
        }
    }

    /// Submission indices of the lights of `type` that opt into shadows (`castsShadows`), capped at
    /// `limit` in submission order — the shared budget/eligibility rule for point and spot shadows.
    static func shadowCasterIndices(ofType type: LightType, in lights: [RenderLight], limit: Int) -> [Int] {
        var indices: [Int] = []
        for (index, light) in lights.enumerated() where light.type == type && light.castsShadows {
            guard indices.count < limit else { break }
            indices.append(index)
        }
        return indices
    }

    private func updateShadowDiagnostics(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        pointLights: [MetalPointShadowPass.Light],
        spotLights: [MetalSpotShadowPass.Light],
        shadowSettings: RendererShadowSettings
    ) {
        let pointRequested = snapshot.lights.reduce(0) { $0 + ($1.type == .point && $1.castsShadows ? 1 : 0) }
        let spotRequested = snapshot.lights.reduce(0) { $0 + ($1.type == .spot && $1.castsShadows ? 1 : 0) }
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
            shadowCasterMeshCount: snapshot.shadowItems.count
        )
    }

}
