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

public enum MetalRendererError: Error {
    case deviceInitFailed
    case functionNotFound(String)
}

@MainActor
public final class MetalRenderer: @MainActor Renderer {
    private static let logger = AtomicLog.logger("MetalRenderer")

    public var isWireframeModeEnabled = false
    public var renderMode: RendererMode
    public var realisticPreviewBackend: RealisticPreviewBackendKind
    private var realisticPreviewMaximumDimensionStorage: Int
    public var realisticPreviewMaximumDimension: Int {
        get { realisticPreviewMaximumDimensionStorage }
        set {
            let sanitizedDimension = max(32, newValue)
            guard sanitizedDimension != realisticPreviewMaximumDimensionStorage else { return }
            realisticPreviewMaximumDimensionStorage = sanitizedDimension
            realisticPreviewPass.setMaximumDimension(sanitizedDimension)
        }
    }
    public var debugViewMode: RendererDebugViewMode
    public var qualityPreset: RendererQualityPreset?
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var viewportGrid: RendererViewportGridSettings?
    public var viewportOverlays: RendererViewportOverlaySettings?
    public var objectOutlines: RendererObjectOutlineSettings?
    /// Optional equirectangular HDR environment. When set, it replaces the procedural sky
    /// as the background (load via `TextureLoader.loadEquirectangularEnvironment`).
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
    public var environmentCacheDirectory: URL? {
        didSet {
            guard oldValue != environmentCacheDirectory, environmentTexture != nil else { return }
            environmentIBLPreparationState = .preparing
            environmentIBLPass.invalidatePreparedEnvironment()
        }
    }
    public private(set) var environmentIBLPreparationState: RendererEnvironmentIBLPreparationState = .none
    public var environmentIntensity: Float = 1.0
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
    public private(set) var stats = RendererStats()
    nonisolated static let maxShaderLights = 8
    private static let maxLights = maxShaderLights

    public let device: MTLDevice
    private let queue:  MTLCommandQueue
    private let configuration: RenderConfiguration
    /// MSAA sample count for the live viewport (1 = disabled). The offscreen still render
    /// stays single-sample and relies on supersampling instead.
    private let sampleCount: Int

    private var downsamplePipeline: MTLRenderPipelineState?
    /// Single-sample depth resolved from the MSAA forward pass, so the post-resolve passes
    /// (selection mask/outline, wire, overlays) keep their single-sample pipelines and depth.
    private var resolvedDepthTexture: MTLTexture?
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
    /// Point-light shadow cube-array slice per submitted light (-1 = none); set each frame before
    /// the forward pass so `gpuLight` can stamp the slice into the light's shadowData.
    private var pointShadowSlices: [Int] = []
    /// Spot-light shadow map slice per submitted light (-1 = none); same role as `pointShadowSlices`.
    private var spotShadowSlices: [Int] = []
    /// World-space normal offset for the spot shadow lookup (acne control), sized from the active
    /// spots' resolution each frame and uploaded in `spotShadowParams.z`.
    private var spotShadowNormalOffset: Float = 0
    /// Snapshot of the active shadow configuration, refreshed each rendered frame for host diagnostics.
    public private(set) var shadowDiagnostics = ShadowDiagnostics()
    private let selectionOutlinePass: MetalSelectionOutlinePass
    private let selectionWirePass: MetalSelectionWirePass
    private let viewportOverlayPass: MetalViewportOverlayPass
    private let environmentIBLPass: MetalEnvironmentIBLPass
    private var environmentSourceURL: URL?
    private var environmentSourceTextureIdentifier: ObjectIdentifier?
    private let realisticPreviewPass: MetalRealisticPreviewPass
    private let realisticPreviewWorker = RealisticPreviewWorker(renderer: FirstHitPreviewRenderer(maximumDimension: 360))
    private var realisticPreviewTextures: [MTLTexture?] = Array(repeating: nil, count: MetalRenderer.maxFramesInFlight)
    private var realisticPreviewTextureWriteIndex = 0
    private var realisticPreviewDisplayedTexture: MTLTexture?
    private var realisticPreviewUploadedFrameKey: RealisticPreviewUploadedFrameKey?
    private var frameTiming = MetalFrameTiming()
    private let gpuFrameTime = MetalGPUFrameTimeStore()
    
    public init(configuration: RenderConfiguration = RenderConfiguration()) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { throw MetalRendererError.deviceInitFailed }
        
        self.device = device
        self.queue = commandQueue
        self.configuration = configuration
        // 4x MSAA where supported (universal on Apple silicon); fall back to no MSAA.
        self.sampleCount = device.supportsTextureSampleCount(4) ? 4 : 1
        let realisticPreviewMaximumDimension = max(32, configuration.realisticPreviewMaximumDimension)
        self.renderMode = configuration.renderMode
        self.realisticPreviewBackend = configuration.realisticPreviewBackend
        self.realisticPreviewMaximumDimensionStorage = realisticPreviewMaximumDimension
        self.debugViewMode = configuration.debugViewMode
        self.qualityPreset = configuration.qualityPreset
        self.exposure = configuration.exposure
        self.toneMappingMode = configuration.toneMappingMode
        self.viewportGrid = nil
        self.viewportOverlays = nil
        self.objectOutlines = nil
        self.shadowSettings = configuration.shadowSettings.sanitized()
        self.sceneRenderCollector = SceneRenderCollector(maxLights: Self.maxLights)
        self.resourceCache = MetalResourceCache(device: device)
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
        self.viewportOverlayPass = MetalViewportOverlayPass(device: device, frameSlotCount: Self.maxFramesInFlight)
        self.environmentIBLPass = MetalEnvironmentIBLPass(device: device)
        self.realisticPreviewPass = MetalRealisticPreviewPass(
            device: device,
            maximumDimension: realisticPreviewMaximumDimension,
            frameSlotCount: Self.maxFramesInFlight
        )
    }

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
        try shadowPass.configure(library: lib)
        try pointShadowPass.configure(library: lib)
        try spotShadowPass.configure(library: lib)
        try environmentIBLPass.configure(library: lib)
        try realisticPreviewPass.configure(library: lib)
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

    public func updateDrawableSize(to size: CGSize) {
        selectionOutlinePass.updateDrawableSize(to: size)
        updateResolvedDepthTexture(to: size)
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

    public func clearResourceCache() {
        resourceCache.clear()
        realisticPreviewPass.reset()
        realisticPreviewWorker.reset()
        realisticPreviewTextures = Array(repeating: nil, count: MetalRenderer.maxFramesInFlight)
        realisticPreviewTextureWriteIndex = 0
        realisticPreviewDisplayedTexture = nil
        realisticPreviewUploadedFrameKey = nil
        selectionWirePass.clearCache()
        stats.meshBufferCacheCount = 0
        stats.meshBufferMemoryByteCount = 0
        stats.textureResourceCacheCount = 0
        stats.textureResourceMemoryByteCount = 0
        stats.texturePruneCount = 0
        stats.transientRenderMemory = RendererTransientMemoryStats()
        stats.transientRenderMemoryByteCount = 0
        stats.realisticPreviewWidth = 0
        stats.realisticPreviewHeight = 0
        stats.realisticPreviewSampleCount = 0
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
        MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: environmentTexture,
            intensity: environmentIntensity,
            irradianceTexture: environmentIBLPass.irradianceTexture,
            prefilteredTexture: environmentIBLPass.prefilteredTexture,
            brdfLUTTexture: environmentIBLPass.brdfLUTTexture,
            hasDiffuseIBL: environmentIBLPass.hasDiffuseIBL,
            hasSpecularIBL: environmentIBLPass.hasSpecularIBL,
            maxSpecularMip: environmentIBLPass.maxSpecularMip
        )
    }

    private func forwardShadowBindings() -> MetalForwardRenderPass.ShadowBindings {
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

    private func forwardRenderOptions() -> MetalForwardRenderPass.RenderOptions {
        MetalForwardRenderPass.RenderOptions(
            debugViewMode: debugViewMode,
            exposure: exposure,
            toneMappingMode: toneMappingMode,
            shadowSettings: shadowSettings,
            viewportGrid: viewportGrid,
            isWireframeModeEnabled: isWireframeModeEnabled
        )
    }

    public func render(scene: Scene) {
        render(scene: scene, cameraOverride: nil)
    }

    public func render(scene: Scene, cameraOverride: Node?) {
        let frameStart = CACurrentMediaTime()
        let previousStats = stats
        let framesPerSecond = frameTiming.measuredFramesPerSecond(
            at: frameStart,
            previousFPS: previousStats.framesPerSecond
        )
        var frameStats = RendererStats(frameIndex: stats.frameIndex + 1, framesPerSecond: framesPerSecond)
        defer {
            let frameEnd = CACurrentMediaTime()
            frameStats.cpuFrameTimeSeconds = frameEnd - frameStart
            frameTiming.updateCPUFrameTimeAggregate(for: &frameStats, previousStats: previousStats, at: frameEnd)
            frameStats.gpuFrameTimeSeconds = gpuFrameTime.lastFrameSeconds
            frameStats.meshBufferCacheCount = resourceCache.meshBufferCacheCount
            frameStats.meshBufferMemoryByteCount = resourceCache.meshBufferMemoryByteCount
                + selectionWirePass.memoryByteCount
            frameStats.textureResourceCacheCount = resourceCache.textureResourceCacheCount
            frameStats.textureResourceMemoryByteCount = resourceCache.textureResourceMemoryByteCount()
            let realisticPreviewMemory = realisticPreviewPass.transientMemory
            let transientMemory = RendererTransientMemoryStats(
                shadowByteCount: shadowPass.depthTexture?.allocatedSize ?? 0,
                selectionByteCount: selectionOutlinePass.memoryByteCount,
                cpuRealisticPreviewTextureByteCount: realisticPreviewTextureMemoryByteCount,
                realisticPreviewOutputTextureByteCount: realisticPreviewMemory.realisticPreviewOutputTextureByteCount,
                realisticPreviewAttributeTextureByteCount: realisticPreviewMemory.realisticPreviewAttributeTextureByteCount,
                realisticPreviewAccumulationTextureByteCount: realisticPreviewMemory.realisticPreviewAccumulationTextureByteCount,
                realisticPreviewAccelerationBufferByteCount: realisticPreviewMemory.realisticPreviewAccelerationBufferByteCount,
                realisticPreviewLightBufferByteCount: realisticPreviewMemory.realisticPreviewLightBufferByteCount,
                realisticPreviewFallbackTextureByteCount: realisticPreviewMemory.realisticPreviewFallbackTextureByteCount
            )
            frameStats.transientRenderMemory = transientMemory
            frameStats.transientRenderMemoryByteCount = transientMemory.totalByteCount
            frameStats.cpuEncodeTimeSeconds = max(
                0,
                frameStats.cpuFrameTimeSeconds
                    - frameStats.cpuDrawableWaitTimeSeconds
                    - frameStats.cpuFrameThrottleTimeSeconds
            )
            stats = frameStats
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

        // Advance shader time by real elapsed time so it is frame-rate independent.
        if let lastFrameTimestamp {
            time += Float(min(max(frameStart - lastFrameTimestamp, 0), 0.1))
        }
        lastFrameTimestamp = frameStart

        let viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
        let vp = viewProjectionMatrix.metalSIMD
        let cameraPosition = cameraNode.worldPosition
        let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        frameStats.visitedNodeCount = submission.visitedNodeCount
        frameStats.culledMeshCount = submission.culledMeshCount
        frameStats.sceneVertexCount = submission.sceneVertexCount
        frameStats.sceneTriangleCount = submission.sceneTriangleCount
        frameStats.lightCount = submission.lights.count

        if renderMode == .realisticPreview {
            renderFirstHitPreview(submission: submission, camera: camera, stats: &frameStats)
            return
        }

        let shadowFrame = shadowPass.makeFrame(from: submission, camera: camera)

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

        rpd.colorAttachments[0].clearColor = clearColor(for: submission.environment.background)

        // MTKView gives an MSAA colour + depth attachment (auto-resolving colour to the
        // drawable). We additionally resolve the depth into a single-sample texture so the
        // post-resolve passes (selection mask/outline, wire, overlays) — which draw onto the
        // resolved single-sample drawable — depth-test against a matching texture.
        let useMSAA = sampleCount > 1 && forwardPass.hasMultisamplePipeline && resolvedDepthTexture != nil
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

        // Spot-light perspective shadows must be resolved and rendered *before* the frame uniforms
        // are built: each spot's view-projection is uploaded in FrameUniforms.spotShadowViewProj.
        let spotShadowLights = resolveSpotShadowLights(from: submission)
        spotShadowPass.render(submission: submission, lights: spotShadowLights,
                              commandBuffer: cmd, resourceCache: resourceCache, stats: &frameStats)

        if shadowFrame.isEnabled && shadowSettings.isEnabled {
            shadowPass.render(
                submission: submission,
                shadowFrame: shadowFrame,
                settings: shadowSettings,
                commandBuffer: cmd,
                resourceCache: resourceCache,
                stats: &frameStats
            )
        }

        // Point-light cube shadows (also sets pointShadowSlices for the forward pass).
        let pointShadowLights = resolvePointShadowLights(from: submission)
        pointShadowPass.render(submission: submission, lights: pointShadowLights,
                               commandBuffer: cmd, resourceCache: resourceCache, stats: &frameStats)

        updateShadowDiagnostics(submission: submission, shadowFrame: shadowFrame,
                                pointLights: pointShadowLights, spotLights: spotShadowLights)
        let forwardEnvironment = forwardEnvironmentBindings()
        let forwardShadows = forwardShadowBindings()
        let forwardOptions = forwardRenderOptions()
        var frameU = forwardPass.makeFrameUniforms(
            submission: submission,
            viewProjection: vp,
            cameraPosition: cameraPosition,
            time: time,
            shadowFrame: shadowFrame,
            environment: forwardEnvironment,
            shadows: forwardShadows,
            options: forwardOptions
        )

        guard let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
            frameStats.frameStatus = .skippedDrawableUnavailable
            cmd.commit()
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
            submission: submission,
            frameUniforms: &frameU,
            pipeline: forwardPipeline,
            viewportSize: view?.drawableSize ?? .zero,
            drawsViewportGrid: true,
            environment: forwardEnvironment,
            shadows: forwardShadows,
            options: forwardOptions,
            encoder: enc,
            stats: &frameStats
        )
        enc.endEncoding()

        selectionOutlinePass.render(
            settings: objectOutlines,
            submission: submission,
            frameUniforms: frameU,
            drawableTexture: drawable.texture,
            depthTexture: postForwardDepth,
            drawableSize: view?.drawableSize ?? .zero,
            commandBuffer: cmd,
            resourceCache: resourceCache,
            stats: &frameStats
        )

        selectionWirePass.render(
            settings: objectOutlines,
            submission: submission,
            frameUniforms: frameU,
            drawableTexture: drawable.texture,
            depthTexture: postForwardDepth,
            drawableSize: view?.drawableSize ?? .zero,
            commandBuffer: cmd
        )

        if let overlayEncoder = makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawable.texture,
            depthTexture: postForwardDepth,
            commandBuffer: cmd
        ) {
            viewportOverlayPass.render(
                settings: viewportOverlays,
                frameUniforms: frameU,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: view?.drawableSize ?? .zero,
                frameSlot: frameSlot,
                depthReadOnlyState: forwardPass.depthReadOnlyState,
                depthAlwaysReadOnlyState: forwardPass.depthAlwaysReadOnlyState,
                encoder: overlayEncoder
            )
            overlayEncoder.endEncoding()
        }

        resourceCache.pruneMeshBufferCache(retaining: submission.activeMeshIDs)
        resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &frameStats)
        selectionWirePass.pruneBufferCache(retaining: submission.activeMeshIDs)

        frameStats.didRenderFrame = true
        frameStats.frameStatus = .rendered
        cmd.present(drawable)
        cmd.commit()
    }

    private func renderFirstHitPreview(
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
        let snapshot = SceneRenderSnapshot(submission: submission, camera: camera)
        let backend = realisticPreviewBackend
        let gpuPreviewFrame: MetalRealisticPreviewFrame?
        if shouldUseGPURealisticPreview(for: backend) {
            gpuPreviewFrame = realisticPreviewPass.render(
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
        } else {
            gpuPreviewFrame = nil
        }

        let cpuPreviewFrame: RealisticPreviewWorker.CompletedFrame?
        if shouldUseCPURealisticPreview(for: backend, gpuFrame: gpuPreviewFrame) {
            let requestKey = realisticPreviewWorker.request(
                snapshot: snapshot,
                requestedWidth: requestedWidth,
                requestedHeight: requestedHeight
            )
            cpuPreviewFrame = realisticPreviewWorker.completedFrame(for: requestKey)
                ?? realisticPreviewWorker.latestCompletedFrame()
        } else {
            cpuPreviewFrame = nil
        }

        let sourceTexture: MTLTexture?
        let sourceWidth: Int
        let sourceHeight: Int
        if let gpuPreviewFrame {
            sourceTexture = gpuPreviewFrame.texture
            sourceWidth = gpuPreviewFrame.width
            sourceHeight = gpuPreviewFrame.height
        } else if let cpuPreviewFrame, let texture = updateRealisticPreviewTexture(with: cpuPreviewFrame) {
            sourceTexture = texture
            sourceWidth = cpuPreviewFrame.image.width
            sourceHeight = cpuPreviewFrame.image.height
        } else {
            sourceTexture = nil
            sourceWidth = 1
            sourceHeight = 1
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

        stats.drawnVertexCount = submission.sceneVertexCount
        stats.drawnTriangleCount = submission.sceneTriangleCount
        resourceCache.pruneTextureResourceCache(retaining: submission.activeTextureReferences, stats: &stats)
        stats.didRenderFrame = true
        stats.frameStatus = .rendered
        cmd.present(drawable)
        cmd.commit()
    }

    private var realisticPreviewTextureMemoryByteCount: Int {
        realisticPreviewTextures.reduce(0) { $0 + ($1?.allocatedSize ?? 0) }
    }

    private func shouldUseGPURealisticPreview(for backend: RealisticPreviewBackendKind) -> Bool {
        switch backend {
        case .automatic, .gpuCompute:
            return true
        case .cpuBVH, .metalRT:
            return false
        }
    }

    private func shouldUseCPURealisticPreview(
        for backend: RealisticPreviewBackendKind,
        gpuFrame: MetalRealisticPreviewFrame?
    ) -> Bool {
        switch backend {
        case .cpuBVH, .metalRT:
            return true
        case .automatic, .gpuCompute:
            return gpuFrame == nil
        }
    }

    private func updateRealisticPreviewTexture(with frame: RealisticPreviewWorker.CompletedFrame) -> MTLTexture? {
        let uploadKey = RealisticPreviewUploadedFrameKey(frame: frame)
        if uploadKey == realisticPreviewUploadedFrameKey, let realisticPreviewDisplayedTexture {
            return realisticPreviewDisplayedTexture
        }

        let image = frame.image
        let textureIndex = realisticPreviewTextureWriteIndex
        realisticPreviewTextureWriteIndex = (realisticPreviewTextureWriteIndex + 1) % realisticPreviewTextures.count
        let needsNewTexture = realisticPreviewTextures[textureIndex]?.width != image.width
            || realisticPreviewTextures[textureIndex]?.height != image.height
            || realisticPreviewTextures[textureIndex]?.pixelFormat != .rgba8Unorm_srgb
        if needsNewTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm_srgb,
                width: image.width,
                height: image.height,
                mipmapped: false
            )
            descriptor.storageMode = .shared
            descriptor.usage = [.shaderRead]
            realisticPreviewTextures[textureIndex] = device.makeTexture(descriptor: descriptor)
        }

        guard let texture = realisticPreviewTextures[textureIndex] else { return nil }
        image.rgba8Pixels.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, image.width, image.height),
                mipmapLevel: 0,
                withBytes: baseAddress,
                bytesPerRow: image.width * 4
            )
        }
        realisticPreviewDisplayedTexture = texture
        realisticPreviewUploadedFrameKey = uploadKey
        return texture
    }

    public func renderImage(scene: Scene, camera cameraNode: Node, size: CGSize, supersampleFactor: Int) -> RenderedImage? {
        guard (try? loadCoreResourcesIfNeeded()) != nil,
              let pipeline = forwardPass.singleSamplePipeline,
              let downsamplePipeline,
              let camera = cameraNode.getComponent(CameraComponent.self) else {
            return nil
        }

        let factor = max(1, min(supersampleFactor, 4))
        let targetWidth = max(1, Int(size.width.rounded()))
        let targetHeight = max(1, Int(size.height.rounded()))
        let renderWidth = targetWidth * factor
        let renderHeight = targetHeight * factor
        let colorFormat = configuration.colorPixelFormat

        // Match the projection aspect to the output image, then restore so the
        // live viewport camera is unaffected.
        let savedAspect = camera.aspect
        camera.setAspect(width: Float(targetWidth), height: Float(targetHeight))
        defer { camera.aspect = savedAspect }

        guard let supersampledColor = makeOffscreenColorTexture(width: renderWidth, height: renderHeight, format: colorFormat, storageMode: .private, sampleableAndRenderable: true),
              let depthTexture = makeOffscreenDepthTexture(width: renderWidth, height: renderHeight),
              let targetTexture = makeOffscreenColorTexture(width: targetWidth, height: targetHeight, format: colorFormat, storageMode: .shared, sampleableAndRenderable: true),
              let cmd = queue.makeCommandBuffer() else {
            return nil
        }

        let viewProjectionMatrix = camera.projectionMatrix * camera.viewMatrix
        let cameraPosition = cameraNode.worldPosition
        var stats = RendererStats()
        let submission = sceneRenderCollector.collect(scene: scene, camera: camera)
        let shadowFrame = shadowPass.makeFrame(from: submission, camera: camera)
        // Rebuild or restore the IBL maps if the HDR environment changed (cheap no-op otherwise).
        prepareEnvironmentIBLIfNeeded()

        // Spot-light shadows before the frame uniforms (their view-projections feed FrameUniforms).
        let spotShadowLights = resolveSpotShadowLights(from: submission)
        spotShadowPass.render(submission: submission, lights: spotShadowLights,
                              commandBuffer: cmd, resourceCache: resourceCache, stats: &stats)

        if shadowFrame.isEnabled && shadowSettings.isEnabled {
            shadowPass.render(
                submission: submission,
                shadowFrame: shadowFrame,
                settings: shadowSettings,
                commandBuffer: cmd,
                resourceCache: resourceCache,
                stats: &stats
            )
        }

        // Point-light cube shadows (also sets pointShadowSlices for the forward pass).
        let pointShadowLights = resolvePointShadowLights(from: submission)
        pointShadowPass.render(submission: submission, lights: pointShadowLights,
                               commandBuffer: cmd, resourceCache: resourceCache, stats: &stats)

        updateShadowDiagnostics(submission: submission, shadowFrame: shadowFrame,
                                pointLights: pointShadowLights, spotLights: spotShadowLights)
        let forwardEnvironment = forwardEnvironmentBindings()
        let forwardShadows = forwardShadowBindings()
        let forwardOptions = forwardRenderOptions()
        var frameU = forwardPass.makeFrameUniforms(
            submission: submission,
            viewProjection: viewProjectionMatrix.metalSIMD,
            cameraPosition: cameraPosition,
            time: time,
            shadowFrame: shadowFrame,
            environment: forwardEnvironment,
            shadows: forwardShadows,
            options: forwardOptions
        )

        // Forward pass into the supersampled target, no editor chrome.
        let forwardDescriptor = MTLRenderPassDescriptor()
        forwardDescriptor.colorAttachments[0].texture = supersampledColor
        forwardDescriptor.colorAttachments[0].loadAction = .clear
        forwardDescriptor.colorAttachments[0].storeAction = .store
        forwardDescriptor.colorAttachments[0].clearColor = clearColor(for: submission.environment.background)
        forwardDescriptor.depthAttachment.texture = depthTexture
        forwardDescriptor.depthAttachment.loadAction = .clear
        forwardDescriptor.depthAttachment.clearDepth = 1.0
        forwardDescriptor.depthAttachment.storeAction = .dontCare

        guard let forwardEncoder = cmd.makeRenderCommandEncoder(descriptor: forwardDescriptor) else {
            return nil
        }
        forwardPass.encodeForwardPass(
            submission: submission,
            frameUniforms: &frameU,
            pipeline: pipeline,
            viewportSize: CGSize(width: renderWidth, height: renderHeight),
            drawsViewportGrid: false,
            environment: forwardEnvironment,
            shadows: forwardShadows,
            options: forwardOptions,
            encoder: forwardEncoder,
            stats: &stats
        )
        forwardEncoder.endEncoding()

        // Box-downsample the supersampled image into the target texture.
        let downsampleDescriptor = MTLRenderPassDescriptor()
        downsampleDescriptor.colorAttachments[0].texture = targetTexture
        downsampleDescriptor.colorAttachments[0].loadAction = .clear
        downsampleDescriptor.colorAttachments[0].storeAction = .store
        downsampleDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        guard let downsampleEncoder = cmd.makeRenderCommandEncoder(descriptor: downsampleDescriptor) else {
            return nil
        }
        downsampleEncoder.setRenderPipelineState(downsamplePipeline)
        downsampleEncoder.setFragmentTexture(supersampledColor, index: 0)
        var downsampleUniforms = GPUDownsampleUniforms(
            sourceTexelSize: SIMD2<Float>(1 / Float(renderWidth), 1 / Float(renderHeight)),
            factor: UInt32(factor)
        )
        downsampleEncoder.setFragmentBytes(&downsampleUniforms, length: MemoryLayout<GPUDownsampleUniforms>.stride, index: 0)
        downsampleEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        downsampleEncoder.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()

        return readImage(from: targetTexture, width: targetWidth, height: targetHeight, format: colorFormat)
    }

    private func makeOffscreenColorTexture(
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        storageMode: MTLStorageMode,
        sampleableAndRenderable: Bool
    ) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = storageMode
        descriptor.usage = sampleableAndRenderable ? [.renderTarget, .shaderRead] : [.renderTarget]
        return device.makeTexture(descriptor: descriptor)
    }

    private func makeOffscreenDepthTexture(width: Int, height: Int) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget]
        return device.makeTexture(descriptor: descriptor)
    }

    private func readImage(from texture: MTLTexture, width: Int, height: Int, format: MTLPixelFormat) -> RenderedImage {
        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * height)
        pixels.withUnsafeMutableBytes { buffer in
            guard let baseAddress = buffer.baseAddress else { return }
            texture.getBytes(
                baseAddress,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0
            )
        }

        // The render target is BGRA; swizzle to RGBA so hosts get a canonical layout.
        if format == .bgra8Unorm || format == .bgra8Unorm_srgb {
            var index = 0
            while index + 2 < pixels.count {
                pixels.swapAt(index, index + 2)
                index += 4
            }
        }

        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }

    private func makeDrawableLoadRenderCommandEncoder(
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) -> MTLRenderCommandEncoder? {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        if let depthTexture {
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.loadAction = .load
            descriptor.depthAttachment.storeAction = .dontCare
        }
        return commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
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

    /// Picks the shadow-casting point lights (capped at `MetalPointShadowPass.maxLights`), assigns
    /// each a cube-array slice, and records the per-submitted-light slice map in `pointShadowSlices`
    /// (-1 = no point shadow) so `gpuLight` can stamp it. Returns the lights for the cube pass.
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

    private func resolvePointShadowLights(from submission: SceneRenderSubmission) -> [MetalPointShadowPass.Light] {
        pointShadowSlices = [Int](repeating: -1, count: submission.lights.count)
        guard shadowSettings.isEnabled else { return [] }

        let casterIndices = Self.shadowCasterIndices(ofType: .point, in: submission.lights,
                                                     limit: MetalPointShadowPass.maxLights)
        return casterIndices.enumerated().map { slice, index in
            pointShadowSlices[index] = slice
            let light = submission.lights[index]
            return MetalPointShadowPass.Light(position: light.position, range: light.range, slice: slice)
        }
    }

    /// Picks the shadow-casting spot lights (capped at `MetalSpotShadowPass.maxLights`), assigns each
    /// a map slice, records the per-submitted-light slice map in `spotShadowSlices` (-1 = none) so
    /// `gpuLight` can stamp it, and sizes the normal-offset bias from the active spots' resolution.
    private func resolveSpotShadowLights(from submission: SceneRenderSubmission) -> [MetalSpotShadowPass.Light] {
        spotShadowSlices = [Int](repeating: -1, count: submission.lights.count)
        spotShadowNormalOffset = 0
        guard shadowSettings.isEnabled else { return [] }

        let casterIndices = Self.shadowCasterIndices(ofType: .spot, in: submission.lights,
                                                     limit: MetalSpotShadowPass.maxLights)
        var maxWorldPerTexel: Float = 0
        let lights: [MetalSpotShadowPass.Light] = casterIndices.enumerated().map { slice, index in
            spotShadowSlices[index] = slice
            let light = submission.lights[index]
            // World size of one shadow texel near the cone's far edge, for a resolution-aware normal offset.
            let coneTangent = tan(min(max(light.outerConeAngle, 0.05), 1.39))
            maxWorldPerTexel = max(maxWorldPerTexel, 2 * max(light.range, 0.001) * coneTangent * spotShadowPass.texelSize)
            return MetalSpotShadowPass.Light(position: light.position, direction: light.direction,
                                             range: light.range, outerConeAngle: light.outerConeAngle, slice: slice)
        }
        spotShadowNormalOffset = shadowSettings.normalBias * maxWorldPerTexel
        return lights
    }

    private func updateShadowDiagnostics(submission: SceneRenderSubmission,
                                         shadowFrame: MetalShadowFrame,
                                         pointLights: [MetalPointShadowPass.Light],
                                         spotLights: [MetalSpotShadowPass.Light]) {
        let pointRequested = submission.lights.reduce(0) { $0 + ($1.type == .point && $1.castsShadows ? 1 : 0) }
        let spotRequested = submission.lights.reduce(0) { $0 + ($1.type == .spot && $1.castsShadows ? 1 : 0) }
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
            shadowCasterMeshCount: submission.shadowItems.count
        )
    }

}


private struct RealisticPreviewUploadedFrameKey: Equatable {
    var requestKey: RealisticPreviewRequestKey
    var sampleCount: Int

    init(frame: RealisticPreviewWorker.CompletedFrame) {
        self.requestKey = frame.key
        self.sampleCount = frame.sampleCount
    }
}
