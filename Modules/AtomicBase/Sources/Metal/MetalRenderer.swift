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
    public var environmentTexture: MTLTexture?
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

    private var pipeline: MTLRenderPipelineState?
    /// Forward pipeline matching the live view's MSAA sample count. The plain `pipeline`
    /// stays single-sample for the offscreen still render (which anti-aliases by supersampling).
    private var multisampleForwardPipeline: MTLRenderPipelineState?
    private var viewportGridPlanePipeline: MTLRenderPipelineState?
    /// Same shaders as the old line-grid path but single-sample: the overlay world lines
    /// (e.g. light gizmos) draw into the resolved drawable after the MSAA pass, so their
    /// pipeline must match that target's sample count of 1.
    private var viewportOverlayLinePipeline: MTLRenderPipelineState?
    private var viewportIconPipeline: MTLRenderPipelineState?
    private var skyboxPipeline: MTLRenderPipelineState?
    private var dummyEnvironmentTexture: MTLTexture?
    private var downsamplePipeline: MTLRenderPipelineState?
    /// Single-sample depth resolved from the MSAA forward pass, so the post-resolve passes
    /// (selection mask/outline, wire, overlays) keep their single-sample pipelines and depth.
    private var resolvedDepthTexture: MTLTexture?
    private var depthState: MTLDepthStencilState?
    private var depthReadOnlyState: MTLDepthStencilState?
    private var depthAlwaysReadOnlyState: MTLDepthStencilState?
    private var defaultSamplerState: MTLSamplerState?
    private var shadowSamplerState: MTLSamplerState?
    private var viewportGridPlaneVertexBuffer: MTLBuffer?
    private var viewportGridPlaneVertexCount = 0
    private var viewportGridPlaneBufferSettings: RendererViewportGridSettings?
    // Overlay vertex buffers are rewritten by the CPU every frame, so they are sliced
    // per frame in flight; all other GPU resources are immutable after creation.
    private static let maxFramesInFlight = 3
    private let framesInFlight = MetalFramesInFlight(maxFramesInFlight: MetalRenderer.maxFramesInFlight)
    private var viewportOverlayLineVertexBuffers: [MTLBuffer?] = Array(repeating: nil, count: MetalRenderer.maxFramesInFlight)
    private var viewportIconVertexBuffers: [MTLBuffer?] = Array(repeating: nil, count: MetalRenderer.maxFramesInFlight)

    private weak var view: MTKView?
    private var library: MTLLibrary?
    private var time: Float = 0.0
    private var lastFrameTimestamp: CFTimeInterval?
    private let sceneRenderCollector: SceneRenderCollector
    private let resourceCache: MetalResourceCache
    private let materialBinder: MetalMaterialBinder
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
    private let environmentIBLPass: MetalEnvironmentIBLPass
    private let realisticPreviewPass: MetalRealisticPreviewPass
    private let realisticPreviewWorker = RealisticPreviewWorker(renderer: FirstHitPreviewRenderer(maximumDimension: 360))
    private var realisticPreviewTextures: [MTLTexture?] = Array(repeating: nil, count: MetalRenderer.maxFramesInFlight)
    private var realisticPreviewTextureWriteIndex = 0
    private var realisticPreviewDisplayedTexture: MTLTexture?
    private var realisticPreviewUploadedFrameKey: RealisticPreviewUploadedFrameKey?
    private var dummyEnvironmentCubeTexture: MTLTexture?
    private var dummyPointShadowCubeArray: MTLTexture?
    private var dummySpotShadowArray: MTLTexture?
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
        self.shadowPass = MetalShadowPass(device: device)
        self.pointShadowPass = MetalPointShadowPass(device: device)
        self.spotShadowPass = MetalSpotShadowPass(device: device, mapSize: self.shadowSettings.spotShadowMapSize)
        self.selectionOutlinePass = MetalSelectionOutlinePass(device: device)
        self.selectionWirePass = MetalSelectionWirePass(device: device)
        self.environmentIBLPass = MetalEnvironmentIBLPass(device: device)
        self.realisticPreviewPass = MetalRealisticPreviewPass(
            device: device,
            maximumDimension: realisticPreviewMaximumDimension,
            frameSlotCount: Self.maxFramesInFlight
        )
    }

    public func attachTo(view: MTKView) throws {
        self.view = view

        configure(view: view)
        let lib = try loadCoreResourcesIfNeeded()
        // Live-view forward pipeline matching the view's MSAA sample count (the offscreen
        // path keeps the single-sample `pipeline`). The grid is drawn in the same MSAA pass,
        // so its pipeline also takes the view's sample count.
        multisampleForwardPipeline = sampleCount > 1
            ? try MetalPipelineFactory.makeForwardPipelineState(device: device, library: lib, view: view)
            : nil
        viewportGridPlanePipeline = try MetalPipelineFactory.makeViewportGridPlanePipelineState(device: device, library: lib, view: view)
        // Overlay lines render into the resolved single-sample drawable, not the MSAA pass.
        viewportOverlayLinePipeline = try MetalPipelineFactory.makeViewportGridPipelineState(
            device: device,
            library: lib,
            view: view,
            sampleCount: 1
        )
        skyboxPipeline = try MetalPipelineFactory.makeSkyboxPipelineState(device: device, library: lib, view: view)
        viewportIconPipeline = try MetalPipelineFactory.makeViewportIconPipelineState(device: device, library: lib, view: view)
        try selectionOutlinePass.configure(library: lib, view: view)
        try selectionWirePass.configure(library: lib, view: view)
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
        pipeline = try MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: lib,
            colorPixelFormat: configuration.colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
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
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
        defaultSamplerState = MetalPipelineFactory.makeDefaultSamplerState(device: device)
        shadowSamplerState = MetalPipelineFactory.makeShadowSamplerState(device: device)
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

        guard let pipeline else {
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
        let useMSAA = sampleCount > 1 && multisampleForwardPipeline != nil && resolvedDepthTexture != nil
        if useMSAA {
            rpd.depthAttachment.storeAction = .storeAndMultisampleResolve
            rpd.depthAttachment.resolveTexture = resolvedDepthTexture
            rpd.depthAttachment.depthResolveFilter = .sample0
        } else {
            rpd.depthAttachment.storeAction = .store
        }
        let postForwardDepth = useMSAA ? resolvedDepthTexture : rpd.depthAttachment.texture
        // `pipeline` here is the unwrapped local from the earlier guard; `useMSAA` already
        // implies `multisampleForwardPipeline != nil`, so this stays non-optional.
        let forwardPipeline: MTLRenderPipelineState = useMSAA ? (multisampleForwardPipeline ?? pipeline) : pipeline

        // Rebuild the IBL maps if the HDR environment changed (cached, so a no-op otherwise).
        environmentIBLPass.build(from: environmentTexture, commandQueue: queue)

        // Spot-light perspective shadows must be resolved and rendered *before* the frame uniforms
        // are built: each spot's view-projection is uploaded in FrameUniforms.spotShadowViewProj.
        let spotShadowLights = resolveSpotShadowLights(from: submission)
        spotShadowPass.render(submission: submission, lights: spotShadowLights,
                              commandBuffer: cmd, resourceCache: resourceCache, stats: &frameStats)

        var frameU = makeFrameUniforms(
            submission: submission,
            viewProjection: vp,
            cameraPosition: cameraPosition,
            shadowFrame: shadowFrame
        )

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

        guard let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
            frameStats.frameStatus = .skippedDrawableUnavailable
            cmd.commit()
            return
        }

        // The procedural sky fills the background before geometry (depth writes off), so the
        // scene draws over it where it exists and the sky shows through everywhere else.
        drawSkyIfNeeded(environment: submission.environment,
                        frameUniforms: frameU,
                        viewProjection: viewProjectionMatrix,
                        cameraPosition: cameraPosition,
                        encoder: enc)

        encodeForwardPass(
            submission: submission,
            frameUniforms: &frameU,
            pipeline: forwardPipeline,
            viewportSize: view?.drawableSize ?? .zero,
            drawsViewportGrid: true,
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
            drawViewportOverlaysIfNeeded(
                frameUniforms: frameU,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: view?.drawableSize ?? .zero,
                frameSlot: frameSlot,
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
              let pipeline,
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
        // Rebuild the IBL maps if the HDR environment changed (cached, so a no-op otherwise).
        environmentIBLPass.build(from: environmentTexture, commandQueue: queue)

        // Spot-light shadows before the frame uniforms (their view-projections feed FrameUniforms).
        let spotShadowLights = resolveSpotShadowLights(from: submission)
        spotShadowPass.render(submission: submission, lights: spotShadowLights,
                              commandBuffer: cmd, resourceCache: resourceCache, stats: &stats)

        var frameU = makeFrameUniforms(
            submission: submission,
            viewProjection: viewProjectionMatrix.metalSIMD,
            cameraPosition: cameraPosition,
            shadowFrame: shadowFrame
        )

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
        encodeForwardPass(
            submission: submission,
            frameUniforms: &frameU,
            pipeline: pipeline,
            viewportSize: CGSize(width: renderWidth, height: renderHeight),
            drawsViewportGrid: false,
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

    private func makeFrameUniforms(
        submission: SceneRenderSubmission,
        viewProjection: matrix_float4x4,
        cameraPosition: Vector3,
        shadowFrame: MetalShadowFrame
    ) -> GPUFrameUniforms {
        let environmentUniforms = environmentLightingUniforms(from: submission.environment)
        let cascades = shadowFrame.cascadeViewProjections
        let identityMatrix = Matrix4x4.identity().metalSIMD
        let cascadeMatrix: (Int) -> simd_float4x4 = { $0 < cascades.count ? cascades[$0].metalSIMD : identityMatrix }
        let splits = shadowFrame.cascadeSplitDepths
        let cascadeSplit: (Int) -> Float = { $0 < splits.count ? splits[$0] : .greatestFiniteMagnitude }
        let texelSizes = shadowFrame.cascadeTexelWorldSizes
        let cascadeTexel: (Int) -> Float = { $0 < texelSizes.count ? texelSizes[$0] : 1 }
        let forward = shadowFrame.cameraForward
        let spotViewProjections = spotShadowPass.sliceViewProjections
        let spotMatrix: (Int) -> simd_float4x4 = { $0 < spotViewProjections.count ? spotViewProjections[$0].metalSIMD : identityMatrix }
        let spotShadowCount = spotShadowSlices.reduce(0) { $0 + ($1 >= 0 ? 1 : 0) }
        return GPUFrameUniforms(
            viewProj: viewProjection,
            cameraPositionAndTime: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, time),
            ambientColorAndLightCount: SIMD4<Float>(
                submission.ambientLight.x,
                submission.ambientLight.y,
                submission.ambientLight.z,
                Float(submission.lights.count)
            ),
            rendererOptions: SIMD4<Float>(
                Float(debugViewMode.rawValue),
                exposure,
                Float(toneMappingMode.rawValue),
                Float(shadowFrame.lightIndex)
            ),
            environmentLighting: environmentUniforms.diffuse,
            environmentSpecularLighting: environmentUniforms.specular,
            shadowCascade0: cascadeMatrix(0),
            shadowCascade1: cascadeMatrix(1),
            shadowCascade2: cascadeMatrix(2),
            shadowCascade3: cascadeMatrix(3),
            shadowCascadeSplits: SIMD4<Float>(cascadeSplit(0), cascadeSplit(1), cascadeSplit(2), cascadeSplit(3)),
            shadowCascadeTexelSizes: SIMD4<Float>(cascadeTexel(0), cascadeTexel(1), cascadeTexel(2), cascadeTexel(3)),
            shadowOptions: SIMD4<Float>(
                shadowFrame.isEnabled && shadowSettings.isEnabled ? 1.0 : 0.0,
                1.0 / Float(shadowSettings.mapSize),
                shadowSettings.bias,
                shadowSettings.slopeBias
            ),
            shadowParameters: SIMD4<Float>(shadowSettings.strength, shadowSettings.softness, Float(cascades.count), shadowSettings.normalBias),
            cameraForward: SIMD4<Float>(forward.x, forward.y, forward.z, 0),
            iblParameters: SIMD4<Float>(
                environmentIBLPass.hasDiffuseIBL ? 1.0 : 0.0,
                environmentIBLPass.hasSpecularIBL ? 1.0 : 0.0,
                environmentIBLPass.maxSpecularMip,
                environmentIntensity
            ),
            spotShadowViewProj0: spotMatrix(0),
            spotShadowViewProj1: spotMatrix(1),
            spotShadowViewProj2: spotMatrix(2),
            spotShadowViewProj3: spotMatrix(3),
            spotShadowParams: SIMD4<Float>(
                spotShadowPass.texelSize,
                Float(spotShadowCount),
                spotShadowNormalOffset,
                0
            )
        )
    }

    /// Draws the procedural gradient sky as a fullscreen triangle at the start of the forward
    /// pass. Depth writes are off (read-only "always" state), so scene geometry drawn after it
    /// overwrites the sky wherever it exists. No-op for other background modes.
    private func drawSkyIfNeeded(environment: SceneEnvironment,
                                 frameUniforms: GPUFrameUniforms,
                                 viewProjection: Matrix4x4,
                                 cameraPosition: Vector3,
                                 encoder: MTLRenderCommandEncoder) {
        guard case let .proceduralSky(sky) = environment.background,
              let skyboxPipeline,
              let depthAlwaysReadOnlyState else {
            return
        }

        let zenith = sky.colorEncoding.decodeToLinear(sky.zenithColor)
        let horizon = sky.colorEncoding.decodeToLinear(sky.horizonColor)
        let ground = sky.colorEncoding.decodeToLinear(sky.groundColor)
        let sun = sky.colorEncoding.decodeToLinear(sky.sunColor)
        let sunDir = sky.sunDirection.normalized()

        var frame = frameUniforms
        var uniforms = GPUSkyUniforms(
            inverseViewProj: viewProjection.inverse.metalSIMD,
            cameraPosition: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1),
            zenithColor: SIMD4<Float>(zenith.x, zenith.y, zenith.z, 1),
            horizonColor: SIMD4<Float>(horizon.x, horizon.y, horizon.z, 1),
            groundColor: SIMD4<Float>(ground.x, ground.y, ground.z, 1),
            sunDirection: SIMD4<Float>(sunDir.x, sunDir.y, sunDir.z, sky.sunGlowExponent),
            sunColor: SIMD4<Float>(sun.x, sun.y, sun.z, sky.sunIntensity),
            // An equirect HDR, when set, replaces the gradient (procedural stays the default).
            environment: SIMD4<Float>(environmentTexture != nil ? 1 : 0, environmentIntensity, 0, 0)
        )

        encoder.setRenderPipelineState(skyboxPipeline)
        encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSkyUniforms>.stride, index: 1)
        // texture(0) must always be bound even on the procedural path; the shader gates use.
        encoder.setFragmentTexture(environmentTexture ?? placeholderEnvironmentTexture(), index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    /// 1×1 fallback so the sky pipeline always has a texture bound; the shader ignores it
    /// unless an environment is active.
    private func placeholderEnvironmentTexture() -> MTLTexture? {
        if let dummyEnvironmentTexture { return dummyEnvironmentTexture }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Float16] = [0, 0, 0, 1]
        texture?.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                         withBytes: &pixel, bytesPerRow: 4 * MemoryLayout<Float16>.size)
        dummyEnvironmentTexture = texture
        return texture
    }

    /// A 1×1 black cubemap, bound to the IBL texture slots when no HDR environment is
    /// loaded so the forward shader always has a valid cube to (not) sample.
    private func placeholderEnvironmentCubeTexture() -> MTLTexture? {
        if let dummyEnvironmentCubeTexture { return dummyEnvironmentCubeTexture }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba16Float, size: 1, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Float16] = [0, 0, 0, 1]
        for face in 0..<6 {
            texture?.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, slice: face,
                             withBytes: &pixel,
                             bytesPerRow: 4 * MemoryLayout<Float16>.size,
                             bytesPerImage: 4 * MemoryLayout<Float16>.size)
        }
        dummyEnvironmentCubeTexture = texture
        return texture
    }

    /// 1×1 cube array bound to the point-shadow slot when no shadow-casting point light exists, so
    /// the `texturecube_array` shader binding is always valid. Never sampled (shadowData gates it).
    private func placeholderPointShadowCubeArray() -> MTLTexture? {
        if let dummyPointShadowCubeArray { return dummyPointShadowCubeArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .typeCubeArray
        descriptor.pixelFormat = .r32Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        dummyPointShadowCubeArray = device.makeTexture(descriptor: descriptor)
        return dummyPointShadowCubeArray
    }

    /// 1×1 depth array bound to the spot-shadow slot when no shadow-casting spot light exists, so the
    /// `depth2d_array` shader binding is always valid. Never sampled (shadowData.y gates it).
    private func placeholderSpotShadowArray() -> MTLTexture? {
        if let dummySpotShadowArray { return dummySpotShadowArray }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = .depth32Float
        descriptor.width = 1
        descriptor.height = 1
        descriptor.arrayLength = 1
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        dummySpotShadowArray = device.makeTexture(descriptor: descriptor)
        return dummySpotShadowArray
    }

    /// Shared scene forward pass used by both the live view path and the
    /// offscreen still render. Callers add view-only chrome (grid/overlays)
    /// after this returns; the offscreen path adds none.
    private func encodeForwardPass(
        submission: SceneRenderSubmission,
        frameUniforms: inout GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        viewportSize: CGSize,
        drawsViewportGrid: Bool,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        encoder.setRenderPipelineState(pipeline)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.back)

        if let sampler = defaultSamplerState {
            encoder.setFragmentSamplerState(sampler, index: 0)
        }
        if let shadowSamplerState {
            encoder.setFragmentSamplerState(shadowSamplerState, index: 1)
        }
        if let shadowDepthTexture = shadowPass.depthTexture {
            encoder.setFragmentTexture(shadowDepthTexture, index: 3)
        }
        // IBL textures: diffuse irradiance cube (8), prefiltered specular cube (9), BRDF LUT
        // (10). Placeholders are bound when no HDR is loaded so the shader always has valid
        // textures; the iblParameters flags keep it from sampling them in that case.
        encoder.setFragmentTexture(environmentIBLPass.irradianceTexture ?? placeholderEnvironmentCubeTexture(), index: 8)
        encoder.setFragmentTexture(environmentIBLPass.prefilteredTexture ?? placeholderEnvironmentCubeTexture(), index: 9)
        encoder.setFragmentTexture(environmentIBLPass.brdfLUTTexture ?? placeholderEnvironmentTexture(), index: 10)
        // Point-light shadow cube array; the per-light shadowData slice (-1 = none) gates sampling.
        encoder.setFragmentTexture(pointShadowPass.cubeArray ?? placeholderPointShadowCubeArray(), index: 11)
        // Spot-light shadow map array; the per-light shadowData.y slice (-1 = none) gates sampling.
        encoder.setFragmentTexture(spotShadowPass.depthArray ?? placeholderSpotShadowArray(), index: 12)

        encoder.setViewport(MTLViewport(
            originX: 0, originY: 0,
            width: Double(viewportSize.width),
            height: Double(viewportSize.height),
            znear: 0, zfar: 1
        ))
        encoder.setTriangleFillMode(isWireframeModeEnabled ? .lines : .fill)

        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        let gpuLights = submission.lights.isEmpty
            ? [GPULight.empty]
            : submission.lights.enumerated().map { index, light in
                gpuLight(from: light,
                         pointShadowSlice: pointShadowSlices.indices.contains(index) ? pointShadowSlices[index] : -1,
                         spotShadowSlice: spotShadowSlices.indices.contains(index) ? spotShadowSlices[index] : -1)
            }
        gpuLights.withUnsafeBytes { bytes in
            if let baseAddress = bytes.baseAddress {
                encoder.setFragmentBytes(baseAddress, length: bytes.count, index: 2)
            }
        }

        let backgroundItems = submission.renderItems.filter { $0.renderLayer == .background }
        let mainItems = submission.renderItems.filter { $0.renderLayer == .main }

        if !backgroundItems.isEmpty {
            // Background meshes are real scene surfaces drawn first: they receive lighting/shadows
            // and write depth, so later main geometry can cover them instead of fighting them.
            encoder.setDepthStencilState(depthState)
            drawRenderItems(backgroundItems, encoder: encoder, stats: &stats)
        }

        if drawsViewportGrid {
            drawViewportGridIfNeeded(frameUniforms: frameUniforms, encoder: encoder)
        }

        if !mainItems.isEmpty {
            encoder.setRenderPipelineState(pipeline)
            encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setDepthStencilState(depthState)
            drawRenderItems(mainItems, encoder: encoder, stats: &stats)
        }
    }

    private func drawRenderItems(_ items: [RenderItem],
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats) {
        for item in items {
            drawMesh(item: item, encoder: encoder, stats: &stats)
        }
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

    private func drawMesh(item: RenderItem, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }
        
        encoder.setCullMode(MetalMaterialBinder.metalCullMode(for: item.material?.cullMode ?? .back))
        materialBinder.bind(item.material, encoder: encoder, stats: &stats)
        
        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
        
        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        
        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: buffers.indexCount, indexType: .uint16, indexBuffer: indexBuffer, indexBufferOffset: 0)
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
        stats.drawCallCount += 1
        stats.drawnVertexCount += mesh.vertices.count
        stats.drawnTriangleCount += triangleCount(for: mesh)
    }

    private func triangleCount(for mesh: Mesh) -> Int {
        if mesh.indices.isEmpty {
            return mesh.vertices.count / 3
        }
        return mesh.indices.count / 3
    }

    private func drawViewportGridIfNeeded(
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let settings = viewportGrid, settings.isEnabled else { return }
        if settings.visibility == .topSideOnly, frameUniforms.cameraPositionAndTime.y < settings.elevation {
            return
        }
        ensureViewportGridPlaneVertexBuffer(for: settings)

        guard let viewportGridPlanePipeline,
              let viewportGridPlaneVertexBuffer,
              viewportGridPlaneVertexCount > 0 else {
            return
        }

        var frameUniforms = frameUniforms
        var gridUniforms = viewportGridUniforms(for: settings)
        encoder.setRenderPipelineState(viewportGridPlanePipeline)
        // The viewport grid is an underlay between background surfaces and regular scene geometry.
        // It never writes depth and does not depth-test against coplanar floors; scene geometry
        // drawn after it owns those pixels.
        encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setTriangleFillMode(.fill)
        encoder.setVertexBuffer(viewportGridPlaneVertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&gridUniforms, length: MemoryLayout<GPUViewportGridUniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: viewportGridPlaneVertexCount)
    }

    private func ensureViewportGridPlaneVertexBuffer(for settings: RendererViewportGridSettings) {
        guard viewportGridPlaneVertexBuffer == nil || viewportGridPlaneBufferSettings != settings else { return }

        let vertices = makeViewportGridPlaneVertices(settings: settings)
        viewportGridPlaneVertexCount = vertices.count
        viewportGridPlaneVertexBuffer = vertices.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: [])
        }
        viewportGridPlaneBufferSettings = settings
    }

    private func makeViewportGridPlaneVertices(settings: RendererViewportGridSettings) -> [GPUViewportGridPlaneVertex] {
        let extent = settings.extent
        let y = settings.elevation
        return [
            GPUViewportGridPlaneVertex(position: SIMD3<Float>(-extent, y, -extent)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>( extent, y, -extent)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>(-extent, y,  extent)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>( extent, y, -extent)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>( extent, y,  extent)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>(-extent, y,  extent))
        ]
    }

    private func viewportGridUniforms(for settings: RendererViewportGridSettings) -> GPUViewportGridUniforms {
        GPUViewportGridUniforms(
            minorColorAlpha: SIMD4<Float>(settings.minorColor.x, settings.minorColor.y, settings.minorColor.z, settings.minorAlpha),
            majorColorAlpha: SIMD4<Float>(settings.majorColor.x, settings.majorColor.y, settings.majorColor.z, settings.majorAlpha),
            xAxisColorAlpha: SIMD4<Float>(settings.xAxisColor.x, settings.xAxisColor.y, settings.xAxisColor.z, settings.axisAlpha),
            zAxisColorAlpha: SIMD4<Float>(settings.zAxisColor.x, settings.zAxisColor.y, settings.zAxisColor.z, settings.axisAlpha),
            spacingAndLineWidths: SIMD4<Float>(settings.spacing,
                                               Float(settings.majorLineEvery),
                                               settings.minorLineWidthPixels,
                                               settings.majorLineWidthPixels),
            axisAndFade: SIMD4<Float>(settings.axisLineWidthPixels,
                                      settings.fadeStartDistance,
                                      settings.fadeEndDistance,
                                      0)
        )
    }

    private func drawViewportOverlaysIfNeeded(
        frameUniforms: GPUFrameUniforms,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let settings = viewportOverlays, settings.isEnabled else {
            return
        }

        drawViewportOverlayWorldLinesIfNeeded(
            lines: settings.lines3D,
            frameUniforms: frameUniforms,
            frameSlot: frameSlot,
            encoder: encoder
        )
        drawViewportOverlayScreenPrimitivesIfNeeded(
            settings: settings,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize,
            frameSlot: frameSlot,
            encoder: encoder
        )
    }

    private func drawViewportOverlayWorldLinesIfNeeded(
        lines: [RendererOverlayLine3D],
        frameUniforms: GPUFrameUniforms,
        frameSlot: Int,
        encoder: MTLRenderCommandEncoder
    ) {
        guard !lines.isEmpty, let viewportOverlayLinePipeline else { return }

        // Both depth-mode groups share one frame-slot buffer at different offsets;
        // separate uploads at offset zero would alias because the GPU reads buffer
        // contents at execution time, not encoding time.
        let depthTestedVertices = makeViewportOverlayLineVertices(
            lines: lines.filter { $0.depthMode == .depthTested }
        )
        let alwaysVisibleVertices = makeViewportOverlayLineVertices(
            lines: lines.filter { $0.depthMode == .alwaysVisible }
        )
        let vertices = depthTestedVertices + alwaysVisibleVertices
        guard !vertices.isEmpty else { return }

        let vertexStride = MemoryLayout<GPUViewportGridVertex>.stride
        let byteCount = vertices.count * vertexStride
        guard let buffer = overlayVertexBuffer(in: &viewportOverlayLineVertexBuffers, slot: frameSlot, byteCount: byteCount) else {
            return
        }
        vertices.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return }
            memcpy(buffer.contents(), source, byteCount)
        }

        var frameUniforms = frameUniforms
        encoder.setRenderPipelineState(viewportOverlayLinePipeline)
        encoder.setCullMode(.none)
        encoder.setTriangleFillMode(.fill)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        if !depthTestedVertices.isEmpty {
            encoder.setDepthStencilState(depthReadOnlyState)
            encoder.setVertexBuffer(buffer, offset: 0, index: 0)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: depthTestedVertices.count)
        }
        if !alwaysVisibleVertices.isEmpty {
            encoder.setDepthStencilState(depthAlwaysReadOnlyState)
            encoder.setVertexBuffer(buffer, offset: depthTestedVertices.count * vertexStride, index: 0)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: alwaysVisibleVertices.count)
        }
    }

    private func makeViewportOverlayLineVertices(lines: [RendererOverlayLine3D]) -> [GPUViewportGridVertex] {
        var vertices: [GPUViewportGridVertex] = []
        vertices.reserveCapacity(lines.count * 2)

        for line in lines {
            let color = SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha)
            vertices.append(GPUViewportGridVertex(
                position: SIMD3<Float>(line.start.x, line.start.y, line.start.z),
                color: color
            ))
            vertices.append(GPUViewportGridVertex(
                position: SIMD3<Float>(line.end.x, line.end.y, line.end.z),
                color: color
            ))
        }

        return vertices
    }

    private func drawViewportOverlayScreenPrimitivesIfNeeded(
        settings: RendererViewportOverlaySettings,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        encoder: MTLRenderCommandEncoder
    ) {
        guard (!settings.icons.isEmpty || !settings.screenLines.isEmpty || !settings.projectedLines.isEmpty),
              drawableSize.width > 0,
              drawableSize.height > 0,
              let viewportIconPipeline else {
            return
        }

        let vertices = makeViewportOverlayVertices(
            settings: settings,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        )
        guard !vertices.isEmpty else { return }

        let byteCount = vertices.count * MemoryLayout<GPUViewportIconVertex>.stride
        guard let buffer = overlayVertexBuffer(in: &viewportIconVertexBuffers, slot: frameSlot, byteCount: byteCount) else {
            return
        }

        vertices.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return }
            memcpy(buffer.contents(), source, byteCount)
        }

        encoder.setRenderPipelineState(viewportIconPipeline)
        encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setTriangleFillMode(.fill)
        encoder.setVertexBuffer(buffer, offset: 0, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertices.count)
    }

    private func overlayVertexBuffer(
        in buffers: inout [MTLBuffer?],
        slot: Int,
        byteCount: Int
    ) -> MTLBuffer? {
        if let buffer = buffers[slot], buffer.length >= byteCount {
            return buffer
        }

        let length = max(byteCount, (buffers[slot]?.length ?? 0) * 2, 4096)
        let buffer = device.makeBuffer(length: length, options: [])
        buffers[slot] = buffer
        return buffer
    }

    private func makeViewportOverlayVertices(
        settings: RendererViewportOverlaySettings,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> [GPUViewportIconVertex] {
        var vertices: [GPUViewportIconVertex] = []
        vertices.reserveCapacity(settings.icons.count * 64 + settings.screenLines.count * 6 + settings.projectedLines.count * 18)

        for icon in settings.icons {
            guard let screenPosition = project(
                worldPosition: icon.worldPosition,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ) else {
                continue
            }

            appendViewportIcon(
                icon,
                at: screenPosition,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        for line in settings.screenLines {
            appendLine(
                from: SIMD2<Float>(line.start.x, line.start.y),
                to: SIMD2<Float>(line.end.x, line.end.y),
                color: SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha),
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        for line in settings.projectedLines {
            guard let start = project(
                worldPosition: line.start,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ),
            let end = project(
                worldPosition: line.end,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ) else {
                continue
            }

            let color = SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha)
            appendLine(
                from: start,
                to: end,
                color: color,
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
            appendArrowHeadIfNeeded(
                at: end,
                from: start,
                lengthInPixels: line.arrowHeadLengthInPixels,
                widthInPixels: line.arrowHeadWidthInPixels,
                color: color,
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        return vertices
    }

    private func project(
        worldPosition: Vector3,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> SIMD2<Float>? {
        let clip = viewProjectionMatrix * Vector4(worldPosition.x, worldPosition.y, worldPosition.z, 1)
        guard clip.w > 0.000001 else { return nil }

        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        guard ndcX >= -1.05, ndcX <= 1.05, ndcY >= -1.05, ndcY <= 1.05 else {
            return nil
        }

        return SIMD2<Float>(
            (ndcX + 1) * 0.5 * Float(drawableSize.width),
            (1 - ndcY) * 0.5 * Float(drawableSize.height)
        )
    }

    private func appendViewportIcon(
        _ icon: RendererOverlayIcon,
        at center: SIMD2<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let color = SIMD4<Float>(icon.color.x, icon.color.y, icon.color.z, 0.95)
        let selectedColor = SIMD4<Float>(1, 1, 1, 0.92)
        let size = icon.sizeInPixels
        let half = size * 0.5

        if icon.isHighlighted {
            appendCircle(
                center: center,
                radius: half + 6,
                segments: 28,
                color: selectedColor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        switch icon.glyph {
        case .camera:
            appendCameraIcon(center: center, size: size, color: color, drawableSize: drawableSize, vertices: &vertices)
        case .lightbulb:
            appendLightbulbIcon(center: center, size: size, color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    private func appendCameraIcon(
        center: SIMD2<Float>,
        size: Float,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = size * 0.5
        let left = center.x - half * 0.65
        let right = center.x + half * 0.28
        let top = center.y - half * 0.35
        let bottom = center.y + half * 0.35
        let lensTip = center + SIMD2<Float>(half * 0.78, 0)

        appendPolyline(
            [
                SIMD2<Float>(left, top),
                SIMD2<Float>(right, top),
                SIMD2<Float>(right, bottom),
                SIMD2<Float>(left, bottom),
                SIMD2<Float>(left, top)
            ],
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendLine(from: SIMD2<Float>(right, top), to: lensTip, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: lensTip, to: SIMD2<Float>(right, bottom), color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: center + SIMD2<Float>(-half * 0.35, -half * 0.35), to: center + SIMD2<Float>(-half * 0.15, -half * 0.65), color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: center + SIMD2<Float>(-half * 0.05, -half * 0.35), to: center + SIMD2<Float>(half * 0.15, -half * 0.65), color: color, drawableSize: drawableSize, vertices: &vertices)
    }

    private func appendLightbulbIcon(
        center: SIMD2<Float>,
        size: Float,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = size * 0.5
        appendCircle(
            center: center + SIMD2<Float>(0, -half * 0.12),
            radius: half * 0.42,
            segments: 22,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendPolyline(
            [
                center + SIMD2<Float>(-half * 0.22, half * 0.28),
                center + SIMD2<Float>(half * 0.22, half * 0.28),
                center + SIMD2<Float>(half * 0.16, half * 0.56),
                center + SIMD2<Float>(-half * 0.16, half * 0.56),
                center + SIMD2<Float>(-half * 0.22, half * 0.28)
            ],
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )

        let rayInner = half * 0.62
        let rayOuter = half * 0.86
        for angle in stride(from: Float.pi * 0.05, through: Float.pi * 0.95, by: Float.pi / 5) {
            let direction = SIMD2<Float>(cos(angle), -sin(angle))
            appendLine(
                from: center + direction * rayInner,
                to: center + direction * rayOuter,
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    private func appendCircle(
        center: SIMD2<Float>,
        radius: Float,
        segments: Int,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard segments >= 3 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * Float.pi * 2
            let a1 = Float(index + 1) / Float(segments) * Float.pi * 2
            appendLine(
                from: center + SIMD2<Float>(cos(a0), sin(a0)) * radius,
                to: center + SIMD2<Float>(cos(a1), sin(a1)) * radius,
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    private func appendPolyline(
        _ points: [SIMD2<Float>],
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard points.count >= 2 else { return }
        for index in 0..<(points.count - 1) {
            appendLine(from: points[index], to: points[index + 1], color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    private func appendArrowHeadIfNeeded(
        at tip: SIMD2<Float>,
        from start: SIMD2<Float>,
        lengthInPixels: Float,
        widthInPixels: Float,
        color: SIMD4<Float>,
        thicknessInPixels: Float,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard lengthInPixels > 0, widthInPixels > 0 else { return }

        let delta = tip - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }

        let direction = delta / length
        let perpendicular = SIMD2<Float>(-direction.y, direction.x)
        let base = tip - direction * lengthInPixels
        appendLine(
            from: tip,
            to: base + perpendicular * widthInPixels,
            color: color,
            thicknessInPixels: thicknessInPixels,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendLine(
            from: tip,
            to: base - perpendicular * widthInPixels,
            color: color,
            thicknessInPixels: thicknessInPixels,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    private func appendLine(
        from start: SIMD2<Float>,
        to end: SIMD2<Float>,
        color: SIMD4<Float>,
        thicknessInPixels: Float = 2.3,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let delta = end - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }

        let normal = SIMD2<Float>(-delta.y, delta.x) / length
        let halfThickness = max(0.5, thicknessInPixels * 0.5)
        let offset = normal * halfThickness
        appendQuad(
            start - offset,
            start + offset,
            end + offset,
            end - offset,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    private func appendQuad(
        _ p0: SIMD2<Float>,
        _ p1: SIMD2<Float>,
        _ p2: SIMD2<Float>,
        _ p3: SIMD2<Float>,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let v0 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p0, drawableSize: drawableSize), color: color)
        let v1 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p1, drawableSize: drawableSize), color: color)
        let v2 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p2, drawableSize: drawableSize), color: color)
        let v3 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p3, drawableSize: drawableSize), color: color)
        vertices.append(contentsOf: [v0, v1, v2, v0, v2, v3])
    }

    private func normalizedDevicePosition(from screenPosition: SIMD2<Float>, drawableSize: CGSize) -> SIMD2<Float> {
        SIMD2<Float>(
            screenPosition.x / max(Float(drawableSize.width), 1) * 2 - 1,
            1 - screenPosition.y / max(Float(drawableSize.height), 1) * 2
        )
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

    private func environmentLightingUniforms(from environment: SceneEnvironment) -> (diffuse: SIMD4<Float>, specular: SIMD4<Float>) {
        if let imageBasedLighting = environment.imageBasedLighting {
            let diffuse = imageBasedLighting.colorEncoding.decodeToLinear(imageBasedLighting.diffuseColor)
            let specular = imageBasedLighting.colorEncoding.decodeToLinear(imageBasedLighting.specularColor)
            let diffuseIntensity = max(0, imageBasedLighting.diffuseIntensity)
            let specularIntensity = max(0, imageBasedLighting.specularIntensity)
            return (
                SIMD4<Float>(
                    diffuse.x * diffuseIntensity,
                    diffuse.y * diffuseIntensity,
                    diffuse.z * diffuseIntensity,
                    diffuseIntensity
                ),
                SIMD4<Float>(
                    specular.x * specularIntensity,
                    specular.y * specularIntensity,
                    specular.z * specularIntensity,
                    specularIntensity
                )
            )
        }

        guard let lighting = environment.lighting, lighting.intensity > 0 else {
            return (SIMD4<Float>(0, 0, 0, 0), SIMD4<Float>(0, 0, 0, 0))
        }

        let linearColor = lighting.colorEncoding.decodeToLinear(lighting.color)
        let intensity = max(0, lighting.intensity)
        let radiance = SIMD4<Float>(
            linearColor.x * intensity,
            linearColor.y * intensity,
            linearColor.z * intensity,
            intensity
        )
        return (radiance, radiance)
    }

    private func gpuLight(from light: RenderLight, pointShadowSlice: Int, spotShadowSlice: Int) -> GPULight {
        let type: Float
        switch light.type {
        case .directional: type = 1.0
        case .spot: type = 2.0
        default: type = 0.0 // .point (.ambient is folded into ambient light, never reaches here)
        }

        // cos(inner) ≥ cos(outer) so the shader's smoothstep(cosOuter, cosInner, cosAngle) increases
        // toward the cone axis; clamp the inner half-angle to the outer to keep that ordering.
        let outer = max(light.outerConeAngle, 0.0001)
        let cosOuter = cos(outer)
        let cosInner = cos(max(min(light.innerConeAngle, outer), 0))

        return GPULight(
            positionAndType: SIMD4<Float>(light.position.x, light.position.y, light.position.z, type),
            directionAndRange: SIMD4<Float>(light.direction.x, light.direction.y, light.direction.z, max(light.range, 0.001)),
            colorAndIntensity: SIMD4<Float>(light.color.x, light.color.y, light.color.z, light.intensity),
            shadowData: SIMD4<Float>(Float(pointShadowSlice), Float(spotShadowSlice), cosInner, cosOuter)
        )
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
