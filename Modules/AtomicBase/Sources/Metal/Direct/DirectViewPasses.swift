import Metal

/// One generation of the stock raster passes of a direct view: its pipelines, per-frame buffers and
/// attachments.
///
/// It is built away from the main thread, then used by the view's render thread alone. A change of
/// sample count or shaders makes another generation (``DirectViewPassKey``), which the view takes up
/// between two frames: the frame being encoded keeps the one it started with, and nobody waits. Meshes
/// and textures come from the renderer's own resource cache.
final class DirectViewPasses: @unchecked Sendable {
    /// Counts the view's generations from 1.
    let generation: UInt64
    let sampleCount: Int

    private let device: MTLDevice
    private let resourceCache: MetalResourceCache
    private let colorPixelFormat: MTLPixelFormat
    private let forwardPass: MetalForwardRenderPass
    private let shadowPass: MetalShadowPass
    private let hostPasses: DirectHostPasses
    /// The shadow map's size and cascades now, of which a change of settings makes another map.
    private var shadowMapLayout: (size: Int, cascades: Int)?
    private var multisampleColor: MTLTexture?
    private var depth: MTLTexture?

    private static let depthPixelFormat = MTLPixelFormat.depth32Float

    /// Builds the passes. Compiles pipelines, so it belongs on a background queue.
    init(generation: UInt64, key: DirectViewPassKey, device: MTLDevice, library: MTLLibrary,
         resourceCache: MetalResourceCache, colorPixelFormat: MTLPixelFormat, frameSlotCount: Int) throws {
        self.generation = generation
        self.sampleCount = key.sampleCount
        self.device = device
        self.resourceCache = resourceCache
        self.colorPixelFormat = colorPixelFormat
        self.forwardPass = MetalForwardRenderPass(
            device: device, materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache, frameSlotCount: frameSlotCount)
        self.shadowPass = MetalShadowPass(device: device, frameSlotCount: frameSlotCount)
        self.hostPasses = try DirectHostPasses(graph: key.hostPasses, outputFormat: colorPixelFormat, device: device)

        try forwardPass.configureCore(library: library, colorPixelFormat: colorPixelFormat)
        if key.sampleCount > 1 {
            try forwardPass.configureView(library: library, formats: MetalViewFormats(
                colorPixelFormat: colorPixelFormat, depthStencilPixelFormat: Self.depthPixelFormat,
                sampleCount: key.sampleCount))
        }
        for definition in key.shaderMaterials {
            try forwardPass.registerShaderMaterial(definition, defaultLibrary: library)
        }
        try shadowPass.configure(library: library)
    }

    /// Encodes `frame` into `target` in the per-frame buffers of `frameSlot`: the stock passes and the host's,
    /// in the order of their graph. Without passes of the host's the stock ones draw straight into `target`.
    func encode(_ frame: DirectRenderFrame, look: DirectViewLook, into target: MTLTexture, frameSlot: Int,
                commandBuffer: MTLCommandBuffer) -> DirectEncodeResult {
        do {
            let plan = try hostPasses.plan(width: target.width, height: target.height)
            guard let textures = hostPasses.textures(for: plan, output: target) else { return .unavailable }

            for step in plan.steps {
                let isEncoded: Bool
                switch step {
                case .stock:
                    isEncoded = encodeStock(frame, look: look, into: textures[.sceneColor] ?? target,
                                            frameSlot: frameSlot, commandBuffer: commandBuffer)
                case .host(let index):
                    isEncoded = try hostPasses.encode(passAt: index, frame: frame, textures: textures,
                                                      commandBuffer: commandBuffer)
                }
                guard isEncoded else { return .unavailable }
            }
            return .encoded
        } catch {
            return .failed(RenderFailure(stage: "direct pass", message: "\(error)"))
        }
    }

    /// Draws the stock picture into `target`. False when Metal gave no encoder or attachment.
    private func encodeStock(_ frame: DirectRenderFrame, look: DirectViewLook, into target: MTLTexture,
                             frameSlot: Int, commandBuffer: MTLCommandBuffer) -> Bool {
        let clearColor = frame.environment.background.metalClearColor(rendererDefault: look.defaultClearColor)
        guard let passDescriptor = makePassDescriptor(target: target, clearColor: clearColor),
              let pipeline = forwardPass.pipelineForRenderPass(useMSAA: sampleCount > 1) else { return false }

        var stats = RendererStats()
        let snapshot = RenderFrameSnapshot(
            direct: frame, camera: frame.camera.snapshot(width: target.width, height: target.height),
            ambientLight: frame.environment.resolvedAmbientLight(rendererDefault: look.defaultAmbientLight),
            settings: look.settings,
            target: RenderFrameTargetSnapshot(width: target.width, height: target.height, sampleCount: sampleCount,
                                              colorFormat: look.colorFormat, depthStencilFormat: .depth32Float))
        let options = RasterPassBundle.forwardRenderOptions(from: look.settings)
        let environment = Self.environmentBindings
        forwardPass.beginFrame(waitsForShaderMaterials: false)

        let shadowFrame = encodeShadows(of: snapshot, frameSlot: frameSlot, commandBuffer: commandBuffer, stats: &stats)
        let shadows = shadowBindings(lightCount: snapshot.lights.count)
        let viewProjection = snapshot.camera.viewProjectionMatrix
        var uniforms = forwardPass.makeFrameUniforms(
            snapshot: snapshot, viewProjection: viewProjection.metalSIMD, cameraPosition: snapshot.camera.position,
            time: snapshot.time, shadowFrame: shadowFrame, environment: environment, shadows: shadows, options: options)

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: passDescriptor) else { return false }
        encoder.label = "Direct View Forward"
        forwardPass.drawSkyIfNeeded(
            sceneEnvironment: snapshot.environment, environment: environment, frameUniforms: uniforms,
            viewProjection: viewProjection, cameraPosition: snapshot.camera.position, lights: snapshot.lights,
            atmosphere: look.settings.atmosphere, atmosphereTransmittanceLUT: nil, encoder: encoder,
            targetColorFormat: colorPixelFormat, sampleCount: sampleCount)
        forwardPass.encodeForwardPass(
            snapshot: snapshot, frameUniforms: &uniforms, pipeline: pipeline,
            transparentPipeline: forwardPass.transparentPipelineForRenderPass(useMSAA: sampleCount > 1),
            viewportSize: CGSize(width: target.width, height: target.height), drawsViewportGrid: false,
            environment: environment, shadows: shadows, options: options, encoder: encoder, stats: &stats,
            frameSlot: frameSlot, sampleCount: sampleCount)
        encoder.endEncoding()
        return true
    }

    /// Whether `shaderID` has a pipeline in this generation, building it if need be. Test seam: not while a
    /// frame is encoded.
    func hasShaderMaterial(_ shaderID: String) -> Bool {
        forwardPass.beginFrame(waitsForShaderMaterials: true)
        return forwardPass.reducedTargetShaderMaterialPipelineForTesting(
            shaderID: shaderID, colorFormat: colorPixelFormat) != nil
    }

    // MARK: - Shadows

    /// Draws the cascades of the light that owns them and returns where they lie; disabled without one.
    private func encodeShadows(of snapshot: RenderFrameSnapshot, frameSlot: Int, commandBuffer: MTLCommandBuffer,
                               stats: inout RendererStats) -> MetalShadowFrame {
        let settings = snapshot.settings.shadowSettings
        if shadowMapLayout?.size != settings.mapSize || shadowMapLayout?.cascades != settings.cascadeCount {
            shadowPass.updateMapSize(settings.mapSize, cascadeCount: settings.cascadeCount)
            shadowMapLayout = (settings.mapSize, settings.cascadeCount)
        }

        let frame = shadowPass.makeFrame(from: snapshot)
        if frame.isEnabled, settings.isEnabled {
            shadowPass.render(snapshot: snapshot, shadowFrame: frame, settings: settings, frameSlot: frameSlot,
                              commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)
        }
        return frame
    }

    /// The sun's map; point and spot lights have none (slice -1) and light unshadowed.
    private func shadowBindings(lightCount: Int) -> MetalForwardRenderPass.ShadowBindings {
        MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: shadowPass.depthTexture, pointShadowCubeArray: nil,
            pointShadowSlices: Array(repeating: -1, count: lightCount), spotShadowDepthArray: nil,
            spotShadowSlices: Array(repeating: -1, count: lightCount), spotShadowViewProjections: [],
            spotShadowTexelSize: 0, spotShadowNormalOffset: 0)
    }

    /// No environment map: the ambient fill and the background alone.
    private static var environmentBindings: MetalForwardRenderPass.EnvironmentBindings {
        MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil, environmentCubeTexture: nil, environmentIsCube: false, intensity: 1,
            irradianceTexture: nil, prefilteredTexture: nil, brdfLUTTexture: nil, hasDiffuseIBL: false,
            hasSpecularIBL: false, maxSpecularMip: 0, atmosphereTransmittanceLUT: nil)
    }

    // MARK: - Attachments

    /// The forward pass into `target`, through a multisample colour target when there are samples. The
    /// attachments are the size of `target`: another size makes others, and frames with the GPU keep theirs.
    private func makePassDescriptor(target: MTLTexture, clearColor: MTLClearColor) -> MTLRenderPassDescriptor? {
        if depth?.width != target.width || depth?.height != target.height {
            depth = makeAttachment(Self.depthPixelFormat, width: target.width, height: target.height, label: "Depth")
            multisampleColor = sampleCount > 1
                ? makeAttachment(colorPixelFormat, width: target.width, height: target.height, label: "Color") : nil
        }
        guard let depth, sampleCount == 1 || multisampleColor != nil else { return nil }

        let descriptor = MTLRenderPassDescriptor()
        let color = descriptor.colorAttachments[0]!
        color.loadAction = .clear
        color.clearColor = clearColor
        if let multisampleColor {
            color.texture = multisampleColor
            color.resolveTexture = target
            color.storeAction = .multisampleResolve
        } else {
            color.texture = target
            color.storeAction = .store
        }
        descriptor.depthAttachment.texture = depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1
        descriptor.depthAttachment.storeAction = .dontCare
        return descriptor
    }

    /// An attachment that lives within its pass only.
    private func makeAttachment(_ format: MTLPixelFormat, width: Int, height: Int, label: String) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.textureType = sampleCount > 1 ? .type2DMultisample : .type2D
        descriptor.sampleCount = sampleCount
        descriptor.storageMode = .memoryless
        descriptor.usage = .renderTarget
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "Atomic Direct View \(label)"
        return texture
    }
}
