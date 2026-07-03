import MetalKit
import simd

/// Encodes the realtime forward raster pass.
///
/// Snapshot-only: every encoding entry point consumes `RenderFrameSnapshot` /
/// `RasterRenderItemSnapshot` value data, never live `Node`/`Mesh`/`Material` objects, so all of
/// it is safe to run on the render worker. (The former live `SceneRenderSubmission`/`RenderItem`
/// overload family was deleted once the callers migrated to snapshots.)
final class MetalForwardRenderPass: @unchecked Sendable {
    struct EnvironmentBindings {
        var equirectTexture: MTLTexture?
        /// Host-supplied 6-face environment cubemap, mutually exclusive with `equirectTexture`.
        var environmentCubeTexture: MTLTexture?
        /// Whether the background should sample `environmentCubeTexture` instead of `equirectTexture`.
        var environmentIsCube: Bool
        var intensity: Float
        var irradianceTexture: MTLTexture?
        var prefilteredTexture: MTLTexture?
        var brdfLUTTexture: MTLTexture?
        var hasDiffuseIBL: Bool
        var hasSpecularIBL: Bool
        var maxSpecularMip: Float
        /// Atmospheric transmittance LUT for aerial perspective on lit geometry (nil = none).
        var atmosphereTransmittanceLUT: MTLTexture?
    }

    struct ShadowBindings {
        var directionalDepthTexture: MTLTexture?
        var pointShadowCubeArray: MTLTexture?
        var pointShadowSlices: [Int]
        var spotShadowDepthArray: MTLTexture?
        var spotShadowSlices: [Int]
        var spotShadowViewProjections: [Matrix4x4]
        var spotShadowTexelSize: Float
        var spotShadowNormalOffset: Float
    }

    struct RenderOptions {
        var debugViewMode: RendererDebugViewMode
        var exposure: Float
        var toneMappingMode: RendererToneMappingMode
        var fog: RendererFogSettings
        var volumetric: RendererVolumetricSettings
        var specularAntialiasing: RendererSpecularAntialiasingSettings
        var atmosphere: RendererAtmosphereSettings
        var foregroundLayer: RendererForegroundLayerSettings
        var shadowSettings: RendererShadowSettings
        var viewportGrid: RendererViewportGridSettings?
        var isWireframeModeEnabled: Bool
    }

    enum LayerMode {
        case all
        case opaqueOnly
        case transparentOnly
        case foregroundOnly
        /// Draws only the reduced-resolution-flagged transparent main items, into a reduced-size
        /// target. Requires `separateReducedResolution: true` so those items were split out of the normal
        /// transparent bucket.
        case reducedResolutionOnly
    }

    private let device: MTLDevice
    private let materialBinder: MetalMaterialBinder
    private let resourceCache: MetalResourceCache
    private let shaderMaterialRegistry = MetalShaderMaterialRegistry()

    private var defaultLibrary: MTLLibrary?
    private var colorPixelFormat: MTLPixelFormat = .invalid
    private var depthPixelFormat: MTLPixelFormat = .invalid
    private var pipeline: MTLRenderPipelineState?
    private var multisamplePipeline: MTLRenderPipelineState?
    private var transparentPipeline: MTLRenderPipelineState?
    private var transparentMultisamplePipeline: MTLRenderPipelineState?
    private var transparentWeightedOITPipeline: MTLRenderPipelineState?
    /// Stock alpha-blend transparent pipeline built for the reduced-resolution side
    /// target's pixel format (RGBA16Float HDR), distinct from `transparentPipeline`, which is built
    /// for the drawable format (BGRA8Unorm_sRGB in the live viewport). Lazily built and cached on
    /// first reduced pass; rebuilt if the reduced target's format changes. Single sample, no OIT — the
    /// reduced pass always encodes `usesWeightedOIT: false` at sampleCount 1.
    private var reducedTargetTransparentPipeline: MTLRenderPipelineState?
    private var reducedTargetTransparentPipelineColorFormat: MTLPixelFormat = .invalid
    /// Section-cut cap pipeline (`v_clip_cap`/`f_clip_cap`), lazily built the first time a frame has a
    /// clip plane and cached per `(colorFormat, depthFormat, sampleCount)` so the same target reuses
    /// it. Clip-free scenes never build it, keeping the default path allocation-identical.
    private var clipCapPipeline: MTLRenderPipelineState?
    private var clipCapPipelineKey: ClipCapPipelineKey?
    /// Opaque main items split by clip participation for the section-cut path (opted-out/background
    /// meshes render whole). Reused across frames like the other split buffers.
    private var clipParticipatingOpaqueItems: [RasterRenderItemSnapshot] = []
    private var clipExemptOpaqueItems: [RasterRenderItemSnapshot] = []

    private struct ClipCapPipelineKey: Equatable {
        var colorFormat: MTLPixelFormat
        var depthFormat: MTLPixelFormat
        var sampleCount: Int
    }
    private var viewportGridPlanePipeline: MTLRenderPipelineState?
    private var singleSampleViewportGridPlanePipeline: MTLRenderPipelineState?
    private var skyboxPipeline: MTLRenderPipelineState?
    private var lightVisualPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private(set) var depthReadOnlyState: MTLDepthStencilState?
    private(set) var depthAlwaysReadOnlyState: MTLDepthStencilState?
    private var defaultSamplerState: MTLSamplerState?
    private var shadowSamplerState: MTLSamplerState?

    private var viewportGridPlaneVertexBuffer: MTLBuffer?
    private var viewportGridPlaneVertexCount = 0
    private var viewportGridPlaneBufferSettings: RendererViewportGridSettings?
    private var dummyEnvironmentTexture: MTLTexture?
    private var dummyEnvironmentCubeTexture: MTLTexture?
    private var dummyPointShadowCubeArray: MTLTexture?
    private var dummySpotShadowArray: MTLTexture?
    private var opaqueMainItemSnapshots: [RasterRenderItemSnapshot] = []
    private var transparentMainItemSnapshots: [RasterRenderItemSnapshot] = []
    /// Transparent main items flagged for reduced-resolution rendering, split out of
    /// `transparentMainItemSnapshots` only when `separateReducedResolution` is set for the pass.
    private var reducedResolutionMainItemSnapshots: [RasterRenderItemSnapshot] = []
    /// Per-tile light binning (CPU fallback + GPU compute) and the shared light/tile buffers.
    private let lightTiling: MetalForwardLightTiling
    /// Tile binning for the reduced-resolution transparent pass, kept as a separate buffer
    /// store from `lightTiling`: the reduced pass bins lights over the reduced target's pixel grid,
    /// and rewriting that grid into the frame slot's full-resolution buffers mid-frame would corrupt
    /// the bindings the frame's earlier forward/transparent encoders reference (CPU tile writes land
    /// at encode time, before any of the frame's GPU work runs). A frame's bindings must stay
    /// immutable per grid once computed.
    private let reducedResolutionLightTiling: MetalForwardLightTiling

    /// - Parameter frameSlotCount: Independent per-frame slot count for the CPU-written light/tiling
    ///   buffers (see `MetalForwardLightTiling`): the renderer's frames-in-flight count plus one extra
    ///   slot for synchronous offscreen renders that can overlap in-flight live frames.
    init(device: MTLDevice, materialBinder: MetalMaterialBinder, resourceCache: MetalResourceCache, frameSlotCount: Int = 1) {
        self.device = device
        self.lightTiling = MetalForwardLightTiling(device: device, frameSlotCount: frameSlotCount)
        self.reducedResolutionLightTiling = MetalForwardLightTiling(device: device, frameSlotCount: frameSlotCount)
        self.materialBinder = materialBinder
        self.resourceCache = resourceCache
    }

    var isReady: Bool { pipeline != nil }
    var hasMultisamplePipeline: Bool { multisamplePipeline != nil }
    var singleSamplePipeline: MTLRenderPipelineState? { pipeline }

    func pipelineForRenderPass(useMSAA: Bool) -> MTLRenderPipelineState? {
        useMSAA ? (multisamplePipeline ?? pipeline) : pipeline
    }

    func transparentPipelineForRenderPass(useMSAA: Bool) -> MTLRenderPipelineState? {
        useMSAA ? (transparentMultisamplePipeline ?? transparentPipeline) : transparentPipeline
    }

    func transparentWeightedOITPipelineForRenderPass() -> MTLRenderPipelineState? {
        transparentWeightedOITPipeline
    }

    /// The stock alpha-blend transparent pipeline for the reduced-resolution side target.
    ///
    /// The reduced pass renders into an HDR side target (`RGBA16Float`) whose format differs from the
    /// drawable format the instance's `transparentPipeline` was built for (`BGRA8Unorm_sRGB` in the
    /// live viewport), so binding `transparentPipeline` there trips Metal's pipeline/framebuffer
    /// format validation. When `colorFormat` already matches the configured `colorPixelFormat` (as in
    /// the offscreen `renderImage` path), the existing `transparentPipeline` is reused unchanged.
    /// Otherwise a format-matching variant is lazily built and cached, rebuilt only if the target
    /// format changes. Single sample, no OIT — the reduced pass encodes `usesWeightedOIT: false` at
    /// sampleCount 1.
    func reducedTargetTransparentPipeline(colorFormat: MTLPixelFormat) -> MTLRenderPipelineState? {
        guard colorFormat != colorPixelFormat else { return transparentPipeline }
        if let cached = reducedTargetTransparentPipeline,
           reducedTargetTransparentPipelineColorFormat == colorFormat {
            return cached
        }
        guard let library = defaultLibrary else { return nil }
        guard let pipeline = try? MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: colorFormat,
            depthPixelFormat: depthPixelFormat,
            isBlendingEnabled: true
        ) else {
            return nil
        }
        reducedTargetTransparentPipeline = pipeline
        reducedTargetTransparentPipelineColorFormat = colorFormat
        return pipeline
    }

    /// Test seam: the registered-material alpha-blend pipeline the reduced pass would bind for
    /// `shaderID` against a target of `colorFormat`. Mirrors the lookup in `applyShaderMaterialPipeline`
    /// (`.alphaBlend`, sampleCount 1) so a test can assert the registry builds a variant matching the
    /// reduced target's format instead of the configured drawable format. Not used on the render path.
    func reducedTargetShaderMaterialPipelineForTesting(
        shaderID: String,
        colorFormat: MTLPixelFormat
    ) -> MTLRenderPipelineState? {
        shaderMaterialRegistry.pipeline(
            for: shaderID,
            device: device,
            defaultLibrary: defaultLibrary,
            colorPixelFormat: colorFormat,
            depthPixelFormat: depthPixelFormat,
            sampleCount: 1,
            isBlendingEnabled: true
        )
    }

    func registerShaderMaterial(_ definition: MetalShaderMaterialDefinition, defaultLibrary: MTLLibrary?) throws {
        try shaderMaterialRegistry.register(definition, defaultLibrary: defaultLibrary ?? self.defaultLibrary)
    }

    func unregisterShaderMaterial(shaderID: String) {
        shaderMaterialRegistry.unregister(shaderID: shaderID)
    }

    func hasRasterTransparentMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = layerRanges(for: snapshot.visibleItems)
        guard !ranges.main.isEmpty else { return false }

        for item in snapshot.visibleItems[ranges.main] where isRasterTransparent(item) {
            return true
        }
        return false
    }

    func hasRasterShaderAlphaBlendMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = layerRanges(for: snapshot.visibleItems)
        guard !ranges.main.isEmpty else { return false }

        for item in snapshot.visibleItems[ranges.main] where isRasterShaderAlphaBlendWithoutOIT(item) {
            return true
        }
        return false
    }

    @MainActor
    func configureCore(library: MTLLibrary, configuration: RenderConfiguration) throws {
        defaultLibrary = library
        colorPixelFormat = configuration.colorPixelFormat
        depthPixelFormat = .depth32Float
        pipeline = try MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: configuration.colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
        transparentPipeline = try MetalPipelineFactory.makeForwardPipelineState(
            device: device,
            library: library,
            colorPixelFormat: configuration.colorPixelFormat,
            depthPixelFormat: .depth32Float,
            isBlendingEnabled: true
        )
        transparentWeightedOITPipeline = try MetalPipelineFactory.makeForwardWeightedOITPipelineState(
            device: device,
            library: library,
            depthPixelFormat: .depth32Float
        )
        skyboxPipeline = try MetalPipelineFactory.makeSkyboxPipelineState(
            device: device,
            library: library,
            colorPixelFormat: configuration.colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
        lightVisualPipeline = try MetalPipelineFactory.makeLightVisualPipelineState(
            device: device,
            library: library,
            colorPixelFormat: configuration.colorPixelFormat,
            depthPixelFormat: .depth32Float
        )
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
        defaultSamplerState = MetalPipelineFactory.makeDefaultSamplerState(device: device)
        shadowSamplerState = MetalPipelineFactory.makeShadowSamplerState(device: device)
        try lightTiling.configure(library: library)
        try reducedResolutionLightTiling.configure(library: library)
    }

    @MainActor
    func configureView(library: MTLLibrary, view: MTKView, sampleCount: Int) throws {
        defaultLibrary = library
        colorPixelFormat = view.colorPixelFormat
        depthPixelFormat = view.depthStencilPixelFormat
        multisamplePipeline = sampleCount > 1
            ? try MetalPipelineFactory.makeForwardPipelineState(device: device, library: library, view: view)
            : nil
        transparentMultisamplePipeline = sampleCount > 1
            ? try MetalPipelineFactory.makeForwardPipelineState(
                device: device,
                library: library,
                colorPixelFormat: view.colorPixelFormat,
                depthPixelFormat: view.depthStencilPixelFormat,
                sampleCount: sampleCount,
                isBlendingEnabled: true
            )
            : nil
        viewportGridPlanePipeline = try MetalPipelineFactory.makeViewportGridPlanePipelineState(
            device: device,
            library: library,
            view: view
        )
        singleSampleViewportGridPlanePipeline = try MetalPipelineFactory.makeViewportGridPlanePipelineState(
            device: device,
            library: library,
            view: view,
            sampleCount: 1
        )
        skyboxPipeline = try MetalPipelineFactory.makeSkyboxPipelineState(device: device, library: library, view: view)
        lightVisualPipeline = try MetalPipelineFactory.makeLightVisualPipelineState(
            device: device,
            library: library,
            colorPixelFormat: view.colorPixelFormat,
            depthPixelFormat: view.depthStencilPixelFormat,
            sampleCount: sampleCount
        )
    }

    func makeFrameUniforms(
        snapshot: RenderFrameSnapshot,
        viewProjection: matrix_float4x4,
        cameraPosition: Vector3,
        time: Float,
        shadowFrame: MetalShadowFrame,
        environment: EnvironmentBindings,
        shadows: ShadowBindings,
        options: RenderOptions
    ) -> GPUFrameUniforms {
        let environmentUniforms = environmentLightingUniforms(from: snapshot.environment)
        let cascades = shadowFrame.cascadeViewProjections
        let identityMatrix = Matrix4x4.identity().metalSIMD
        let cascadeMatrix: (Int) -> simd_float4x4 = { $0 < cascades.count ? cascades[$0].metalSIMD : identityMatrix }
        let splits = shadowFrame.cascadeSplitDepths
        let cascadeSplit: (Int) -> Float = { $0 < splits.count ? splits[$0] : .greatestFiniteMagnitude }
        let texelSizes = shadowFrame.cascadeTexelWorldSizes
        let cascadeTexel: (Int) -> Float = { $0 < texelSizes.count ? texelSizes[$0] : 1 }
        let forward = shadowFrame.cameraForward
        let spotMatrix: (Int) -> simd_float4x4 = {
            $0 < shadows.spotShadowViewProjections.count ? shadows.spotShadowViewProjections[$0].metalSIMD : identityMatrix
        }
        let spotShadowCount = shadows.spotShadowSlices.reduce(0) { $0 + ($1 >= 0 ? 1 : 0) }
        let shadowSettings = options.shadowSettings

        return GPUFrameUniforms(
            viewProj: viewProjection,
            cameraPositionAndTime: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, time),
            ambientColorAndLightCount: SIMD4<Float>(
                snapshot.ambientLight.x,
                snapshot.ambientLight.y,
                snapshot.ambientLight.z,
                Float(snapshot.lights.count)
            ),
            rendererOptions: SIMD4<Float>(
                Float(options.debugViewMode.rawValue),
                options.exposure,
                Float(options.toneMappingMode.rawValue),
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
            shadowParameters: SIMD4<Float>(
                shadowSettings.strength,
                shadowSettings.softness,
                Float(cascades.count),
                shadowSettings.normalBias
            ),
            cameraForward: SIMD4<Float>(forward.x, forward.y, forward.z, 0),
            iblParameters: SIMD4<Float>(
                environment.hasDiffuseIBL ? 1.0 : 0.0,
                environment.hasSpecularIBL ? 1.0 : 0.0,
                environment.maxSpecularMip,
                environment.intensity
            ),
            spotShadowViewProj0: spotMatrix(0),
            spotShadowViewProj1: spotMatrix(1),
            spotShadowViewProj2: spotMatrix(2),
            spotShadowViewProj3: spotMatrix(3),
            spotShadowParams: SIMD4<Float>(
                shadows.spotShadowTexelSize,
                Float(spotShadowCount),
                shadows.spotShadowNormalOffset,
                0
            ),
            forwardTileOptions: .zero,
            fogColorAndDensity: options.fog.gpuColorAndDensity,
            fogParams: options.fog.gpuParams,
            volumetricParams: options.volumetric.gpuParams,
            volumetricAmbient: options.volumetric.gpuAmbient,
            volumetricOptions: options.volumetric.gpuOptions,
            specularAAOptions: options.specularAntialiasing.gpuOptions,
            atmosphereEnabledRadii: options.atmosphere.gpuEnabledRadii,
            atmosphereRayleigh: options.atmosphere.gpuRayleigh,
            atmosphereMie: options.atmosphere.gpuMie,
            atmospherePlanetCenter: options.atmosphere.gpuPlanetCenter,
            volumetricRender: options.volumetric.gpuRender,
            clipPlane: snapshot.clipPlane?.equation ?? .zero,
            clipCapColorAndEnabled: clipCapColorAndEnabled(snapshot)
        )
    }

    /// Packs the section-cut cap fill for the frame: rgb = linear cap color, w = 1 when a clip plane
    /// is active (so the cap pass shades), 0 otherwise. Returns `.zero` with no cut, so a clip-free
    /// scene is byte-identical (the forward shaders read this only via the additive cap pass).
    private func clipCapColorAndEnabled(_ snapshot: RenderFrameSnapshot) -> SIMD4<Float> {
        guard snapshot.clipPlane != nil else { return .zero }
        let color = snapshot.clipCapMaterial.linearColor
        return SIMD4<Float>(color.x, color.y, color.z, 1)
    }

    /// Draws the procedural gradient sky as a fullscreen triangle at the start of the forward
    /// pass. Depth writes are off, so scene geometry drawn after it overwrites sky pixels.
    func drawSkyIfNeeded(
        sceneEnvironment: SceneEnvironment,
        environment: EnvironmentBindings,
        frameUniforms: GPUFrameUniforms,
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        atmosphere: RendererAtmosphereSettings,
        atmosphereTransmittanceLUT: MTLTexture?,
        encoder: MTLRenderCommandEncoder
    ) {
        // The skybox pass renders the procedural sky *or*, when the environment holds a cubemap, samples
        // that cube directly (`environmentIsCube == 1`, params ignored). A `.cubemap` scene background thus
        // renders here too, provided the environment cube is bound; other backgrounds skip the pass.
        let sky: ProceduralSky
        switch sceneEnvironment.background {
        case .proceduralSky(let proceduralSky):
            sky = proceduralSky
        case .cubemap where environment.environmentCubeTexture != nil:
            sky = ProceduralSky()
        case .rendererDefault, .color, .cubemap:
            return
        }
        guard let skyboxPipeline, let depthAlwaysReadOnlyState else {
            return
        }

        let zenith = sky.colorEncoding.decodeToLinear(sky.zenithColor)
        let horizon = sky.colorEncoding.decodeToLinear(sky.horizonColor)
        let ground = sky.colorEncoding.decodeToLinear(sky.groundColor)
        let sun = sky.colorEncoding.decodeToLinear(sky.sunColor)
        let sunDir = sky.sunDirection.normalized()
        let starColor = sky.colorEncoding.decodeToLinear(sky.stars.color)
        let layer0 = packedSkyNoiseLayer(sky.noiseLayers.indices.contains(0) ? sky.noiseLayers[0] : nil, sky: sky)
        let layer1 = packedSkyNoiseLayer(sky.noiseLayers.indices.contains(1) ? sky.noiseLayers[1] : nil, sky: sky)

        var frame = frameUniforms
        var uniforms = GPUSkyUniforms(
            inverseViewProj: viewProjection.inverse.metalSIMD,
            cameraPosition: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1),
            zenithColor: SIMD4<Float>(zenith.x, zenith.y, zenith.z, 1),
            horizonColor: SIMD4<Float>(horizon.x, horizon.y, horizon.z, 1),
            groundColor: SIMD4<Float>(ground.x, ground.y, ground.z, 1),
            sunDirection: SIMD4<Float>(sunDir.x, sunDir.y, sunDir.z, sky.sunGlowExponent),
            sunColor: SIMD4<Float>(sun.x, sun.y, sun.z, sky.sunIntensity),
            environment: SIMD4<Float>(
                (environment.equirectTexture != nil || environment.environmentCubeTexture != nil) ? 1 : 0,
                environment.intensity,
                environment.environmentIsCube ? 1 : 0,
                0
            ),
            stars: SIMD4<Float>(
                sky.stars.isEnabled ? 1 : 0,
                sky.stars.density,
                sky.stars.brightness,
                sky.stars.size
            ),
            starColorSeed: SIMD4<Float>(
                starColor.x,
                starColor.y,
                starColor.z,
                Float(sky.stars.seed)
            ),
            noiseLayer0: layer0.params,
            noiseLayer0ColorMode: layer0.colorMode,
            noiseLayer0MotionSeedSoftness: layer0.motionSeedSoftness,
            noiseLayer1: layer1.params,
            noiseLayer1ColorMode: layer1.colorMode,
            noiseLayer1MotionSeedSoftness: layer1.motionSeedSoftness,
            atmosphereEnabledRadii: SIMD4<Float>(
                atmosphere.isEnabled ? 1 : 0,
                atmosphere.profile.bottomRadius,
                atmosphere.profile.topRadius,
                atmosphere.profile.intensity),
            atmosphereRayleigh: SIMD4<Float>(
                atmosphere.profile.rayleighScattering.x,
                atmosphere.profile.rayleighScattering.y,
                atmosphere.profile.rayleighScattering.z,
                atmosphere.profile.rayleighScaleHeight),
            atmosphereMie: SIMD4<Float>(
                atmosphere.profile.mieScattering,
                atmosphere.profile.mieScaleHeight,
                atmosphere.profile.mieAnisotropy,
                atmosphere.profile.mieScattering + atmosphere.profile.mieAbsorption),
            atmospherePlanetCenter: SIMD4<Float>(
                atmosphere.profile.planetCenter.x,
                atmosphere.profile.planetCenter.y,
                atmosphere.profile.planetCenter.z,
                0)
        )

        encoder.setRenderPipelineState(skyboxPipeline)
        encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSkyUniforms>.stride, index: 1)
        encoder.setFragmentTexture(environment.equirectTexture ?? placeholderEnvironmentTexture(), index: 0)
        encoder.setFragmentTexture(environment.environmentCubeTexture ?? placeholderEnvironmentCubeTexture(), index: 1)
        encoder.setFragmentTexture(atmosphereTransmittanceLUT ?? placeholderEnvironmentTexture(), index: 2)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    /// Draws the light-source visual (disc + HDR glare) for the primary directional light, if
    /// enabled. Runs after the opaque + sky rendering in the same encoder: a fullscreen triangle at the
    /// far plane with a read-only `lessEqual` depth test, so scene geometry occludes the disc (clean
    /// eclipse) while it still draws over the sky. HDR energy is left for the mip-chain bloom to feather.
    ///
    /// No-op when disabled, when there is no directional light, or when the light direction is behind the
    /// camera (nothing would be visible).
    func drawLightVisualIfNeeded(
        settings: RendererLightVisualSettings,
        lights: [RenderLight],
        viewProjection: Matrix4x4,
        cameraForward: Vector3,
        encoder: MTLRenderCommandEncoder
    ) {
        guard settings.isEnabled,
              let lightVisualPipeline,
              let depthReadOnlyState,
              let light = lights.first(where: { $0.type == .directional }) else {
            return
        }

        // A directional light's `direction` is the travel direction (light -> scene); the disc sits along
        // the direction *toward* the light.
        let toLight = (light.direction * -1).normalized()

        // Skip entirely when the light is behind the camera — nothing would be within the disc angle, and
        // no draw is needed in that case.
        if simd_dot(SIMD3<Float>(toLight.x, toLight.y, toLight.z),
                    SIMD3<Float>(cameraForward.x, cameraForward.y, cameraForward.z)) <= 0 {
            return
        }

        let cosRadius = cosf(settings.angularRadius)
        let discColor = settings.discColor
        let glareColor = discColor * settings.glareIntensity

        var uniforms = GPULightVisualUniforms(
            inverseViewProj: viewProjection.inverse.metalSIMD,
            lightDirectionAndCosRadius: SIMD4<Float>(toLight.x, toLight.y, toLight.z, cosRadius),
            discColorAndCosInner: SIMD4<Float>(discColor.x, discColor.y, discColor.z, 0),
            glareColorAndFalloff: SIMD4<Float>(glareColor.x, glareColor.y, glareColor.z, settings.glareFalloff)
        )

        encoder.setRenderPipelineState(lightVisualPipeline)
        encoder.setDepthStencilState(depthReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPULightVisualUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    private func packedSkyNoiseLayer(
        _ layer: ProceduralSkyNoiseLayer?,
        sky: ProceduralSky
    ) -> (
        params: SIMD4<Float>,
        colorMode: SIMD4<Float>,
        motionSeedSoftness: SIMD4<Float>
    ) {
        guard let layer, layer.isEnabled, layer.opacity > 0 else {
            return (.zero, .zero, .zero)
        }

        let color = sky.colorEncoding.decodeToLinear(layer.color)
        return (
            SIMD4<Float>(
                layer.isEnabled ? 1 : 0,
                layer.scale,
                layer.opacity,
                layer.coverage
            ),
            SIMD4<Float>(
                color.x,
                color.y,
                color.z,
                Float(layer.blendMode.rawValue)
            ),
            SIMD4<Float>(
                layer.drift.x,
                layer.drift.y,
                Float(layer.seed),
                layer.softness
            )
        )
    }

    /// Depth-only pre-pass over the scene geometry for the path-tracer viewport. Editor chrome (grid,
    /// gizmos, selection) then depth-tests against real rasterized depth — identical to the raster
    /// path — instead of a synthetic depth reconstructed from ray hits. `pipeline` is the forward
    /// vertex shader with no fragment, so each mesh's depth is written with the same transform `v_main`
    /// uses in the colour pass and matches the grid's rasterization exactly (no bias, no flicker).
    @MainActor
    func encodeDepthPrepass(
        snapshot: RenderFrameSnapshot,
        frameUniforms: inout GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        viewportSize: CGSize,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        encoder.setRenderPipelineState(pipeline)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(viewportSize.width),
            height: Double(viewportSize.height),
            znear: 0,
            zfar: 1
        ))
        encoder.setDepthStencilState(depthState)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        let ranges = layerRanges(for: snapshot.visibleItems)
        drawRenderItemSnapshots(
            snapshot.visibleItems[snapshot.visibleItems.startIndex..<ranges.foreground.lowerBound],
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            shaderPipelineMode: .disabled
        )
    }

    /// Snapshot-backed forward pass used as the migration boundary for future off-main encoding.
    ///
    /// - Parameter frameSlot: Frames-in-flight slot whose per-frame light/tiling buffers this call
    ///   may rewrite. Live frames pass the slot acquired from `MetalFramesInFlight`; synchronous
    ///   offscreen renders pass a dedicated slot that no live frame uses.
    func encodeForwardPass(
        snapshot: RenderFrameSnapshot,
        frameUniforms: inout GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        transparentPipeline: MTLRenderPipelineState?,
        viewportSize: CGSize,
        drawsViewportGrid: Bool,
        separateReducedResolution: Bool = false,
        environment: EnvironmentBindings,
        shadows: ShadowBindings,
        options: RenderOptions,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        frameSlot: Int,
        layerMode: LayerMode = .all,
        refractionTexture: MTLTexture? = nil,
        precomputedTileBindings: ForwardLightTileBindings? = nil,
        hiZCulledObjectIDs: Set<UInt64>? = nil,
        sampleCount: Int = 1,
        usesWeightedOIT: Bool = false,
        targetColorFormat: MTLPixelFormat? = nil
    ) {
        // In the reduced-resolution pass the color attachment is the HDR side target, whose
        // pixel format differs from the drawable-format `pipeline`/`transparentPipeline` the caller
        // passes. Resolve format-matching variants once so every `setRenderPipelineState` below binds
        // a pipeline whose color format matches the framebuffer (Metal validates this at bind time).
        // For every other layer mode (and when `targetColorFormat` is nil or already matches) these
        // resolve to the passed-in pipelines unchanged.
        let reducedColorFormat = targetColorFormat ?? colorPixelFormat
        let effectiveTransparentPipeline: MTLRenderPipelineState?
        if layerMode == .reducedResolutionOnly, let targetColorFormat {
            effectiveTransparentPipeline = reducedTargetTransparentPipeline(colorFormat: targetColorFormat)
        } else {
            effectiveTransparentPipeline = transparentPipeline
        }
        // The reduced pass only draws the transparent reduced layer, so its base bind uses the
        // reduced-target transparent variant; all other modes keep the passed-in opaque `pipeline`.
        let effectivePipeline = layerMode == .reducedResolutionOnly
            ? (effectiveTransparentPipeline ?? pipeline)
            : pipeline

        encoder.setRenderPipelineState(effectivePipeline)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.back)

        if let sampler = defaultSamplerState {
            encoder.setFragmentSamplerState(sampler, index: 0)
        }
        if let shadowSamplerState {
            encoder.setFragmentSamplerState(shadowSamplerState, index: 1)
        }
        if let shadowDepthTexture = shadows.directionalDepthTexture {
            encoder.setFragmentTexture(shadowDepthTexture, index: 3)
        }

        encoder.setFragmentTexture(environment.irradianceTexture ?? placeholderEnvironmentCubeTexture(), index: 8)
        encoder.setFragmentTexture(environment.prefilteredTexture ?? placeholderEnvironmentCubeTexture(), index: 9)
        encoder.setFragmentTexture(environment.brdfLUTTexture ?? placeholderEnvironmentTexture(), index: 10)
        encoder.setFragmentTexture(environment.atmosphereTransmittanceLUT ?? placeholderEnvironmentTexture(), index: 22)
        encoder.setFragmentTexture(shadows.pointShadowCubeArray ?? placeholderPointShadowCubeArray(), index: 11)
        encoder.setFragmentTexture(shadows.spotShadowDepthArray ?? placeholderSpotShadowArray(), index: 12)
        encoder.setFragmentTexture(placeholderEnvironmentTexture(), index: 14)
        encoder.setFragmentTexture(placeholderEnvironmentTexture(), index: 15)
        encoder.setFragmentTexture(refractionTexture ?? placeholderEnvironmentTexture(), index: 16)

        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(viewportSize.width),
            height: Double(viewportSize.height),
            znear: 0,
            zfar: 1
        ))
        encoder.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill)

        if let tileBindings = precomputedTileBindings ?? updateForwardLightTilesCPU(
            layerMode: layerMode,
            lights: snapshot.lights,
            viewProjection: frameUniforms.viewProj,
            viewportSize: viewportSize,
            frameSlot: frameSlot
        ) {
            frameUniforms.forwardTileOptions = tileBindings.options
            encoder.setFragmentBuffer(tileBindings.headerBuffer, offset: 0, index: 3)
            encoder.setFragmentBuffer(tileBindings.indexBuffer, offset: 0, index: 4)
        } else {
            frameUniforms.forwardTileOptions = .zero
        }

        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        let shaderLights = snapshot.lights.prefix(MetalRenderer.maxRasterForwardLights)
        let gpuLights = shaderLights.isEmpty
            ? [GPULight.empty]
            : shaderLights.enumerated().map { index, light in
                gpuLight(
                    from: light,
                    pointShadowSlice: shadows.pointShadowSlices.indices.contains(index) ? shadows.pointShadowSlices[index] : -1,
                    spotShadowSlice: shadows.spotShadowSlices.indices.contains(index) ? shadows.spotShadowSlices[index] : -1
                )
            }
        if let lightBuffer = lightTiling.uploadLights(gpuLights, frameSlot: frameSlot) {
            encoder.setFragmentBuffer(lightBuffer, offset: 0, index: 2)
        }

        let ranges = layerRanges(for: snapshot.visibleItems)
        let backgroundItems = snapshot.visibleItems[ranges.background]
        let mainItems = snapshot.visibleItems[ranges.main]
        let foregroundItems = snapshot.visibleItems[ranges.foreground]
        let drawsOpaqueLayers = layerMode == .all || layerMode == .opaqueOnly
        let drawsTransparentLayer = layerMode == .all || layerMode == .transparentOnly
        let drawsForegroundLayer = layerMode == .foregroundOnly && options.foregroundLayer.isEnabled
        let drawsReducedLayer = layerMode == .reducedResolutionOnly

        if drawsForegroundLayer {
            // Foreground meshes are camera-attached chrome/props already excluded from world picking
            // and shadows, so the section cut never applies to them: draw with the clip plane zeroed.
            var foregroundFrameUniforms = frameUniforms
            foregroundFrameUniforms.clipPlane = .zero
            drawForegroundItemSnapshots(
                foregroundItems,
                frameUniforms: foregroundFrameUniforms,
                pipeline: pipeline,
                transparentPipeline: transparentPipeline,
                encoder: encoder,
                stats: &stats,
                options: options,
                sampleCount: sampleCount,
                usesWeightedOIT: usesWeightedOIT
            )
            return
        }

        // Section cut: the plane goes into the fragment `clipPlane` slot the base bind above already
        // uploaded. The background layer is excluded from the cut by default, so when a cut is active
        // draw it with a clip-disabled frame uniform, then restore the cut for the main layer below.
        let hasClipPlane = snapshot.clipPlane != nil
        activeClipPlaneEquation = frameUniforms.clipPlane

        if drawsOpaqueLayers && !backgroundItems.isEmpty {
            encoder.setDepthStencilState(depthState)
            if hasClipPlane {
                bindClipPlane(enabled: false, into: &frameUniforms, encoder: encoder)
            }
            drawRenderItemSnapshots(
                backgroundItems,
                encoder: encoder,
                stats: &stats,
                basePipeline: pipeline,
                sampleCount: sampleCount
            )
            if hasClipPlane {
                bindClipPlane(enabled: true, into: &frameUniforms, encoder: encoder)
            }
        }

        if drawsOpaqueLayers && drawsViewportGrid {
            drawViewportGridIfNeeded(
                settings: options.viewportGrid,
                frameUniforms: frameUniforms,
                pipeline: viewportGridPlanePipeline,
                depthState: depthAlwaysReadOnlyState,
                encoder: encoder
            )
        }

        if !mainItems.isEmpty {
            encoder.setRenderPipelineState(effectivePipeline)
            encoder.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill)
            encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setDepthStencilState(depthState)
            splitMainItemSnapshots(mainItems, cameraPosition: frameUniforms.cameraPositionAndTime,
                                   separateReducedResolution: separateReducedResolution)
            if drawsOpaqueLayers && hasClipPlane {
                // Draw opted-out opaque meshes (they render whole) with the cut disabled, the rest with
                // the cut on, then fill the exposed cut faces of the clipped meshes with the cap pass.
                encodeClippedOpaqueMainItems(
                    frameUniforms: &frameUniforms,
                    pipeline: pipeline,
                    encoder: encoder,
                    stats: &stats,
                    sampleCount: sampleCount,
                    hiZCulledObjectIDs: hiZCulledObjectIDs
                )
            } else if drawsOpaqueLayers {
                drawOpaqueMainItemSnapshots(
                    opaqueMainItemSnapshots,
                    culledObjectIDs: hiZCulledObjectIDs,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: pipeline,
                    sampleCount: sampleCount
                )
            }

            if drawsTransparentLayer,
               !transparentMainItemSnapshots.isEmpty,
               let transparentPipeline,
               let depthReadOnlyState {
                encoder.setRenderPipelineState(transparentPipeline)
                encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setDepthStencilState(depthReadOnlyState)
                drawRenderItemSnapshots(
                    transparentMainItemSnapshots,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: transparentPipeline,
                    shaderPipelineMode: usesWeightedOIT ? .weightedOIT : .alphaBlend,
                    sampleCount: usesWeightedOIT ? 1 : sampleCount
                )
            }

            // The reduced-resolution pass draws only the flagged shells (simple alpha blend) into the
            // reduced side target; the renderer composites the result back into scene color afterwards.
            //
            // That side target is HDR (RGBA16Float), a different format than the instance's
            // `transparentPipeline`/registered-material pipelines (drawable format in the live
            // viewport). Bind the reduced-target stock pipeline (resolved up front as
            // `effectiveTransparentPipeline`) and build/look up registered-material pipelines against
            // the target's format (`reducedColorFormat`), so Metal's pipeline/framebuffer format
            // validation holds. Both fall back to the configured format when the caller supplies no
            // target format (or it already matches).
            if drawsReducedLayer,
               !reducedResolutionMainItemSnapshots.isEmpty,
               let effectiveTransparentPipeline,
               let depthReadOnlyState {
                encoder.setRenderPipelineState(effectiveTransparentPipeline)
                encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setDepthStencilState(depthReadOnlyState)
                drawRenderItemSnapshots(
                    reducedResolutionMainItemSnapshots,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: effectiveTransparentPipeline,
                    shaderPipelineMode: .alphaBlend,
                    sampleCount: 1,
                    shaderColorFormat: reducedColorFormat
                )
            }
        }
    }

    /// - Parameter frameSlot: Frames-in-flight slot whose bounds/header/index buffers the culling
    ///   pass rewrites (see `MetalForwardLightTiling.computeTilesGPU`).
    func computeForwardLightTilesGPU(
        snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer
    ) -> ForwardLightTileBindings? {
        lightTiling.computeTilesGPU(
            lights: snapshot.lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer
        )
    }

    /// GPU tile binning for the reduced-resolution transparent pass: the same culling kernel
    /// as `computeForwardLightTilesGPU`, but binned over the reduced target's pixel grid
    /// (`viewportSize` = reduced size) and written into the dedicated reduced-grid buffer ring.
    ///
    /// The reduced pass must not reuse the frame's full-resolution bindings: its fragment
    /// coordinates are reduced-space, so a full-resolution grid lookup indexes the wrong tiles. It
    /// must not rebin into the full-resolution slot buffers either — that rewrites data the frame's
    /// earlier encoders read (see `reducedResolutionLightTiling`).
    func computeReducedResolutionLightTilesGPU(
        snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer
    ) -> ForwardLightTileBindings? {
        reducedResolutionLightTiling.computeTilesGPU(
            lights: snapshot.lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer
        )
    }

    /// CPU-fallback tile binning for one forward pass encoding, routed to the grid the pass renders:
    /// `.reducedResolutionOnly` bins over the dedicated reduced-grid buffer ring so the frame slot's
    /// full-resolution bindings stay immutable once computed (see `reducedResolutionLightTiling`).
    func updateForwardLightTilesCPU(
        layerMode: LayerMode,
        lights: [RenderLight],
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        frameSlot: Int
    ) -> ForwardLightTileBindings? {
        let tiling = layerMode == .reducedResolutionOnly ? reducedResolutionLightTiling : lightTiling
        return tiling.updateTiles(
            lights: lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            frameSlot: frameSlot
        )
    }

    typealias ForwardLightTileBindings = MetalForwardLightTiling.Bindings

    /// Packs the frame's forward lights with their shadow slice assignments and uploads them into
    /// `frameSlot`'s light ring — byte-identical to what every forward encode of the same frame
    /// uploads — so the deferred volumetric pass marches against the same light + shadow data the
    /// inline path would see.
    func makeVolumetricLightBuffer(
        snapshot: RenderFrameSnapshot,
        shadows: ShadowBindings,
        frameSlot: Int
    ) -> MTLBuffer? {
        let shaderLights = snapshot.lights.prefix(MetalRenderer.maxRasterForwardLights)
        let gpuLights = shaderLights.isEmpty
            ? [GPULight.empty]
            : shaderLights.enumerated().map { index, light in
                gpuLight(
                    from: light,
                    pointShadowSlice: shadows.pointShadowSlices.indices.contains(index) ? shadows.pointShadowSlices[index] : -1,
                    spotShadowSlice: shadows.spotShadowSlices.indices.contains(index) ? shadows.spotShadowSlices[index] : -1
                )
            }
        return lightTiling.uploadLights(gpuLights, frameSlot: frameSlot)
    }

    private enum ShaderPipelineMode {
        case opaque
        case alphaBlend
        /// In a weighted-OIT transparent pass: use the shader's OIT pipeline if it registered one, else
        /// keep the base `f_main_oit` fallback (so the draw still composites).
        case weightedOIT
        case disabled

        var isBlendingEnabled: Bool {
            switch self {
            case .alphaBlend: return true
            case .opaque, .weightedOIT, .disabled: return false
            }
        }
    }

    private func drawRenderItemSnapshots(_ items: ArraySlice<RasterRenderItemSnapshot>,
                                         encoder: MTLRenderCommandEncoder,
                                         stats: inout RendererStats,
                                         basePipeline: MTLRenderPipelineState? = nil,
                                         shaderPipelineMode: ShaderPipelineMode = .opaque,
                                         sampleCount: Int = 1,
                                         shaderColorFormat: MTLPixelFormat? = nil) {
        for item in items {
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
        }
    }

    private func drawRenderItemSnapshots(_ items: [RasterRenderItemSnapshot],
                                         encoder: MTLRenderCommandEncoder,
                                         stats: inout RendererStats,
                                         basePipeline: MTLRenderPipelineState? = nil,
                                         shaderPipelineMode: ShaderPipelineMode = .opaque,
                                         sampleCount: Int = 1,
                                         shaderColorFormat: MTLPixelFormat? = nil) {
        for item in items {
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount,
                shaderColorFormat: shaderColorFormat
            )
        }
    }

    private func drawForegroundItemSnapshots(
        _ items: ArraySlice<RasterRenderItemSnapshot>,
        frameUniforms: GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        transparentPipeline: MTLRenderPipelineState?,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        options: RenderOptions,
        sampleCount: Int,
        usesWeightedOIT: Bool
    ) {
        guard !items.isEmpty else { return }
        var uniformBytes = frameUniforms
        encoder.setRenderPipelineState(pipeline)
        encoder.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill)
        encoder.setVertexBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        splitMainItemSnapshots(items, cameraPosition: frameUniforms.cameraPositionAndTime)

        switch options.foregroundLayer.depthMode {
        case .clearDepthBeforeLayer:
            encoder.setDepthStencilState(depthState)
        case .alwaysPassNoDepthWrite:
            encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        }
        drawRenderItemSnapshots(
            opaqueMainItemSnapshots,
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            sampleCount: sampleCount
        )

        guard !transparentMainItemSnapshots.isEmpty, let transparentPipeline else { return }
        encoder.setRenderPipelineState(transparentPipeline)
        encoder.setVertexBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        switch options.foregroundLayer.depthMode {
        case .clearDepthBeforeLayer:
            encoder.setDepthStencilState(depthReadOnlyState)
        case .alwaysPassNoDepthWrite:
            encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        }
        drawRenderItemSnapshots(
            transparentMainItemSnapshots,
            encoder: encoder,
            stats: &stats,
            basePipeline: transparentPipeline,
            shaderPipelineMode: usesWeightedOIT ? .weightedOIT : .alphaBlend,
            sampleCount: usesWeightedOIT ? 1 : sampleCount
        )
    }

    private func drawOpaqueMainItemSnapshots(_ items: [RasterRenderItemSnapshot],
                                             culledObjectIDs: Set<UInt64>?,
                                             encoder: MTLRenderCommandEncoder,
                                             stats: inout RendererStats,
                                             basePipeline: MTLRenderPipelineState,
                                             sampleCount: Int) {
        guard let culledObjectIDs, !culledObjectIDs.isEmpty else {
            drawRenderItemSnapshots(
                items,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                sampleCount: sampleCount
            )
            return
        }
        for item in items {
            if culledObjectIDs.contains(item.visibilityObjectID) {
                stats.hizCulledDrawCount += 1
                continue
            }
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                sampleCount: sampleCount
            )
        }
    }

    /// Section-cut opaque main layer: draws opted-out opaque meshes whole (clip disabled), the
    /// remaining opaque meshes cut (clip enabled), then fills the exposed cut faces with the cap pass.
    /// Only called when a clip plane is active; the no-clip path stays on the single-group draw above,
    /// so a clip-free scene is byte-identical.
    private func encodeClippedOpaqueMainItems(
        frameUniforms: inout GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        sampleCount: Int,
        hiZCulledObjectIDs: Set<UInt64>?
    ) {
        clipParticipatingOpaqueItems.removeAll(keepingCapacity: true)
        clipExemptOpaqueItems.removeAll(keepingCapacity: true)
        for item in opaqueMainItemSnapshots {
            // Background never reaches the main layer, so only the per-node opt-out matters here.
            if item.ignoresClipPlane {
                clipExemptOpaqueItems.append(item)
            } else {
                clipParticipatingOpaqueItems.append(item)
            }
        }

        // Cut geometry first, with the plane active (base bind already uploaded it).
        drawOpaqueMainItemSnapshots(
            clipParticipatingOpaqueItems,
            culledObjectIDs: hiZCulledObjectIDs,
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            sampleCount: sampleCount
        )

        // Opted-out meshes render whole: disable the cut for their draw, then restore it.
        if !clipExemptOpaqueItems.isEmpty {
            bindClipPlane(enabled: false, into: &frameUniforms, encoder: encoder)
            encoder.setRenderPipelineState(pipeline)
            drawOpaqueMainItemSnapshots(
                clipExemptOpaqueItems,
                culledObjectIDs: hiZCulledObjectIDs,
                encoder: encoder,
                stats: &stats,
                basePipeline: pipeline,
                sampleCount: sampleCount
            )
            bindClipPlane(enabled: true, into: &frameUniforms, encoder: encoder)
        }

        // Fill the exposed cut faces of the participating (closed) meshes.
        encodeClipCapPass(
            items: clipParticipatingOpaqueItems,
            frameUniforms: frameUniforms,
            encoder: encoder,
            stats: &stats,
            sampleCount: sampleCount,
            hiZCulledObjectIDs: hiZCulledObjectIDs
        )

        // Restore the standard forward pipeline for any layers drawn after the opaque block.
        encoder.setRenderPipelineState(pipeline)
    }

    /// Draws the cap fill for `items` with front-face culling and `f_clip_cap`, filling the interior
    /// back-faces that the forward cut exposed so a sliced closed mesh reads as solid.
    private func encodeClipCapPass(
        items: [RasterRenderItemSnapshot],
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        sampleCount: Int,
        hiZCulledObjectIDs: Set<UInt64>?
    ) {
        guard !items.isEmpty, let capPipeline = clipCapPipeline(sampleCount: sampleCount) else { return }
        var frame = frameUniforms
        encoder.setRenderPipelineState(capPipeline)
        encoder.setCullMode(.front) // draw only interior back-faces; their fronts were cut away
        encoder.setDepthStencilState(depthState)
        encoder.setVertexBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        for item in items {
            if let hiZCulledObjectIDs, hiZCulledObjectIDs.contains(item.visibilityObjectID) { continue }
            guard item.vertexCount > 0,
                  let buffers = resourceCache.cachedBuffers(for: item.mesh) else { continue }
            var drawUniforms = GPUDrawUniforms(
                model: item.worldMatrix.metalSIMD,
                normalMatrix: item.normalMatrix,
                clipControl: SIMD4<Float>(1, 1, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0)
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
            stats.drawCallCount += 1
        }
        encoder.setCullMode(.back)
    }

    /// Patches the frame uniform's section-cut plane on or off and rebinds it. `enabled == false`
    /// zeroes the plane so the fragment keep-test always passes (the mesh renders whole); the cap flag
    /// is preserved so it is not consulted here (the cap pass binds its own frame copy).
    private func bindClipPlane(enabled: Bool, into frameUniforms: inout GPUFrameUniforms, encoder: MTLRenderCommandEncoder) {
        frameUniforms.clipPlane = enabled ? activeClipPlaneEquation : .zero
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
    }

    /// The plane equation captured at the start of the current forward pass, restored by
    /// ``bindClipPlane(enabled:into:encoder:)`` when re-enabling the cut after a whole-mesh group.
    private var activeClipPlaneEquation: SIMD4<Float> = .zero

    /// Returns (lazily building) the cap pipeline matched to the current target format and sample
    /// count. Built only when a clip plane is present, so clip-free scenes never allocate it.
    private func clipCapPipeline(sampleCount: Int) -> MTLRenderPipelineState? {
        guard let defaultLibrary else { return nil }
        let key = ClipCapPipelineKey(
            colorFormat: colorPixelFormat,
            depthFormat: depthPixelFormat == .invalid ? .depth32Float : depthPixelFormat,
            sampleCount: sampleCount
        )
        if let clipCapPipeline, clipCapPipelineKey == key { return clipCapPipeline }
        let pipeline = try? MetalPipelineFactory.makeClipCapPipelineState(
            device: device,
            library: defaultLibrary,
            colorPixelFormat: key.colorFormat,
            depthPixelFormat: key.depthFormat,
            sampleCount: key.sampleCount
        )
        clipCapPipeline = pipeline
        clipCapPipelineKey = pipeline == nil ? nil : key
        return pipeline
    }

    private func splitMainItemSnapshots(
        _ items: ArraySlice<RasterRenderItemSnapshot>,
        cameraPosition: SIMD4<Float>,
        separateReducedResolution: Bool = false
    ) {
        opaqueMainItemSnapshots.removeAll(keepingCapacity: true)
        transparentMainItemSnapshots.removeAll(keepingCapacity: true)
        reducedResolutionMainItemSnapshots.removeAll(keepingCapacity: true)

        for item in items {
            if isRasterTransparent(item) {
                if separateReducedResolution && isReducedResolutionTransparent(item) {
                    reducedResolutionMainItemSnapshots.append(item)
                } else {
                    transparentMainItemSnapshots.append(item)
                }
            } else {
                opaqueMainItemSnapshots.append(item)
            }
        }

        guard transparentMainItemSnapshots.count > 1 else { return }
        let camera = Vector3(cameraPosition.x, cameraPosition.y, cameraPosition.z)
        transparentMainItemSnapshots.sort { lhs, rhs in
            let lhsDistance = distanceSquared(from: camera, to: lhs)
            let rhsDistance = distanceSquared(from: camera, to: rhs)
            if lhsDistance != rhsDistance {
                return lhsDistance > rhsDistance
            }
            return lhs.traversalIndex < rhs.traversalIndex
        }
    }

    private struct RenderLayerRanges {
        var background: Range<Int>
        var main: Range<Int>
        var foreground: Range<Int>
    }

    private func layerRanges(for items: [RasterRenderItemSnapshot]) -> RenderLayerRanges {
        let firstMainOrLater = items.firstIndex { $0.renderLayer.rawValue >= MeshRenderLayer.main.rawValue }
            ?? items.endIndex
        let firstForeground = items[firstMainOrLater...].firstIndex { $0.renderLayer == .foreground }
            ?? items.endIndex
        return RenderLayerRanges(
            background: items.startIndex..<firstMainOrLater,
            main: firstMainOrLater..<firstForeground,
            foreground: firstForeground..<items.endIndex
        )
    }

    private func isRasterTransparent(_ item: RasterRenderItemSnapshot) -> Bool {
        item.material.rasterTransmission > 0.001
    }

    /// A transparent shader material flagged for reduced-resolution rendering at `scale < 1`.
    private func isReducedResolutionTransparent(_ item: RasterRenderItemSnapshot) -> Bool {
        guard case .shader(let material) = item.material else { return false }
        return material.reducedResolution?.reducesResolution == true
    }

    /// Whether `snapshot` has any transparent main item flagged for reduced-resolution rendering — the
    /// renderer uses this to decide whether to allocate the reduced target + composite.
    func hasReducedResolutionTransparentMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = layerRanges(for: snapshot.visibleItems)
        guard !ranges.main.isEmpty else { return false }
        for item in snapshot.visibleItems[ranges.main]
        where isRasterTransparent(item) && isReducedResolutionTransparent(item) {
            return true
        }
        return false
    }

    /// The largest (coarsest) reduced-resolution scale requested by the flagged transparent items in
    /// `snapshot`, or `nil` if none. Used to size the reduced target.
    func reducedResolutionScale(in snapshot: RenderFrameSnapshot) -> Float? {
        let ranges = layerRanges(for: snapshot.visibleItems)
        guard !ranges.main.isEmpty else { return nil }
        var scale: Float?
        for item in snapshot.visibleItems[ranges.main] where isRasterTransparent(item) {
            guard case .shader(let material) = item.material,
                  let settings = material.reducedResolution, settings.reducesResolution else { continue }
            scale = min(scale ?? settings.scale, settings.scale)
        }
        return scale
    }

    /// The upsample filter of the first flagged reduced-resolution transparent item in `snapshot`
    /// (`.bilinear` if none).
    func reducedResolutionUpsampleFilter(in snapshot: RenderFrameSnapshot) -> RendererUpsampleFilter {
        let ranges = layerRanges(for: snapshot.visibleItems)
        guard !ranges.main.isEmpty else { return .bilinear }
        for item in snapshot.visibleItems[ranges.main] where isRasterTransparent(item) {
            guard case .shader(let material) = item.material,
                  let settings = material.reducedResolution, settings.reducesResolution else { continue }
            return settings.upsample
        }
        return .bilinear
    }

    private func isRasterShaderAlphaBlendWithoutOIT(_ item: RasterRenderItemSnapshot) -> Bool {
        guard case .shader(let material) = item.material, material.rasterBlendMode == .alphaBlend else {
            return false
        }
        return !shaderMaterialRegistry.hasOITFragment(shaderID: material.shaderID)
    }

    private func distanceSquared(from camera: Vector3, to item: RasterRenderItemSnapshot) -> Float {
        let center = item.worldBounds?.center ?? transformPoint(Vector3(0, 0, 0), by: item.worldMatrix)
        let delta = center - camera
        return Vector3.dot(delta, delta)
    }

    private func transformPoint(_ point: Vector3, by matrix: Matrix4x4) -> Vector3 {
        let transformed = matrix * Vector4(point.x, point.y, point.z, 1)
        return Vector3(transformed.x, transformed.y, transformed.z)
    }

    private func drawMesh(
        item: RasterRenderItemSnapshot,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState? = nil,
        shaderPipelineMode: ShaderPipelineMode = .opaque,
        sampleCount: Int = 1,
        shaderColorFormat: MTLPixelFormat? = nil
    ) {
        guard item.vertexCount > 0 else { return }

        if let basePipeline {
            encoder.setRenderPipelineState(basePipeline)
        }
        encoder.setCullMode(MetalMaterialBinder.metalCullMode(for: item.material.cullMode))
        applyShaderMaterialPipelineIfNeeded(
            material: item.material,
            mode: shaderPipelineMode,
            sampleCount: sampleCount,
            colorFormat: shaderColorFormat ?? colorPixelFormat,
            encoder: encoder
        )
        materialBinder.bind(item.material, encoder: encoder, stats: &stats)

        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)

        if let indexBuffer = buffers.indexBuffer {
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: buffers.indexCount,
                indexType: .uint32,
                indexBuffer: indexBuffer,
                indexBufferOffset: 0
            )
        } else {
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
        stats.drawCallCount += 1
        stats.drawnVertexCount += item.vertexCount
        stats.drawnTriangleCount += item.triangleCount
    }

    private func applyShaderMaterialPipelineIfNeeded(
        material: RasterMaterialSnapshot,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat,
        encoder: MTLRenderCommandEncoder
    ) {
        guard case .shader(let shaderMaterial) = material else { return }
        applyShaderMaterialPipeline(
            shaderID: shaderMaterial.shaderID,
            mode: mode,
            sampleCount: sampleCount,
            colorFormat: colorFormat,
            encoder: encoder
        )
    }

    private func applyShaderMaterialPipeline(
        shaderID: String,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        colorFormat: MTLPixelFormat,
        encoder: MTLRenderCommandEncoder
    ) {
        switch mode {
        case .disabled:
            return
        case .weightedOIT:
            // Use the host's OIT fragment if registered; otherwise keep the base f_main_oit pipeline
            // already bound, so the transparent draw still composites (with fallback shading).
            guard let pipeline = shaderMaterialRegistry.oitPipeline(
                for: shaderID,
                device: device,
                defaultLibrary: defaultLibrary,
                depthPixelFormat: depthPixelFormat
            ) else {
                return
            }
            encoder.setRenderPipelineState(pipeline)
        case .opaque, .alphaBlend:
            guard let pipeline = shaderMaterialRegistry.pipeline(
                for: shaderID,
                device: device,
                defaultLibrary: defaultLibrary,
                colorPixelFormat: colorFormat,
                depthPixelFormat: depthPixelFormat,
                sampleCount: max(1, sampleCount),
                isBlendingEnabled: mode.isBlendingEnabled
            ) else {
                return
            }
            encoder.setRenderPipelineState(pipeline)
        }
    }

    private func triangleCount(for mesh: Mesh) -> Int {
        if mesh.indices.isEmpty {
            return mesh.vertices.count / 3
        }
        return mesh.indices.count / 3
    }

    func drawViewportGridOverlayIfNeeded(
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder
    ) {
        drawViewportGridIfNeeded(
            settings: settings,
            frameUniforms: frameUniforms,
            pipeline: singleSampleViewportGridPlanePipeline,
            depthState: depthReadOnlyState,
            encoder: encoder
        )
    }

    private func drawViewportGridIfNeeded(
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms,
        pipeline: MTLRenderPipelineState?,
        depthState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let settings, settings.isEnabled else { return }
        if settings.visibility == .topSideOnly, frameUniforms.cameraPositionAndTime.y < settings.elevation {
            return
        }
        ensureViewportGridPlaneVertexBuffer(for: settings)

        guard let pipeline,
              let viewportGridPlaneVertexBuffer,
              viewportGridPlaneVertexCount > 0 else {
            return
        }

        var frameUniforms = frameUniforms
        var gridUniforms = viewportGridUniforms(for: settings)
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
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
            minorColorAlpha: SIMD4<Float>(
                settings.minorColor.x,
                settings.minorColor.y,
                settings.minorColor.z,
                settings.minorAlpha
            ),
            majorColorAlpha: SIMD4<Float>(
                settings.majorColor.x,
                settings.majorColor.y,
                settings.majorColor.z,
                settings.majorAlpha
            ),
            xAxisColorAlpha: SIMD4<Float>(
                settings.xAxisColor.x,
                settings.xAxisColor.y,
                settings.xAxisColor.z,
                settings.axisAlpha
            ),
            zAxisColorAlpha: SIMD4<Float>(
                settings.zAxisColor.x,
                settings.zAxisColor.y,
                settings.zAxisColor.z,
                settings.axisAlpha
            ),
            spacingAndLineWidths: SIMD4<Float>(
                settings.spacing,
                Float(settings.majorLineEvery),
                settings.minorLineWidthPixels,
                settings.majorLineWidthPixels
            ),
            axisAndFade: SIMD4<Float>(
                settings.axisLineWidthPixels,
                settings.fadeStartDistance,
                settings.fadeEndDistance,
                0
            )
        )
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
        case .directional:
            type = 1.0
        case .spot:
            type = 2.0
        default:
            type = 0.0
        }

        let outer = max(light.outerConeAngle, 0.0001)
        let cosOuter = cos(outer)
        let cosInner = cos(max(min(light.innerConeAngle, outer), 0))

        return GPULight(
            positionAndType: SIMD4<Float>(light.position.x, light.position.y, light.position.z, type),
            directionAndRange: SIMD4<Float>(light.direction.x, light.direction.y, light.direction.z, max(light.range, 0.001)),
            colorAndIntensity: SIMD4<Float>(light.color.x, light.color.y, light.color.z, light.intensity),
            shadowData: SIMD4<Float>(Float(pointShadowSlice), Float(spotShadowSlice), cosInner, cosOuter),
            volumetricData: SIMD4<Float>(light.participatesInVolumetrics ? 1 : 0, 0, 0, 0)
        )
    }

    private func placeholderEnvironmentTexture() -> MTLTexture? {
        if let dummyEnvironmentTexture { return dummyEnvironmentTexture }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Float16] = [0, 0, 0, 1]
        texture?.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &pixel,
            bytesPerRow: 4 * MemoryLayout<Float16>.size
        )
        dummyEnvironmentTexture = texture
        return texture
    }

    private func placeholderEnvironmentCubeTexture() -> MTLTexture? {
        if let dummyEnvironmentCubeTexture { return dummyEnvironmentCubeTexture }
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba16Float,
            size: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)
        var pixel: [Float16] = [0, 0, 0, 1]
        for face in 0..<6 {
            texture?.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                slice: face,
                withBytes: &pixel,
                bytesPerRow: 4 * MemoryLayout<Float16>.size,
                bytesPerImage: 4 * MemoryLayout<Float16>.size
            )
        }
        dummyEnvironmentCubeTexture = texture
        return texture
    }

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
}
