import MetalKit
import simd

/// Encodes the realtime forward raster pass.
///
/// Snapshot-backed methods are intentionally nonisolated so the command encoding path can move to a
/// render worker. Live `SceneRenderSubmission`/`RenderItem` overloads remain `@MainActor` because
/// they can touch `Node`, `Mesh`, and `Material` instances directly.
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
    private static let forwardTileSizePixels = 32
    private static let maxForwardLightsPerTile = 64

    private var defaultLibrary: MTLLibrary?
    private var colorPixelFormat: MTLPixelFormat = .invalid
    private var depthPixelFormat: MTLPixelFormat = .invalid
    private var pipeline: MTLRenderPipelineState?
    private var multisamplePipeline: MTLRenderPipelineState?
    private var transparentPipeline: MTLRenderPipelineState?
    private var transparentMultisamplePipeline: MTLRenderPipelineState?
    private var transparentWeightedOITPipeline: MTLRenderPipelineState?
    private var viewportGridPlanePipeline: MTLRenderPipelineState?
    private var singleSampleViewportGridPlanePipeline: MTLRenderPipelineState?
    private var skyboxPipeline: MTLRenderPipelineState?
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
    private var opaqueMainItems: [RenderItem] = []
    private var transparentMainItems: [RenderItem] = []
    private var opaqueMainItemSnapshots: [RasterRenderItemSnapshot] = []
    private var transparentMainItemSnapshots: [RasterRenderItemSnapshot] = []
    /// Transparent main items flagged for reduced-resolution rendering, split out of
    /// `transparentMainItemSnapshots` only when `separateReducedResolution` is set for the pass.
    private var reducedResolutionMainItemSnapshots: [RasterRenderItemSnapshot] = []
    private var forwardLightTileHeaders: [SIMD4<UInt32>] = []
    private var forwardLightTileIndices: [UInt32] = []
    private var forwardLightTileWriteCounts: [UInt32] = []
    private var forwardLightTileHeaderBuffer: MTLBuffer?
    private var forwardLightTileIndexBuffer: MTLBuffer?
    private var forwardLightBuffer: MTLBuffer?
    /// Per-light tile AABBs uploaded for the GPU light-culling compute pass.
    private var forwardLightBoundsBuffer: MTLBuffer?
    /// Compute pipeline that builds per-tile light index lists on the GPU (see `forwardLightCulling`).
    private var forwardLightCullingPipeline: MTLComputePipelineState?

    init(device: MTLDevice, materialBinder: MetalMaterialBinder, resourceCache: MetalResourceCache) {
        self.device = device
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

    func registerShaderMaterial(_ definition: MetalShaderMaterialDefinition, defaultLibrary: MTLLibrary?) throws {
        try shaderMaterialRegistry.register(definition, defaultLibrary: defaultLibrary ?? self.defaultLibrary)
    }

    func unregisterShaderMaterial(shaderID: String) {
        shaderMaterialRegistry.unregister(shaderID: shaderID)
    }

    @MainActor
    func hasRasterTransparentMainItems(in submission: SceneRenderSubmission) -> Bool {
        let ranges = layerRanges(for: submission.renderItems)
        guard !ranges.main.isEmpty else { return false }

        for item in submission.renderItems[ranges.main] where isRasterTransparent(item) {
            return true
        }
        return false
    }

    func hasRasterTransparentMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = layerRanges(for: snapshot.visibleItems)
        guard !ranges.main.isEmpty else { return false }

        for item in snapshot.visibleItems[ranges.main] where isRasterTransparent(item) {
            return true
        }
        return false
    }

    @MainActor
    func hasRasterShaderAlphaBlendMainItems(in submission: SceneRenderSubmission) -> Bool {
        let ranges = layerRanges(for: submission.renderItems)
        guard !ranges.main.isEmpty else { return false }

        for item in submission.renderItems[ranges.main] where isRasterShaderAlphaBlendWithoutOIT(item) {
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
        depthState = MetalPipelineFactory.makeDepthState(device: device)
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
        defaultSamplerState = MetalPipelineFactory.makeDefaultSamplerState(device: device)
        shadowSamplerState = MetalPipelineFactory.makeShadowSamplerState(device: device)
        if let cullingFunction = library.makeFunction(name: "forwardLightCulling") {
            forwardLightCullingPipeline = try device.makeComputePipelineState(function: cullingFunction)
        }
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
    }

    @MainActor
    func makeFrameUniforms(
        submission: SceneRenderSubmission,
        viewProjection: matrix_float4x4,
        cameraPosition: Vector3,
        time: Float,
        shadowFrame: MetalShadowFrame,
        environment: EnvironmentBindings,
        shadows: ShadowBindings,
        options: RenderOptions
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
        let spotMatrix: (Int) -> simd_float4x4 = {
            $0 < shadows.spotShadowViewProjections.count ? shadows.spotShadowViewProjections[$0].metalSIMD : identityMatrix
        }
        let spotShadowCount = shadows.spotShadowSlices.reduce(0) { $0 + ($1 >= 0 ? 1 : 0) }
        let shadowSettings = options.shadowSettings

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
            atmospherePlanetCenter: options.atmosphere.gpuPlanetCenter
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
            atmospherePlanetCenter: options.atmosphere.gpuPlanetCenter
        )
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

    /// Shared scene forward pass used by both the live view path and the offscreen still render.
    @MainActor
    func encodeForwardPass(
        submission: SceneRenderSubmission,
        frameUniforms: inout GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        transparentPipeline: MTLRenderPipelineState?,
        viewportSize: CGSize,
        drawsViewportGrid: Bool,
        environment: EnvironmentBindings,
        shadows: ShadowBindings,
        options: RenderOptions,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        layerMode: LayerMode = .all,
        refractionTexture: MTLTexture? = nil,
        precomputedTileBindings: ForwardLightTileBindings? = nil,
        hiZCulledObjectIDs: Set<UInt64>? = nil,
        sampleCount: Int = 1,
        usesWeightedOIT: Bool = false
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

        if let tileBindings = precomputedTileBindings ?? updateForwardLightTiles(
            submission: submission,
            viewProjection: frameUniforms.viewProj,
            viewportSize: viewportSize
        ) {
            frameUniforms.forwardTileOptions = tileBindings.options
            encoder.setFragmentBuffer(tileBindings.headerBuffer, offset: 0, index: 3)
            encoder.setFragmentBuffer(tileBindings.indexBuffer, offset: 0, index: 4)
        } else {
            frameUniforms.forwardTileOptions = .zero
        }

        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        let shaderLights = submission.lights.prefix(MetalRenderer.maxRasterForwardLights)
        let gpuLights = shaderLights.isEmpty
            ? [GPULight.empty]
            : shaderLights.enumerated().map { index, light in
                gpuLight(
                    from: light,
                    pointShadowSlice: shadows.pointShadowSlices.indices.contains(index) ? shadows.pointShadowSlices[index] : -1,
                    spotShadowSlice: shadows.spotShadowSlices.indices.contains(index) ? shadows.spotShadowSlices[index] : -1
                )
            }
        if let lightBuffer = uploadForwardLights(gpuLights) {
            encoder.setFragmentBuffer(lightBuffer, offset: 0, index: 2)
        }

        let ranges = layerRanges(for: submission.renderItems)
        let backgroundItems = submission.renderItems[ranges.background]
        let mainItems = submission.renderItems[ranges.main]
        let foregroundItems = submission.renderItems[ranges.foreground]
        let drawsOpaqueLayers = layerMode == .all || layerMode == .opaqueOnly
        let drawsTransparentLayer = layerMode == .all || layerMode == .transparentOnly
        let drawsForegroundLayer = layerMode == .foregroundOnly && options.foregroundLayer.isEnabled

        if drawsForegroundLayer {
            drawForegroundItems(
                foregroundItems,
                frameUniforms: frameUniforms,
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

        if drawsOpaqueLayers && !backgroundItems.isEmpty {
            encoder.setDepthStencilState(depthState)
            drawRenderItems(
                backgroundItems,
                encoder: encoder,
                stats: &stats,
                basePipeline: pipeline,
                sampleCount: sampleCount
            )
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
            encoder.setRenderPipelineState(pipeline)
            encoder.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill)
            encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setDepthStencilState(depthState)
            splitMainItems(mainItems, cameraPosition: frameUniforms.cameraPositionAndTime)
            if drawsOpaqueLayers {
                drawOpaqueMainItems(
                    opaqueMainItems,
                    culledObjectIDs: hiZCulledObjectIDs,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: pipeline,
                    sampleCount: sampleCount
                )
            }

            if drawsTransparentLayer,
               !transparentMainItems.isEmpty,
               let transparentPipeline,
               let depthReadOnlyState {
                encoder.setRenderPipelineState(transparentPipeline)
                encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setDepthStencilState(depthReadOnlyState)
                drawRenderItems(
                    transparentMainItems,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: transparentPipeline,
                    shaderPipelineMode: usesWeightedOIT ? .weightedOIT : .alphaBlend,
                    sampleCount: usesWeightedOIT ? 1 : sampleCount
                )
            }
        }
    }

    /// Depth-only pre-pass over the scene geometry for the path-tracer viewport. Editor chrome (grid,
    /// gizmos, selection) then depth-tests against real rasterized depth — identical to the raster
    /// path — instead of a synthetic depth reconstructed from ray hits. `pipeline` is the forward
    /// vertex shader with no fragment, so each mesh's depth is written with the same transform `v_main`
    /// uses in the colour pass and matches the grid's rasterization exactly (no bias, no flicker).
    @MainActor
    func encodeDepthPrepass(
        submission: SceneRenderSubmission,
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
        let ranges = layerRanges(for: submission.renderItems)
        drawRenderItems(
            submission.renderItems[submission.renderItems.startIndex..<ranges.foreground.lowerBound],
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            shaderPipelineMode: .disabled
        )
    }

    /// Snapshot-backed forward pass used as the migration boundary for future off-main encoding.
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
        layerMode: LayerMode = .all,
        refractionTexture: MTLTexture? = nil,
        precomputedTileBindings: ForwardLightTileBindings? = nil,
        hiZCulledObjectIDs: Set<UInt64>? = nil,
        sampleCount: Int = 1,
        usesWeightedOIT: Bool = false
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

        if let tileBindings = precomputedTileBindings ?? updateForwardLightTiles(
            lights: snapshot.lights,
            viewProjection: frameUniforms.viewProj,
            viewportSize: viewportSize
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
        if let lightBuffer = uploadForwardLights(gpuLights) {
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
            drawForegroundItemSnapshots(
                foregroundItems,
                frameUniforms: frameUniforms,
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

        if drawsOpaqueLayers && !backgroundItems.isEmpty {
            encoder.setDepthStencilState(depthState)
            drawRenderItemSnapshots(
                backgroundItems,
                encoder: encoder,
                stats: &stats,
                basePipeline: pipeline,
                sampleCount: sampleCount
            )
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
            encoder.setRenderPipelineState(pipeline)
            encoder.setTriangleFillMode(options.isWireframeModeEnabled ? .lines : .fill)
            encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
            encoder.setDepthStencilState(depthState)
            splitMainItemSnapshots(mainItems, cameraPosition: frameUniforms.cameraPositionAndTime,
                                   separateReducedResolution: separateReducedResolution)
            if drawsOpaqueLayers {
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
            if drawsReducedLayer,
               !reducedResolutionMainItemSnapshots.isEmpty,
               let transparentPipeline,
               let depthReadOnlyState {
                encoder.setRenderPipelineState(transparentPipeline)
                encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
                encoder.setDepthStencilState(depthReadOnlyState)
                drawRenderItemSnapshots(
                    reducedResolutionMainItemSnapshots,
                    encoder: encoder,
                    stats: &stats,
                    basePipeline: transparentPipeline,
                    shaderPipelineMode: .alphaBlend,
                    sampleCount: 1
                )
            }
        }
    }

    struct ForwardLightTileBindings {
        var headerBuffer: MTLBuffer
        var indexBuffer: MTLBuffer
        var options: SIMD4<Float>
    }

    /// Resets `array` to `count` copies of `value`, filling existing storage in place when the size
    /// is unchanged and only reallocating when the tile grid resizes.
    ///
    /// - Performance: Replaces `append(contentsOf: repeatElement(...))`, whose generic `Sequence`
    ///   copy (`_copySequenceContents` over `Repeated`) and metadata instantiation dominated the
    ///   per-frame CPU cost of tiled-light binning at typical viewport tile counts.
    private func resetTileArray<T>(_ array: inout [T], to value: T, count: Int) {
        if array.count == count {
            array.withUnsafeMutableBufferPointer { $0.update(repeating: value) }
        } else {
            array = [T](repeating: value, count: count)
        }
    }

    @MainActor
    private func updateForwardLightTiles(
        submission: SceneRenderSubmission,
        viewProjection: simd_float4x4,
        viewportSize: CGSize
    ) -> ForwardLightTileBindings? {
        updateForwardLightTiles(lights: submission.lights, viewProjection: viewProjection, viewportSize: viewportSize)
    }

    private func updateForwardLightTiles(
        lights: [RenderLight],
        viewProjection: simd_float4x4,
        viewportSize: CGSize
    ) -> ForwardLightTileBindings? {
        let tileSize = Self.forwardTileSizePixels
        let maxLightsPerTile = Self.maxForwardLightsPerTile
        let lightCount = min(lights.count, MetalRenderer.maxRasterForwardLights)
        let width = max(Int(ceil(Double(viewportSize.width))), 1)
        let height = max(Int(ceil(Double(viewportSize.height))), 1)
        let columns = max(1, (width + tileSize - 1) / tileSize)
        let rows = max(1, (height + tileSize - 1) / tileSize)
        let tileCount = max(1, columns * rows)

        if lightCount == 0 || viewportSize.width <= 0 || viewportSize.height <= 0 {
            resetTileArray(&forwardLightTileHeaders, to: .zero, count: 1)
            resetTileArray(&forwardLightTileIndices, to: .max, count: 1)
            guard let headerBuffer = uploadForwardLightTileHeaders(),
                  let indexBuffer = uploadForwardLightTileIndices() else {
                return nil
            }
            return ForwardLightTileBindings(
                headerBuffer: headerBuffer,
                indexBuffer: indexBuffer,
                options: .zero
            )
        }

        resetTileArray(&forwardLightTileHeaders, to: .zero, count: tileCount)

        for lightIndex in 0..<lightCount {
            let light = lights[lightIndex]
            guard light.intensity > 0 else { continue }
            guard let bounds = tileBounds(
                for: light,
                viewProjection: viewProjection,
                width: width,
                height: height,
                columns: columns,
                rows: rows
            ) else {
                continue
            }
            var tileY = bounds.minY
            while tileY <= bounds.maxY {
                var tileX = bounds.minX
                while tileX <= bounds.maxX {
                    countForwardLight(tileX: tileX, tileY: tileY, columns: columns)
                    tileX += 1
                }
                tileY += 1
            }
        }

        var tileIndexOffset: UInt32 = 0
        for tileIndex in forwardLightTileHeaders.indices {
            let lightCount = min(forwardLightTileHeaders[tileIndex].y, UInt32(maxLightsPerTile))
            forwardLightTileHeaders[tileIndex].x = tileIndexOffset
            forwardLightTileHeaders[tileIndex].y = lightCount
            tileIndexOffset += lightCount
        }

        let indexCount = max(Int(tileIndexOffset), 1)
        resetTileArray(&forwardLightTileIndices, to: .max, count: indexCount)
        resetTileArray(&forwardLightTileWriteCounts, to: 0, count: tileCount)

        for lightIndex in 0..<lightCount {
            let light = lights[lightIndex]
            guard light.intensity > 0 else { continue }
            guard let bounds = tileBounds(
                for: light,
                viewProjection: viewProjection,
                width: width,
                height: height,
                columns: columns,
                rows: rows
            ) else {
                continue
            }
            var tileY = bounds.minY
            while tileY <= bounds.maxY {
                var tileX = bounds.minX
                while tileX <= bounds.maxX {
                    writeForwardLight(lightIndex, tileX: tileX, tileY: tileY, columns: columns)
                    tileX += 1
                }
                tileY += 1
            }
        }

        guard let headerBuffer = uploadForwardLightTileHeaders(),
              let indexBuffer = uploadForwardLightTileIndices() else {
            return nil
        }
        return ForwardLightTileBindings(
            headerBuffer: headerBuffer,
            indexBuffer: indexBuffer,
            options: SIMD4<Float>(
                Float(tileSize),
                Float(columns),
                Float(rows),
                Float(maxLightsPerTile)
            )
        )
    }

    /// GPU equivalent of `updateForwardLightTiles`: computes each light's tile AABB on the CPU (cheap,
    /// O(lights), identical projection math) and dispatches the `forwardLightCulling` compute kernel to
    /// build the per-tile light index lists on the GPU. Output is fixed-stride (tile * maxLightsPerTile)
    /// and read by the forward fragment shader exactly like the CPU path. The compute is encoded on
    /// `commandBuffer` and must run before the forward render encoder; the caller passes the returned
    /// bindings to `encodeForwardPass(precomputedTileBindings:)`. Returns `nil` if the pipeline or
    /// buffers are unavailable (caller falls back to CPU tiling).
    @MainActor
    func computeForwardLightTilesGPU(
        submission: SceneRenderSubmission,
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        commandBuffer: MTLCommandBuffer
    ) -> ForwardLightTileBindings? {
        computeForwardLightTilesGPU(
            lights: submission.lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            commandBuffer: commandBuffer
        )
    }

    func computeForwardLightTilesGPU(
        snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        commandBuffer: MTLCommandBuffer
    ) -> ForwardLightTileBindings? {
        computeForwardLightTilesGPU(
            lights: snapshot.lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            commandBuffer: commandBuffer
        )
    }

    private func computeForwardLightTilesGPU(
        lights: [RenderLight],
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        commandBuffer: MTLCommandBuffer
    ) -> ForwardLightTileBindings? {
        guard let pipeline = forwardLightCullingPipeline else { return nil }

        let tileSize = Self.forwardTileSizePixels
        let maxLightsPerTile = Self.maxForwardLightsPerTile
        let lightCount = min(lights.count, MetalRenderer.maxRasterForwardLights)
        let width = max(Int(ceil(Double(viewportSize.width))), 1)
        let height = max(Int(ceil(Double(viewportSize.height))), 1)
        let columns = max(1, (width + tileSize - 1) / tileSize)
        let rows = max(1, (height + tileSize - 1) / tileSize)
        let tileCount = max(1, columns * rows)

        if lightCount == 0 || viewportSize.width <= 0 || viewportSize.height <= 0 {
            resetTileArray(&forwardLightTileHeaders, to: .zero, count: 1)
            resetTileArray(&forwardLightTileIndices, to: .max, count: 1)
            guard let headerBuffer = uploadForwardLightTileHeaders(),
                  let indexBuffer = uploadForwardLightTileIndices() else {
                return nil
            }
            return ForwardLightTileBindings(headerBuffer: headerBuffer, indexBuffer: indexBuffer, options: .zero)
        }

        // Per-light tile AABB: (minTileX, minTileY, maxTileX, maxTileY). x == .max marks a skipped
        // light (zero intensity or fully off-screen) so the kernel's range test never matches it.
        var bounds = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(.max, 0, 0, 0), count: lightCount)
        for lightIndex in 0..<lightCount {
            let light = lights[lightIndex]
            guard light.intensity > 0,
                  let tile = tileBounds(
                    for: light,
                    viewProjection: viewProjection,
                    width: width,
                    height: height,
                    columns: columns,
                    rows: rows
                  ) else {
                continue
            }
            bounds[lightIndex] = SIMD4<UInt32>(
                UInt32(tile.minX),
                UInt32(tile.minY),
                UInt32(tile.maxX),
                UInt32(tile.maxY)
            )
        }

        guard let boundsBuffer = uploadForwardValues(bounds, into: &forwardLightBoundsBuffer) else {
            return nil
        }

        let headerByteCount = tileCount * MemoryLayout<SIMD4<UInt32>>.stride
        let indexByteCount = tileCount * maxLightsPerTile * MemoryLayout<UInt32>.stride
        guard let headerBuffer = ensureForwardBuffer(&forwardLightTileHeaderBuffer, byteCount: headerByteCount),
              let indexBuffer = ensureForwardBuffer(&forwardLightTileIndexBuffer, byteCount: indexByteCount),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }

        var params = SIMD4<UInt32>(UInt32(columns), UInt32(rows), UInt32(lightCount), UInt32(maxLightsPerTile))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(boundsBuffer, offset: 0, index: 0)
        encoder.setBytes(&params, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 1)
        encoder.setBuffer(headerBuffer, offset: 0, index: 2)
        encoder.setBuffer(indexBuffer, offset: 0, index: 3)
        let threadgroupWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        encoder.dispatchThreads(
            MTLSize(width: tileCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: 1, depth: 1)
        )
        encoder.endEncoding()

        return ForwardLightTileBindings(
            headerBuffer: headerBuffer,
            indexBuffer: indexBuffer,
            options: SIMD4<Float>(Float(tileSize), Float(columns), Float(rows), Float(maxLightsPerTile))
        )
    }

    /// Ensures `buffer` exists and holds at least `byteCount` bytes, reallocating only when it must grow.
    /// Shared storage so the same buffers serve both the CPU upload path and GPU compute writes.
    private func ensureForwardBuffer(_ buffer: inout MTLBuffer?, byteCount: Int) -> MTLBuffer? {
        let needed = max(byteCount, 1)
        if buffer == nil || (buffer?.length ?? 0) < needed {
            buffer = device.makeBuffer(length: needed, options: [])
        }
        return buffer
    }

    private func countForwardLight(tileX: Int, tileY: Int, columns: Int) {
        let tileIndex = tileY * columns + tileX
        let currentCount = forwardLightTileHeaders[tileIndex].y
        guard currentCount < UInt32(Self.maxForwardLightsPerTile) else { return }

        forwardLightTileHeaders[tileIndex].y = currentCount + 1
    }

    private func writeForwardLight(_ lightIndex: Int, tileX: Int, tileY: Int, columns: Int) {
        let tileIndex = tileY * columns + tileX
        let writtenCount = forwardLightTileWriteCounts[tileIndex]
        let tileLightCount = forwardLightTileHeaders[tileIndex].y
        guard writtenCount < tileLightCount else { return }

        let indexOffset = Int(forwardLightTileHeaders[tileIndex].x + writtenCount)
        guard indexOffset < forwardLightTileIndices.count else { return }
        forwardLightTileIndices[indexOffset] = UInt32(lightIndex)
        forwardLightTileWriteCounts[tileIndex] = writtenCount + 1
    }

    private func tileBounds(
        for light: RenderLight,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int,
        columns: Int,
        rows: Int
    ) -> (minX: Int, maxX: Int, minY: Int, maxY: Int)? {
        let allTiles = (minX: 0, maxX: columns - 1, minY: 0, maxY: rows - 1)
        guard light.type != .directional else { return allTiles }

        let radius = max(light.range, 0.001)
        guard let pixelBounds = projectedPixelBounds(
            center: light.position,
            radius: radius,
            viewProjection: viewProjection,
            width: width,
            height: height
        ) else {
            return allTiles
        }

        guard pixelBounds.maxX >= 0,
              pixelBounds.minX < Float(width),
              pixelBounds.maxY >= 0,
              pixelBounds.minY < Float(height) else {
            return nil
        }

        let tileSize = Float(Self.forwardTileSizePixels)
        let minTileX = max(0, min(columns - 1, Int(floor(pixelBounds.minX / tileSize))))
        let maxTileX = max(0, min(columns - 1, Int(floor(pixelBounds.maxX / tileSize))))
        let minTileY = max(0, min(rows - 1, Int(floor(pixelBounds.minY / tileSize))))
        let maxTileY = max(0, min(rows - 1, Int(floor(pixelBounds.maxY / tileSize))))
        return (minTileX, maxTileX, minTileY, maxTileY)
    }

    private func projectedPixelBounds(
        center: Vector3,
        radius: Float,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int
    ) -> (minX: Float, maxX: Float, minY: Float, maxY: Float)? {
        let samples = [
            center,
            center + Vector3(radius, 0, 0),
            center - Vector3(radius, 0, 0),
            center + Vector3(0, radius, 0),
            center - Vector3(0, radius, 0),
            center + Vector3(0, 0, radius),
            center - Vector3(0, 0, radius)
        ]

        var minX = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude

        for sample in samples {
            guard let pixel = projectToPixel(
                sample,
                viewProjection: viewProjection,
                width: width,
                height: height
            ) else {
                return nil
            }
            minX = min(minX, pixel.x)
            maxX = max(maxX, pixel.x)
            minY = min(minY, pixel.y)
            maxY = max(maxY, pixel.y)
        }

        return (minX, maxX, minY, maxY)
    }

    private func projectToPixel(
        _ point: Vector3,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int
    ) -> SIMD2<Float>? {
        let clip = viewProjection * SIMD4<Float>(point.x, point.y, point.z, 1)
        guard clip.w.isFinite, clip.w > 0.0001 else { return nil }

        let ndc = SIMD2<Float>(clip.x / clip.w, clip.y / clip.w)
        guard ndc.x.isFinite, ndc.y.isFinite else { return nil }
        return SIMD2<Float>(
            (ndc.x * 0.5 + 0.5) * Float(width),
            (0.5 - ndc.y * 0.5) * Float(height)
        )
    }

    private func uploadForwardLightTileHeaders() -> MTLBuffer? {
        uploadForwardValues(forwardLightTileHeaders, into: &forwardLightTileHeaderBuffer)
    }

    private func uploadForwardLightTileIndices() -> MTLBuffer? {
        uploadForwardValues(forwardLightTileIndices, into: &forwardLightTileIndexBuffer)
    }

    private func uploadForwardLights(_ lights: [GPULight]) -> MTLBuffer? {
        uploadForwardValues(lights, into: &forwardLightBuffer)
    }

    private func uploadForwardValues<T>(_ values: [T], into buffer: inout MTLBuffer?) -> MTLBuffer? {
        let byteCount = max(values.count * MemoryLayout<T>.stride, 1)
        if buffer == nil || (buffer?.length ?? 0) < byteCount {
            buffer = device.makeBuffer(length: byteCount, options: [])
        }
        guard let buffer else { return nil }
        values.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return }
            memcpy(buffer.contents(), source, bytes.count)
        }
        return buffer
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

    @MainActor
    private func drawRenderItems(_ items: ArraySlice<RenderItem>,
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats,
                                 basePipeline: MTLRenderPipelineState? = nil,
                                 shaderPipelineMode: ShaderPipelineMode = .opaque,
                                 sampleCount: Int = 1) {
        for item in items {
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount
            )
        }
    }

    @MainActor
    private func drawRenderItems(_ items: [RenderItem],
                                 encoder: MTLRenderCommandEncoder,
                                 stats: inout RendererStats,
                                 basePipeline: MTLRenderPipelineState? = nil,
                                 shaderPipelineMode: ShaderPipelineMode = .opaque,
                                 sampleCount: Int = 1) {
        for item in items {
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount
            )
        }
    }

    private func drawRenderItemSnapshots(_ items: ArraySlice<RasterRenderItemSnapshot>,
                                         encoder: MTLRenderCommandEncoder,
                                         stats: inout RendererStats,
                                         basePipeline: MTLRenderPipelineState? = nil,
                                         shaderPipelineMode: ShaderPipelineMode = .opaque,
                                         sampleCount: Int = 1) {
        for item in items {
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount
            )
        }
    }

    private func drawRenderItemSnapshots(_ items: [RasterRenderItemSnapshot],
                                         encoder: MTLRenderCommandEncoder,
                                         stats: inout RendererStats,
                                         basePipeline: MTLRenderPipelineState? = nil,
                                         shaderPipelineMode: ShaderPipelineMode = .opaque,
                                         sampleCount: Int = 1) {
        for item in items {
            drawMesh(
                item: item,
                encoder: encoder,
                stats: &stats,
                basePipeline: basePipeline,
                shaderPipelineMode: shaderPipelineMode,
                sampleCount: sampleCount
            )
        }
    }

    @MainActor
    private func drawForegroundItems(
        _ items: ArraySlice<RenderItem>,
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
        splitMainItems(items, cameraPosition: frameUniforms.cameraPositionAndTime)

        switch options.foregroundLayer.depthMode {
        case .clearDepthBeforeLayer:
            encoder.setDepthStencilState(depthState)
        case .alwaysPassNoDepthWrite:
            encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        }
        drawRenderItems(
            opaqueMainItems,
            encoder: encoder,
            stats: &stats,
            basePipeline: pipeline,
            sampleCount: sampleCount
        )

        guard !transparentMainItems.isEmpty, let transparentPipeline else { return }
        encoder.setRenderPipelineState(transparentPipeline)
        encoder.setVertexBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&uniformBytes, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        switch options.foregroundLayer.depthMode {
        case .clearDepthBeforeLayer:
            encoder.setDepthStencilState(depthReadOnlyState)
        case .alwaysPassNoDepthWrite:
            encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        }
        drawRenderItems(
            transparentMainItems,
            encoder: encoder,
            stats: &stats,
            basePipeline: transparentPipeline,
            shaderPipelineMode: usesWeightedOIT ? .weightedOIT : .alphaBlend,
            sampleCount: usesWeightedOIT ? 1 : sampleCount
        )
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

    @MainActor
    private func drawOpaqueMainItems(_ items: [RenderItem],
                                     culledObjectIDs: Set<UInt64>?,
                                     encoder: MTLRenderCommandEncoder,
                                     stats: inout RendererStats,
                                     basePipeline: MTLRenderPipelineState,
                                     sampleCount: Int) {
        guard let culledObjectIDs, !culledObjectIDs.isEmpty else {
            drawRenderItems(items, encoder: encoder, stats: &stats, basePipeline: basePipeline, sampleCount: sampleCount)
            return
        }
        for item in items {
            if culledObjectIDs.contains(MetalHiZVisibilityPass.objectID(for: item.node)) {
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

    @MainActor
    private func splitMainItems(_ items: ArraySlice<RenderItem>, cameraPosition: SIMD4<Float>) {
        opaqueMainItems.removeAll(keepingCapacity: true)
        transparentMainItems.removeAll(keepingCapacity: true)

        for item in items {
            if isRasterTransparent(item) {
                transparentMainItems.append(item)
            } else {
                opaqueMainItems.append(item)
            }
        }

        guard transparentMainItems.count > 1 else { return }
        let camera = Vector3(cameraPosition.x, cameraPosition.y, cameraPosition.z)
        transparentMainItems.sort { lhs, rhs in
            let lhsDistance = distanceSquared(from: camera, to: lhs)
            let rhsDistance = distanceSquared(from: camera, to: rhs)
            if lhsDistance != rhsDistance {
                return lhsDistance > rhsDistance
            }
            return lhs.traversalIndex < rhs.traversalIndex
        }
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

    private func layerRanges(for items: [RenderItem]) -> RenderLayerRanges {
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

    @MainActor
    private func isRasterTransparent(_ item: RenderItem) -> Bool {
        (item.material?.rasterTransmission ?? 0) > 0.001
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

    /// An alpha-blend shader material that lacks a weighted-OIT fragment: only these force the frame off
    /// weighted OIT onto the simple transparent pass (to keep their custom fragment active). Alpha-blend
    /// shader materials that registered an OIT fragment stay in weighted OIT via their OIT pipeline.
    @MainActor
    private func isRasterShaderAlphaBlendWithoutOIT(_ item: RenderItem) -> Bool {
        guard let material = item.material as? ShaderMaterial, material.rasterBlendMode == .alphaBlend else {
            return false
        }
        return !shaderMaterialRegistry.hasOITFragment(shaderID: material.shaderID)
    }

    private func isRasterShaderAlphaBlendWithoutOIT(_ item: RasterRenderItemSnapshot) -> Bool {
        guard case .shader(let material) = item.material, material.rasterBlendMode == .alphaBlend else {
            return false
        }
        return !shaderMaterialRegistry.hasOITFragment(shaderID: material.shaderID)
    }

    @MainActor
    private func distanceSquared(from camera: Vector3, to item: RenderItem) -> Float {
        let center = item.worldBounds?.center ?? transformPoint(Vector3(0, 0, 0), by: item.worldMatrix)
        let delta = center - camera
        return Vector3.dot(delta, delta)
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

    @MainActor
    private func drawMesh(
        item: RenderItem,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState? = nil,
        shaderPipelineMode: ShaderPipelineMode = .opaque,
        sampleCount: Int = 1
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        if let basePipeline {
            encoder.setRenderPipelineState(basePipeline)
        }
        encoder.setCullMode(MetalMaterialBinder.metalCullMode(for: item.material?.cullMode ?? .back))
        applyShaderMaterialPipelineIfNeeded(
            material: item.material,
            mode: shaderPipelineMode,
            sampleCount: sampleCount,
            encoder: encoder
        )
        materialBinder.bind(item.material, encoder: encoder, stats: &stats)

        var drawUniforms = GPUDrawUniforms(
            model: item.worldMatrix.metalSIMD,
            normalMatrix: item.normalMatrix
        )
        encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)

        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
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
        stats.drawnVertexCount += mesh.vertices.count
        stats.drawnTriangleCount += triangleCount(for: mesh)
    }

    private func drawMesh(
        item: RasterRenderItemSnapshot,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        basePipeline: MTLRenderPipelineState? = nil,
        shaderPipelineMode: ShaderPipelineMode = .opaque,
        sampleCount: Int = 1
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

    @MainActor
    private func applyShaderMaterialPipelineIfNeeded(
        material: (any Material)?,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let shaderMaterial = material as? ShaderMaterial else { return }
        applyShaderMaterialPipeline(
            shaderID: shaderMaterial.shaderID,
            mode: mode,
            sampleCount: sampleCount,
            encoder: encoder
        )
    }

    private func applyShaderMaterialPipelineIfNeeded(
        material: RasterMaterialSnapshot,
        mode: ShaderPipelineMode,
        sampleCount: Int,
        encoder: MTLRenderCommandEncoder
    ) {
        guard case .shader(let shaderMaterial) = material else { return }
        applyShaderMaterialPipeline(
            shaderID: shaderMaterial.shaderID,
            mode: mode,
            sampleCount: sampleCount,
            encoder: encoder
        )
    }

    private func applyShaderMaterialPipeline(
        shaderID: String,
        mode: ShaderPipelineMode,
        sampleCount: Int,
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
                colorPixelFormat: colorPixelFormat,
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
