// atomic-feature: editor.wireframe sweep

import MetalKit
import simd

/// Encodes the realtime forward raster pass.
///
/// Snapshot-only: every encoding entry point consumes `RenderFrameSnapshot` /
/// `RasterRenderItemSnapshot` value data, never live `Node`/`Mesh`/`Material` objects, so all of
/// it is safe to run on the render worker. (The former live `SceneRenderSubmission`/`RenderItem`
/// overload family was deleted once the callers migrated to snapshots.)
///
/// Composition root of the split forward-pass parts: pipeline/depth/
/// sampler state and the shader-material registry live in `MetalForwardPipelineStore`, the sky
/// background in `MetalSkyRenderer`, snapshot draw submission (per-item draws, main-layer
/// split/sort, layer ranges, section-cut grouping) in `MetalForwardDrawEncoder`, and per-tile
/// light binning in `MetalForwardLightTiling`. This type keeps the frame-uniform packing and the
/// forward-pass orchestration, plus thin delegating members so `MetalRenderer` and the tests keep
/// their call sites.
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
        var atmosphereMultipleScatteringLUT: MTLTexture? = nil
        var atmosphereSkyViewLUT: MTLTexture? = nil
        var atmosphereAerialRadianceLUT: MTLTexture? = nil
        var atmosphereAerialTransmittanceLUT: MTLTexture? = nil
        /// Screen-space GI injection texture: last frame's temporally accumulated,
        /// full-resolution bounce irradiance + confidence, bound at fragment texture 24. `nil`
        /// (SSGI off / no history yet) binds a transparent placeholder — with `ssgiOptions.x == 0`
        /// the shader never samples it.
        var ssgiTexture: MTLTexture? = nil
        /// The direction the screen-space GI injection comes from (texture 36).
        var ssgiDirectionTexture: MTLTexture? = nil
        /// This frame's traced reflections, radiance + confidence (texture 37). `nil` binds a placeholder
        /// the shader never reads while `reflectionOptions.x == 0`.
        var reflectionTexture: MTLTexture? = nil
    }

    struct ShadowBindings {
        /// Created with this frame's shadow bindings and shared by their value copies. Encoding is
        /// exclusive to one encoder at a time; recreate bindings for each frame/slot acquisition, never cache them
        /// across frames. Shadow assignments are part of the exact light upload key.
        let lightUploads = MetalForwardLightUploadScope()
        var directionalDepthTexture: MTLTexture?
        var pointShadowCubeArray: MTLTexture?
        var pointShadowSlices: [Int]
        var spotShadowDepthArray: MTLTexture?
        var spotShadowSlices: [Int]
        var spotShadowViewProjections: [Matrix4x4]
        var spotShadowTexelSize: Float
        var spotShadowNormalOffset: Float
        /// Per spot-shadow slice area-light PCSS source-radius coefficient. Zero for ordinary spot
        /// lights and unused slices, preserving the historical spot-shadow PCF path.
        var spotShadowAreaRadii: SIMD4<Float> = .zero
        /// Ray-traced shadow-mask layer per light index (-1 = this light uses its shadow map). Empty
        /// (default) when ray-traced shadows are inactive, keeping every light on the shadow-map path.
        var rtShadowLayers: [Int] = []
        /// Surface-space visibility uses the same normalized UVs as the optional indirect atlas.
        var rtShadowCharts: MetalLightmapPass.Charts?
        /// Ray-traced shadow-mask texture array (one r8Unorm layer per ray-traced light), or `nil` when
        /// inactive. Bound at fragment `texture(23)`; a placeholder is bound in its place when `nil`.
        var rtShadowMaskTexture: MTLTexture? = nil
        /// The sky-occlusion height map (fragment `texture(33)`), or `nil` when sky occlusion is off.
        var skyOcclusion: MetalSkyOcclusionPass.Output? = nil
        /// The probe volume's atlases and grid (fragment `texture(34)`/`texture(35)`), or `nil` when off.
        var probeVolume: MetalProbeVolumePass.Output? = nil
        /// The scene lightmap (fragment `texture(38)`, its lamps' light `texture(39)`) and where each draw lies
        /// in it, or `nil` when off.
        var lightmap: MetalLightmapPass.Output? = nil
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
        var usesInstancedMeshDrawing: Bool = true
        /// The surface channel group host surfaces write instead of their lighting, if any.
        var surfaceChannelView: SurfaceChannelView? = nil
        /// Whether the rooms' light eases from what it was to what it is: live frames only.
        var easesRoomLight: Bool = false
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
        /// Draws only the additive main items (``SurfaceBlendMode/additive``) into the scene colour:
        /// with weighted OIT they cannot go into the OIT targets, so the frame draws them on their
        /// own before the OIT composite. Pass the alpha-blend pipeline as `transparentPipeline`; each
        /// draw binds its additive twin.
        case additiveOnly
    }

    private let device: MTLDevice
    /// Pipeline/depth/sampler state objects, the shader-material registry, and placeholder bind fixtures.
    private let pipelines: MetalForwardPipelineStore
    /// Procedural/cubemap sky background draw.
    private let skyRenderer: MetalSkyRenderer
    /// Snapshot draw submission: per-item draws, main-layer split/sort, layer ranges, section cut.
    private let drawEncoder: MetalForwardDrawEncoder

    private var viewportGridPlaneVertexBuffer: MTLBuffer?
    private var viewportGridPlaneVertexCount = 0
    private var viewportGridPlaneBufferSettings: RendererViewportGridSettings?
    /// Per-tile light binning (CPU fallback + GPU compute) and the shared light/tile buffers.
    private let lightTiling: MetalForwardLightTiling
    /// Tile binning for the reduced-resolution transparent pass, kept as a separate buffer
    /// store from `lightTiling`: the reduced pass bins lights over the reduced target's pixel grid,
    /// and rewriting that grid into the frame slot's full-resolution buffers mid-frame would corrupt
    /// the bindings the frame's earlier forward/transparent encoders reference (CPU tile writes land
    /// at encode time, before any of the frame's GPU work runs). A frame's bindings must stay
    /// immutable per grid once computed.
    private let reducedResolutionLightTiling: MetalForwardLightTiling
    /// The interior daylight's room grid (fragment `texture(41)`).
    private let roomLightGrid: MetalRoomLightGridTexture
    /// The share the rooms' light before the last change still had in the last frame, 0...1.
    private(set) var oldRoomLightShare: Float = 0

    /// - Parameter frameSlotCount: Independent per-frame slot count for the CPU-written light/tiling
    ///   buffers (see `MetalForwardLightTiling`): the renderer's frames-in-flight count plus one extra
    ///   slot for offscreen renders that can overlap in-flight live frames.
    init(device: MTLDevice, materialBinder: MetalMaterialBinder, resourceCache: MetalResourceCache, frameSlotCount: Int = 1) {
        self.device = device
        self.lightTiling = MetalForwardLightTiling(device: device, frameSlotCount: frameSlotCount)
        self.reducedResolutionLightTiling = MetalForwardLightTiling(device: device, frameSlotCount: frameSlotCount)
        self.roomLightGrid = MetalRoomLightGridTexture(device: device)
        let pipelines = MetalForwardPipelineStore(device: device)
        self.pipelines = pipelines
        self.skyRenderer = MetalSkyRenderer(pipelines: pipelines)
        self.drawEncoder = MetalForwardDrawEncoder(
            device: device,
            materialBinder: materialBinder,
            resourceCache: resourceCache,
            pipelines: pipelines,
            frameSlotCount: frameSlotCount
        )
    }

    // MARK: - Pipeline store delegates (call sites and source guards unchanged)

    var isReady: Bool { pipelines.isReady }
    /// Specialized pipelines built so far, for tests that wait for one.
    var specializedPipelineCount: Int { pipelines.specializedPipelineCount }
    var hasMultisamplePipeline: Bool { pipelines.hasMultisamplePipeline }
    var singleSamplePipeline: MTLRenderPipelineState? { pipelines.pipeline }
    var depthReadOnlyState: MTLDepthStencilState? { pipelines.depthReadOnlyState }
    var depthAlwaysReadOnlyState: MTLDepthStencilState? { pipelines.depthAlwaysReadOnlyState }

    func pipelineForRenderPass(useMSAA: Bool) -> MTLRenderPipelineState? {
        pipelines.pipelineForRenderPass(useMSAA: useMSAA)
    }

    func transparentPipelineForRenderPass(useMSAA: Bool) -> MTLRenderPipelineState? {
        pipelines.transparentPipelineForRenderPass(useMSAA: useMSAA)
    }

    func transparentWeightedOITPipelineForRenderPass() -> MTLRenderPipelineState? {
        pipelines.transparentWeightedOITPipeline
    }

    /// The stock alpha-blend transparent pipeline for the reduced-resolution side target
    /// (see `MetalForwardPipelineStore.reducedTargetTransparentPipeline(colorFormat:sampleCount:)`).
    func reducedTargetTransparentPipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        pipelines.reducedTargetTransparentPipeline(colorFormat: colorFormat, sampleCount: sampleCount)
    }

    /// HDR ordering: the stock opaque forward pipeline matched to `colorFormat`/`sampleCount`
    /// (see `MetalForwardPipelineStore.formatMatchedOpaquePipeline(colorFormat:sampleCount:)`).
    func formatMatchedOpaquePipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        pipelines.formatMatchedOpaquePipeline(colorFormat: colorFormat, sampleCount: sampleCount)
    }

    /// HDR ordering: the skybox pipeline matched to `colorFormat`/`sampleCount`. Exposed so the
    /// renderer can pre-flight every writer's variant before committing a frame to HDR ordering
    /// (see `MetalForwardPipelineStore.formatMatchedSkyboxPipeline(colorFormat:sampleCount:)`).
    func formatMatchedSkyboxPipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        pipelines.formatMatchedSkyboxPipeline(colorFormat: colorFormat, sampleCount: sampleCount)
    }

    /// HDR ordering: the light-visual pipeline matched to `colorFormat`/`sampleCount`
    /// (see `MetalForwardPipelineStore.formatMatchedLightVisualPipeline(colorFormat:sampleCount:)`).
    func formatMatchedLightVisualPipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        pipelines.formatMatchedLightVisualPipeline(colorFormat: colorFormat, sampleCount: sampleCount)
    }

    /// HDR ordering: the viewport-grid-plane pipeline matched to `colorFormat`/`sampleCount`
    /// (see `MetalForwardPipelineStore.formatMatchedGridPlanePipeline(colorFormat:sampleCount:)`).
    func formatMatchedGridPlanePipeline(
        colorFormat: MTLPixelFormat,
        sampleCount: Int = 1
    ) -> MTLRenderPipelineState? {
        pipelines.formatMatchedGridPlanePipeline(colorFormat: colorFormat, sampleCount: sampleCount)
    }

    /// Test seam: the registered-material alpha-blend pipeline the reduced pass would bind for
    /// `shaderID` against a target of `colorFormat`. Mirrors the draw encoder's lookup
    /// (`.reducedCoverage`, sampleCount 1) so a test can assert the registry builds a variant matching the
    /// reduced target's format instead of the configured drawable format. Not used on the render path.
    func reducedTargetShaderMaterialPipelineForTesting(
        shaderID: String,
        colorFormat: MTLPixelFormat
    ) -> MTLRenderPipelineState? {
        pipelines.shaderMaterialPipeline(
            shaderID: shaderID,
            colorFormat: colorFormat,
            sampleCount: 1,
            isBlendingEnabled: true, writesCoverage: true
        )?.state
    }

    func registerShaderMaterial(_ definition: MetalShaderMaterialDefinition, defaultLibrary: MTLLibrary?) throws {
        try pipelines.registerShaderMaterial(definition, defaultLibrary: defaultLibrary)
    }

    func unregisterShaderMaterial(shaderID: String) {
        pipelines.unregisterShaderMaterial(shaderID: shaderID)
    }

    /// Whether a shader-material pipeline a live frame asked for is still to come into use.
    var hasPendingShaderMaterialPipelines: Bool { pipelines.hasPendingShaderMaterialPipelines }

    /// Takes over the shader-material pipelines built since the last frame. Call before a frame encodes, with no
    /// other encoding; `waitsForShaderMaterials` is for stills, which must draw every material.
    func beginFrame(waitsForShaderMaterials: Bool) {
        pipelines.beginFrame(waitsForShaderMaterials: waitsForShaderMaterials)
    }

    func configureCore(library: MTLLibrary, colorPixelFormat: MTLPixelFormat) throws {
        try pipelines.configureCore(library: library, colorPixelFormat: colorPixelFormat)
        try lightTiling.configure(library: library)
        try reducedResolutionLightTiling.configure(library: library)
    }

    func configureView(library: MTLLibrary, formats: MetalViewFormats) throws {
        try pipelines.configureView(library: library, formats: formats)
    }

    // MARK: - Snapshot layer queries (delegating to the draw encoder)

    /// Whether `snapshot` has a transparent main item for the inline transparent layer to draw.
    ///
    /// With `separatesReducedResolution`, transparent items flagged for reduced-resolution rendering
    /// do not count: the reduced side pass draws them, so a frame whose only transparency is a
    /// reduced shell has no inline transparent work — and must not plan the refraction split or the
    /// weighted-OIT pass, whose inline transparent encoder would then end with no GPU work.
    func hasRasterTransparentMainItems(in snapshot: RenderFrameSnapshot, separatesReducedResolution: Bool = false) -> Bool {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        guard !ranges.main.isEmpty else { return false }

        for item in snapshot.visibleItems.hot[ranges.main] where drawEncoder.isRasterTransparent(item) {
            if separatesReducedResolution && drawEncoder.isReducedResolutionTransparent(item) { continue }
            return true
        }
        return false
    }

    /// The opaque world items the raster velocity pass re-draws: the background layer
    /// plus the non-transparent main-layer items — the same set the forward opaque stage covers.
    /// Foreground items are post-scene chrome (drawn after the TAA resolve) and transparent
    /// surfaces have no single-layer motion, so both are excluded.
    func velocityOpaqueItems(in snapshot: RenderFrameSnapshot) -> [RasterRenderItemHot] {
        let hot = snapshot.visibleItems.hot
        let ranges = drawEncoder.layerRanges(for: hot)
        var items = Array(hot[ranges.background])
        items.append(contentsOf: hot[ranges.main].filter { !drawEncoder.isRasterTransparent($0) })
        return items
    }

    func hasRasterShaderAlphaBlendMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        guard !ranges.main.isEmpty else { return false }

        // Shader-blend classification lives in the cold material; the main range indexes cold 1:1.
        let cold = snapshot.visibleItems.cold
        for index in ranges.main where drawEncoder.isRasterShaderAlphaBlendWithoutOIT(cold[index]) {
            return true
        }
        return false
    }

    /// Whether a transparent shader material in `snapshot`'s main layer reads the opaque scene depth
    /// (`texture(32)`, by its pipeline's reflection) when drawn under the given transparency path: only
    /// then does the frame copy the depth for it.
    func transparentShaderMaterialsReadSceneDepth(in snapshot: RenderFrameSnapshot, usesWeightedOIT: Bool,
                                                  colorFormat: MTLPixelFormat?) -> Bool {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        let hot = snapshot.visibleItems.hot, cold = snapshot.visibleItems.cold
        let mode: MetalForwardDrawEncoder.ShaderPipelineMode = usesWeightedOIT ? .weightedOIT : .alphaBlend
        for index in ranges.main where drawEncoder.isRasterTransparent(hot[index]) {
            guard case .shader = cold[index].material else { continue }
            let pipeline = drawEncoder.resolveShaderMaterialPipeline(
                material: cold[index].material, mode: mode, sampleCount: 1,
                colorFormat: colorFormat ?? pipelines.colorPixelFormat)
            if pipeline?.bindingUsage.readsFragmentTexture(Self.sceneDepthTextureIndex) == true { return true }
        }
        return false
    }

    /// The fragment slot of the opaque scene depth for shader materials (`AtomicShaderMaterial.h`).
    static let sceneDepthTextureIndex = 32

    /// Copies the opaque `depth` into a texture shader materials can sample, or returns nil.
    func copySceneDepthForShaderMaterials(_ depth: MTLTexture, commandBuffer: MTLCommandBuffer) -> MTLTexture? {
        guard let copy = pipelines.sceneDepthCopyTexture(matching: depth),
              let blit = commandBuffer.makeBlitCommandEncoder() else { return nil }
        blit.label = "Scene depth for shader materials"
        blit.copy(from: depth, to: copy)
        blit.endEncoding()
        return copy
    }

    /// Whether `snapshot` has an additive main item (``SurfaceBlendMode/additive``), which a
    /// weighted-OIT frame draws in its own `.additiveOnly` layer.
    func hasRasterAdditiveMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        return snapshot.visibleItems.hot[ranges.main].contains { $0.isAdditive }
    }

    /// Whether `snapshot` has a transparent main item that is not additive: without one, weighted OIT
    /// would open its targets for nothing, so the frame keeps sorted transparency.
    func hasRasterNonAdditiveTransparentMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        return snapshot.visibleItems.hot[ranges.main].contains {
            drawEncoder.isRasterTransparent($0) && !$0.isAdditive
        }
    }

    /// Whether `snapshot` has any transparent main item flagged for reduced-resolution rendering — the
    /// renderer uses this to decide whether to allocate the reduced target + composite.
    func hasReducedResolutionTransparentMainItems(in snapshot: RenderFrameSnapshot) -> Bool {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        guard !ranges.main.isEmpty else { return false }
        for item in snapshot.visibleItems.hot[ranges.main]
        where drawEncoder.isRasterTransparent(item) && drawEncoder.isReducedResolutionTransparent(item) {
            return true
        }
        return false
    }

    /// The largest (coarsest) reduced-resolution scale requested by the flagged transparent items in
    /// `snapshot`, or `nil` if none. Used to size the reduced target.
    func reducedResolutionScale(in snapshot: RenderFrameSnapshot) -> Float? {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        guard !ranges.main.isEmpty else { return nil }
        let cold = snapshot.visibleItems.cold
        var scale: Float?
        for item in snapshot.visibleItems.hot[ranges.main] where drawEncoder.isRasterTransparent(item) {
            guard case .shader(let material) = cold[item.coldIndex].material,
                  let settings = material.reducedResolution, settings.reducesResolution else { continue }
            scale = min(scale ?? settings.scale, settings.scale)
        }
        return scale
    }

    /// Effective upsample filter for the generic reduced-resolution transparent layer. The current
    /// ShaderMaterial side target has no complete reduced/full-resolution opaque-depth contract, so an
    /// authored `.depthAware` preference resolves to `.bilinear` rather than sampling invalid side depth.
    /// Dedicated renderer effects select their filters independently and are unaffected.
    func reducedResolutionUpsampleFilter(in snapshot: RenderFrameSnapshot) -> RendererUpsampleFilter {
        let ranges = drawEncoder.layerRanges(for: snapshot.visibleItems.hot)
        guard !ranges.main.isEmpty else { return .bilinear }
        let cold = snapshot.visibleItems.cold
        for item in snapshot.visibleItems.hot[ranges.main] where drawEncoder.isRasterTransparent(item) {
            guard case .shader(let material) = cold[item.coldIndex].material,
                  let settings = material.reducedResolution, settings.reducesResolution else { continue }
            return settings.effectiveShaderMaterialUpsampleFilter
        }
        return .bilinear
    }

    /// Delegate kept so `encodeForwardPass`/`encodeDepthPrepass` read as before the split (and the
    /// light-binding source guard keeps its `let ranges = layerRanges` anchor).
    private func layerRanges(for items: [RasterRenderItemHot]) -> MetalForwardDrawEncoder.RenderLayerRanges {
        drawEncoder.layerRanges(for: items)
    }

    // MARK: - Frame uniforms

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

        var uniforms = GPUFrameUniforms(
            viewProj: viewProjection,
            cameraPositionAndTime: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, time),
            ambientColorAndLightCount: SIMD4<Float>(
                snapshot.ambientLight.x,
                snapshot.ambientLight.y,
                snapshot.ambientLight.z,
                Float(snapshot.lights.count)
            ),
            rendererOptions: SIMD4<Float>(
                options.surfaceChannelView?.shaderCode ?? Float(options.debugViewMode.rawValue),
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
                shadowSettings.depthBias,
                shadowSettings.slopeDepthBias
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
            clipCapColorAndEnabled: clipCapColorAndEnabled(snapshot),
            spotShadowAreaRadii: shadows.spotShadowAreaRadii,
            atmosphereOzone: options.atmosphere.gpuOzone,
            volumetricBoundsMin: options.volumetric.gpuBoundsMin,
            volumetricBoundsMax: options.volumetric.gpuBoundsMax,
            volumetricFootprint: options.volumetric.footprintMask ?? .zero
        )
        // Scene and sky inputs for shader materials; the per-pass lanes (viewport, which scene
        // textures are real) are set where each pass encodes.
        uniforms.inverseViewProj = viewProjection.inverse
        uniforms.setSky(ShaderSkyUniforms(
            background: snapshot.environment.background,
            hasEnvironmentCube: environment.hasSpecularIBL && environment.prefilteredTexture != nil,
            environmentIntensity: environment.intensity,
            maxSpecularMip: environment.maxSpecularMip,
            lights: snapshot.lights,
            atmosphere: options.atmosphere))

        // The section cut's bound: zero without one, so single-plane cuts are unchanged.
        uniforms.clipBound = snapshot.clipPlane?.boundEquation ?? .zero

        // Channel classification leaves the expensive height-map shader feature disabled.
        let skySettings = shadowSettings.skyOcclusion
        if skySettings.isEnabled, let channels = skySettings.shelteredChannels {
            uniforms.skyOcclusionParams.y = skySettings.strength
            uniforms.skyOcclusionLight = SIMD4(skySettings.shelteredDirectionalIntensity, 1, Float(channels.rawValue),
                                               skySettings.shelteredBelow ?? .greatestFiniteMagnitude)
        } else if let sky = shadows.skyOcclusion {
            let settings = shadowSettings.skyOcclusion
            uniforms.skyOcclusionViewProj = sky.viewProjection.metalSIMD
            uniforms.skyOcclusionParams = SIMD4<Float>(1, settings.strength, settings.reach, sky.top)
            // A 1.5-texel push along the normal keeps a surface from finding itself in the map.
            uniforms.skyOcclusionDepth = SIMD4<Float>(sky.depthRange, sky.texelWorldSize,
                                                      sky.texelWorldSize * 1.5, settings.softness)
            uniforms.skyOcclusionLight = SIMD4<Float>(settings.shelteredDirectionalIntensity, 0, 0, 0)
        }

        // Probe volume: zero (off) unless the probes hold light this frame.
        if let probes = shadows.probeVolume {
            uniforms.probeVolumeOrigin = probes.origin
            uniforms.probeVolumeSpacing = probes.spacing
            uniforms.probeVolumeCounts = probes.counts
            uniforms.probeVolumeParams = probes.params
        }

        // Scene lightmap: zero (off) unless the atlas holds light this frame.
        if let lightmap = shadows.lightmap {
            uniforms.lightmapParams = lightmap.params
        }

        // Interior daylight's room grid: off unless the host gave a valid one. The sky layer comes with the surface
        // atlas, in the RT shadow pass.
        let rooms = options.shadowSettings.interiorDaylight.rooms
        oldRoomLightShare = roomLightGrid.update(to: rooms, eases: options.easesRoomLight, at: CACurrentMediaTime())
        if let rooms, roomLightGrid.texture != nil {
            uniforms.interiorDaylightParams = SIMD4<Float>(-1, 1 + oldRoomLightShare, rooms.faceOffset, rooms.cellSize)
            uniforms.interiorDaylightGrid = SIMD4<Float>(rooms.origin.x, rooms.origin.y,
                                                         Float(rooms.columns), Float(rooms.rows))
            uniforms.interiorDaylightHeights = SIMD4<Float>(
                rooms.floorHeight, rooms.ceilingHeight, max(options.shadowSettings.interiorDaylight.daylightGain, 0), 0)
        }

        // Where each cascade's window lies in its wrapped map (`DirectionalShadowWindow`).
        for (index, window) in shadowFrame.cascadeWindows.prefix(RendererShadowSettings.maxCascades).enumerated() {
            let offset = window.wrapOffset
            uniforms.shadowCascadeWrapU[index] = offset.x
            uniforms.shadowCascadeWrapV[index] = offset.y
        }

        uniforms.setCascadeCasterReach(shadowFrame.cascadeCasterRects)
        return uniforms
    }

    /// Packs the section-cut cap fill for the frame: rgb = linear cap color, w = 1 when a clip plane
    /// is active (so the cap pass shades), 0 otherwise. Returns `.zero` with no cut, so a clip-free
    /// scene is byte-identical (the forward shaders read this only via the additive cap pass).
    private func clipCapColorAndEnabled(_ snapshot: RenderFrameSnapshot) -> SIMD4<Float> {
        guard snapshot.clipPlane != nil else { return .zero }
        let color = snapshot.clipCapMaterial.linearColor
        return SIMD4<Float>(color.x, color.y, color.z, 1)
    }

    // MARK: - Sky + light visual

    /// Draws the procedural gradient sky as a fullscreen triangle at the start of the forward
    /// pass (see `MetalSkyRenderer.drawSkyIfNeeded`).
    func drawSkyIfNeeded(
        sceneEnvironment: SceneEnvironment,
        environment: EnvironmentBindings,
        frameUniforms: GPUFrameUniforms,
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        lights: [RenderLight],
        atmosphere: RendererAtmosphereSettings,
        atmosphereTransmittanceLUT: MTLTexture?,
        encoder: MTLRenderCommandEncoder,
        targetColorFormat: MTLPixelFormat? = nil,
        sampleCount: Int = 1
    ) {
        skyRenderer.drawSkyIfNeeded(
            sceneEnvironment: sceneEnvironment,
            environment: environment,
            frameUniforms: frameUniforms,
            viewProjection: viewProjection,
            cameraPosition: cameraPosition,
            lights: lights,
            atmosphere: atmosphere,
            atmosphereTransmittanceLUT: atmosphereTransmittanceLUT,
            encoder: encoder,
            targetColorFormat: targetColorFormat,
            sampleCount: sampleCount
        )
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
        encoder: MTLRenderCommandEncoder,
        targetColorFormat: MTLPixelFormat? = nil,
        sampleCount: Int = 1
    ) {
        // Pick a pipeline whose sample count matches this encoder. `lightVisualPipeline` carries the
        // on-screen view's MSAA sample count, so the single-sample offscreen still path must use the
        // single-sample variant instead — binding an MSAA pipeline into a single-sample encoder asserts.
        // HDR ordering: `targetColorFormat` binds the format-matched variant for the HDR scene color;
        // `nil` (every display-referred caller) keeps the configured format.
        let resolvedPipeline: MTLRenderPipelineState?
        if sampleCount > 1 {
            resolvedPipeline = targetColorFormat.map {
                pipelines.formatMatchedLightVisualPipeline(colorFormat: $0, sampleCount: sampleCount)
            } ?? pipelines.lightVisualPipeline
        } else {
            resolvedPipeline = pipelines.singleSampleLightVisualPipeline(colorFormat: targetColorFormat)
        }
        guard settings.isEnabled,
              let lightVisualPipeline = resolvedPipeline,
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

        drawEncoder.encoderState.setRenderPipelineState(lightVisualPipeline, on: encoder)
        drawEncoder.encoderState.setDepthStencilState(depthReadOnlyState, on: encoder)
        drawEncoder.encoderState.setCullMode(.none, on: encoder)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPULightVisualUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    // MARK: - Pass encoding

    /// Depth-only pre-pass over opaque main-layer scene geometry. Editor chrome (grid,
    /// gizmos, selection) then depth-tests against real rasterized depth — identical to the raster
    /// path — instead of a synthetic depth reconstructed from ray hits. `pipeline` is the forward
    /// vertex shader with no fragment, so each mesh's depth is written with the same transform `v_main`
    /// uses in the colour pass and matches the grid's rasterization exactly (no bias, no flicker).
    @MainActor
    func encodeDepthPrepass(
        snapshot: RenderFrameSnapshot,
        frameUniforms: inout GPUFrameUniforms,
        pipeline: MTLRenderPipelineState,
        cutoutPipeline: MTLRenderPipelineState? = nil,
        viewportSize: CGSize,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats,
        frameSlot: Int
    ) {
        drawEncoder.encoderState.begin(encoder)
        let ranges = layerRanges(for: snapshot.visibleItems.hot)
        drawEncoder.splitMainItemSnapshots(
            snapshot.visibleItems.hot[ranges.main],
            cameraPosition: frameUniforms.cameraPositionAndTime
        )
        // Bind nothing when no draw can follow. The path-tracer preview calls this over a scene whose
        // raster mesh buffers a PT-only session never uploaded (deliberately — see the chrome upload
        // gate in `MetalRenderer`), so the whole item list resolves to nothing and every bind below
        // would end encoding unconsumed.
        guard drawEncoder.hasDrawableMeshBuffers(drawEncoder.opaqueMainItemSnapshots) else { return }

        drawEncoder.encoderState.setRenderPipelineState(pipeline, on: encoder)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(viewportSize.width),
            height: Double(viewportSize.height),
            znear: 0,
            zfar: 1
        ))
        drawEncoder.encoderState.setDepthStencilState(pipelines.depthState, on: encoder)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        let instanceFrame = drawEncoder.prepareInstanceFrame(
            items: snapshot.visibleItems,
            frameSlot: frameSlot,
            includesClipCapRegion: false,
            usesInstancing: snapshot.settings.usesInstancedMeshDrawing,
            stats: &stats
        )
        // The depth-only pipeline has no fragment function, so material binding is skipped whole:
        // every fragment-stage bind would be dead weight (and an unused-binding validation warning).
        // Masked casters are the one exception: they swap to the alpha-tested variant, which reads
        // only the mask and its threshold, so they do not write depth across their holes and occlude
        // whatever stands behind them.
        drawEncoder.drawRenderItemSnapshots(
            drawEncoder.opaqueMainItemSnapshots,
            cold: snapshot.visibleItems.cold,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            instanceFrame: instanceFrame,
            basePipeline: pipeline,
            alphaCutoutPipeline: cutoutPipeline,
            shaderPipelineMode: .disabled,
            bindsMaterial: false
        )
    }

    /// Snapshot-backed forward pass used as the migration boundary for future off-main encoding.
    ///
    /// - Parameter specializesOpaqueShading: Whether opaque stock draws may use a pipeline specialized to
    ///   the features the frame needs (``MetalForwardPipelineStore/specializedTwin(of:features:)``). Live
    ///   frames only: a build lands in the background, so an offscreen still keeps the general pipeline
    ///   and stays deterministic.
    /// - Parameter commandBuffer: The uncommitted command buffer `encoder` records into.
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
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats,
        frameSlot: Int,
        layerMode: LayerMode = .all,
        refractionTexture: MTLTexture? = nil,
        sceneDepthTexture: MTLTexture? = nil,
        precomputedTileBindings: ForwardLightTileBindings? = nil,
        hiZCulledObjectIDs: Set<UInt64>? = nil,
        sampleCount: Int = 1,
        usesWeightedOIT: Bool = false,
        targetColorFormat: MTLPixelFormat? = nil,
        bindsFragmentResources: Bool = true,
        specializesOpaqueShading: Bool = false
    ) {
        // In the reduced-resolution pass the color attachment is the HDR side target, whose
        // pixel format differs from the drawable-format `pipeline`/`transparentPipeline` the caller
        // passes. Resolve format-matching variants once so every `setRenderPipelineState` below binds
        // a pipeline whose color format matches the framebuffer (Metal validates this at bind time).
        // For every other layer mode (and when `targetColorFormat` is nil or already matches) these
        // resolve to the passed-in pipelines unchanged.
        let reducedColorFormat = targetColorFormat ?? pipelines.colorPixelFormat
        let effectiveTransparentPipeline: MTLRenderPipelineState?
        if layerMode == .reducedResolutionOnly, let targetColorFormat {
            effectiveTransparentPipeline = pipelines.reducedTargetTransparentPipeline(
                colorFormat: targetColorFormat, sampleCount: sampleCount, writesCoverage: true)
        } else {
            effectiveTransparentPipeline = transparentPipeline
        }
        // Opaque draws bind the twin of `pipeline` that cannot discard, unless a section cut needs the
        // discard everywhere; draws with an alpha cutout switch back to `pipeline` (see
        // `MetalForwardDrawEncoder.opaquePipelines`).
        let opaquePipeline: MTLRenderPipelineState
        var opaqueUsage = RenderPipelineBindingUsage.all
        if snapshot.clipPlane != nil {
            opaquePipeline = pipeline
        } else if specializesOpaqueShading {
            let features = ForwardFeatures(frame: frameUniforms, snapshot: snapshot)
            let specialized = pipelines.specializedTwin(of: pipeline, features: features)
            opaquePipeline = specialized?.state ?? pipeline
            opaqueUsage = specialized?.bindingUsage ?? .all
            // The surface atlas comes into use in a moment: its pipeline is built while it is traced, not after.
            if stats.surfaceShadowBakePending {
                _ = pipelines.specializedTwin(of: pipeline, features: features.union(.rayTracedShadows))
            }
        } else {
            opaquePipeline = pipelines.nonDiscardingTwin(of: pipeline) ?? pipeline
        }
        drawEncoder.opaquePipelines = opaquePipeline === pipeline ? nil
            : MetalForwardDrawEncoder.OpaquePipelines(nonDiscarding: opaquePipeline, discarding: pipeline,
                                                      nonDiscardingUsage: opaqueUsage)
        defer { drawEncoder.opaquePipelines = nil }
        drawEncoder.encoderState.begin(encoder, commandBuffer: commandBuffer)
        drawEncoder.encoderState.suppressFragmentTextures = !bindsFragmentResources
        drawEncoder.bindsFragmentResources = bindsFragmentResources
        let instanceFrame = drawEncoder.prepareInstanceFrame(
            items: snapshot.visibleItems,
            frameSlot: frameSlot,
            includesClipCapRegion: snapshot.clipPlane != nil,
            usesInstancing: options.usesInstancedMeshDrawing
                && layerMode != .transparentOnly
                && layerMode != .reducedResolutionOnly
                && layerMode != .additiveOnly,
            stats: &stats
        )
        encoder.setFrontFacing(.counterClockwise)
        // No pipeline/cull/frame-byte binds here: every draw path below binds its own through the
        // state cache, and prologue state that the first drawer (often the viewport grid, with an
        // empty background layer) replaces unconsumed is itself a validation warning.

        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(viewportSize.width),
            height: Double(viewportSize.height),
            znear: 0,
            zfar: 1
        ))
        // No prologue fill-mode set: each drawing block below binds it through the state cache
        // right before its draws — an empty-layer pass otherwise encodes a fill mode nothing
        // consumes ("previous setTriangleFillMode was unused", feature-sweep wireframe finding).
        let itemFillMode: MTLTriangleFillMode = options.isWireframeModeEnabled ? .lines : .fill

        // Tile options reach every layer's uniforms. The graph supplies precomputed per-grid
        // bindings; light uploads below are shared across encoders of this frame. A pass that binds
        // no fragment resources (the reflection G-buffer) never reads the light lists, so it bins
        // nothing.
        let tileBindings = precomputedTileBindings ?? (bindsFragmentResources ? updateForwardLightTilesCPU(
            layerMode: layerMode,
            lights: snapshot.lights,
            viewProjection: frameUniforms.viewProj,
            viewportSize: viewportSize,
            frameSlot: frameSlot
        ) : nil)
        frameUniforms.forwardTileOptions = tileBindings?.options ?? .zero
        frameUniforms.setSceneInputs(viewportSize: viewportSize, hasSceneColor: refractionTexture != nil,
                                     hasSceneDepth: sceneDepthTexture != nil)
        // Shader materials that read the scene depth bind it per draw (`bindSceneDepth`).
        drawEncoder.sceneDepthTexture = sceneDepthTexture
        defer { drawEncoder.sceneDepthTexture = nil }
        drawEncoder.lightmapCharts = shadows.lightmap?.charts ?? shadows.rtShadowCharts
        defer { drawEncoder.lightmapCharts = nil }

        let lightBuffer = bindsFragmentResources
            ? makeVolumetricLightBuffer(snapshot: snapshot, shadows: shadows, frameSlot: frameSlot, stats: &stats)
            : nil

        // Fragment-stage frame resources (environment/shadow/LTC textures, samplers, light + tile
        // buffers) bind only for pipelines that read them — slot by slot — and only once the pass
        // reaches a layer that draws with one. Three ways they would otherwise go unconsumed:
        //
        // - `bindsFragmentResources == false`: the SSR G-buffer prepass reuses this pass with
        //   `f_gbuffer`, which consumes just the vertex transform and MaterialUniforms.
        // - No shading layer draws at all. The viewport grid and the light-source visual carry their
        //   own fragment shaders and read none of this, so an encoder whose only content is grid or
        //   visual — an offscreen still of a scene with no meshes, say — ends encoding with the whole
        //   set unbound-but-unread: one validation warning per binding (self-check finding).
        // - A layer draws only host shader materials whose fragments read none (or part) of it. A
        //   procedural fragment reading just its parameter block, alone in the reduced-resolution side
        // encoder, left 38 bindings unread per frame. Each layer
        //   block therefore passes the union of its draws' reflected usage
        //   (`RenderPipelineBindingUsage`), and a slot binds the first time a block reads it. Stock
        //   pipelines read everything (`.all`), so a block holding one stock draw binds the full set
        //   exactly as before.
        var boundFragmentFrameResources = RenderPipelineBindingUsage.none
        func bindFragmentFrameResources(_ usage: RenderPipelineBindingUsage) {
            guard bindsFragmentResources else { return }
            let pending = usage.subtracting(boundFragmentFrameResources)
            boundFragmentFrameResources.formUnion(usage)
            func bindTexture(_ texture: MTLTexture?, index: Int) {
                if pending.readsFragmentTexture(index) {
                    encoder.setFragmentTexture(texture, index: index)
                }
            }

            if pending.readsFragmentSampler(0), let sampler = pipelines.defaultSamplerState {
                // Through the state cache: draws of `.nearest` texture materials switch this slot.
                drawEncoder.encoderState.setMaterialTextureSampler(sampler, on: encoder)
            }
            if pending.readsFragmentSampler(1), let shadowSamplerState = pipelines.shadowSamplerState {
                encoder.setFragmentSamplerState(shadowSamplerState, index: 1)
            }
            if let shadowDepthTexture = shadows.directionalDepthTexture {
                bindTexture(shadowDepthTexture, index: 3)
            }
            bindTexture(environment.irradianceTexture ?? pipelines.placeholderEnvironmentCubeTexture(), index: 8)
            bindTexture(environment.prefilteredTexture ?? pipelines.placeholderEnvironmentCubeTexture(), index: 9)
            bindTexture(environment.brdfLUTTexture ?? pipelines.placeholderEnvironmentTexture(), index: 10)
            bindTexture(environment.atmosphereTransmittanceLUT ?? pipelines.placeholderEnvironmentTexture(), index: 22)
            bindTexture(environment.atmosphereAerialRadianceLUT ?? pipelines.placeholderVolumeTexture(), index: 27)
            bindTexture(environment.atmosphereAerialTransmittanceLUT ?? pipelines.placeholderVolumeTexture(), index: 28)
            bindTexture(environment.atmosphereMultipleScatteringLUT ?? pipelines.placeholderEnvironmentTexture(), index: 29)
            bindTexture(shadows.pointShadowCubeArray ?? pipelines.placeholderPointShadowCubeArray(), index: 11)
            bindTexture(shadows.spotShadowDepthArray ?? pipelines.placeholderSpotShadowArray(), index: 12)
            bindTexture(shadows.rtShadowMaskTexture ?? pipelines.placeholderRTShadowMaskArray(), index: 23)
            bindTexture(environment.ssgiTexture ?? pipelines.placeholderSSGITexture(), index: 26)
            bindTexture(environment.ssgiDirectionTexture ?? pipelines.placeholderSSGITexture(), index: 36)
            bindTexture(environment.reflectionTexture ?? pipelines.placeholderSSGITexture(), index: 37)
            bindTexture(shadows.skyOcclusion?.texture ?? pipelines.placeholderSceneDepthTexture(), index: 33)
            bindTexture(shadows.skyOcclusion?.ranges ?? pipelines.placeholderSSGITexture(), index: 40)
            bindTexture(roomLightGrid.texture ?? pipelines.placeholderSSGITexture(), index: 41)
            bindTexture(shadows.probeVolume?.irradiance ?? pipelines.placeholderSSGITexture(), index: 34)
            bindTexture(shadows.probeVolume?.depth ?? pipelines.placeholderSSGITexture(), index: 35)
            bindTexture(shadows.lightmap?.texture ?? pipelines.placeholderSSGITexture(), index: 38)
            bindTexture(shadows.lightmap?.lampTexture ?? pipelines.placeholderSSGITexture(), index: 39)
            bindTexture(pipelines.placeholderEnvironmentTexture(), index: 14)
            bindTexture(pipelines.placeholderEnvironmentTexture(), index: 15)
            bindTexture(refractionTexture ?? pipelines.placeholderEnvironmentTexture(), index: 16)
            // LTC (Linearly Transformed Cosines) fit tables for analytic rect area lights. Bound
            // every draw; the shader only samples them for `.area` lights, so scenes without any area
            // light are byte-identical (the placeholder is a harmless 1x1 when the assets are missing).
            if pending.readsFragmentTexture(24) || pending.readsFragmentTexture(25) {
                let ltcTables = pipelines.ltcTables()
                bindTexture(ltcTables?.matrixTexture ?? pipelines.placeholderEnvironmentTexture(), index: 24)
                bindTexture(ltcTables?.magnitudeTexture ?? pipelines.placeholderEnvironmentTexture(), index: 25)
            }

            if pending.readsFragmentBuffer(2), let lightBuffer {
                encoder.setFragmentBuffer(lightBuffer, offset: 0, index: 2)
            }
            if let tileBindings {
                if pending.readsFragmentBuffer(3) {
                    encoder.setFragmentBuffer(tileBindings.headerBuffer, offset: 0, index: 3)
                }
                if pending.readsFragmentBuffer(4) {
                    encoder.setFragmentBuffer(tileBindings.indexBuffer, offset: 0, index: 4)
                }
            }
        }

        // Frame-uniform bytes bind lazily, per stage: the first layer block whose draws read a stage's
        // copy binds it, and the grid invalidates both (it overwrites both slots with its own payloads).
        // The fragment copy is skipped for a block whose fragments never read `FrameUniforms`.
        var frameUniformBytes = MetalForwardDrawEncoder.FrameUniformBytesState()
        func bindFrameUniformBytes(_ usage: RenderPipelineBindingUsage) {
            drawEncoder.bindFrameUniformBytes(&frameUniforms, usage: usage, state: &frameUniformBytes, encoder: encoder)
        }

        let cold = snapshot.visibleItems.cold
        let ranges = layerRanges(for: snapshot.visibleItems.hot)
        let backgroundItems = snapshot.visibleItems.hot[ranges.background]
        let mainItems = snapshot.visibleItems.hot[ranges.main]
        let foregroundItems = snapshot.visibleItems.hot[ranges.foreground]
        let drawsOpaqueLayers = layerMode == .all || layerMode == .opaqueOnly
        let drawsTransparentLayer = layerMode == .all || layerMode == .transparentOnly
        let drawsForegroundLayer = layerMode == .foregroundOnly && options.foregroundLayer.isEnabled
        let drawsReducedLayer = layerMode == .reducedResolutionOnly
        let drawsAdditiveLayer = layerMode == .additiveOnly

        if drawsForegroundLayer {
            // Foreground meshes are camera-attached chrome/props already excluded from world picking
            // and shadows, so the section cut never applies to them: draw with the clip plane zeroed.
            var foregroundFrameUniforms = frameUniforms
            foregroundFrameUniforms.clipPlane = .zero
            // `drawForegroundItemSnapshots` is a no-op on an empty slice, so match its guard: an
            // enabled-but-empty foreground layer must not bind fragment resources nothing reads. The
            // layer draws its opaque items under the opaque mode and its transparent ones under the
            // transparent mode, so the frame resources it needs are the union of both buckets.
            if !foregroundItems.isEmpty {
                let drawEncoder = self.drawEncoder
                let transparentMode: MetalForwardDrawEncoder.ShaderPipelineMode =
                    usesWeightedOIT ? .weightedOIT : .alphaBlend
                var foregroundUsage = drawEncoder.bindingUsage(
                    of: foregroundItems.lazy.filter { !drawEncoder.isRasterTransparent($0) },
                    cold: cold, mode: .opaque, sampleCount: sampleCount,
                    colorFormat: pipelines.colorPixelFormat)
                foregroundUsage.formUnion(drawEncoder.bindingUsage(
                    of: foregroundItems.lazy.filter { drawEncoder.isRasterTransparent($0) },
                    cold: cold, mode: transparentMode, sampleCount: usesWeightedOIT ? 1 : sampleCount,
                    colorFormat: pipelines.colorPixelFormat))
                bindFragmentFrameResources(foregroundUsage)
            }
            drawEncoder.drawForegroundItemSnapshots(
                foregroundItems,
                cold: cold,
                frameUniforms: foregroundFrameUniforms,
                pipeline: opaquePipeline,
                transparentPipeline: transparentPipeline,
                encoder: encoder,
                stats: &stats,
                options: options,
                frameSlot: frameSlot,
                instanceFrame: instanceFrame,
                sampleCount: sampleCount,
                usesWeightedOIT: usesWeightedOIT
            )
            return
        }

        // Section cut: the plane goes into the fragment `clipPlane` slot the base bind above already
        // uploaded. The background layer is excluded from the cut by default, so when a cut is active
        // draw it with a clip-disabled frame uniform, then restore the cut for the main layer below.
        let hasClipPlane = snapshot.clipPlane != nil
        drawEncoder.activeClipPlaneEquation = frameUniforms.clipPlane

        if drawsOpaqueLayers && !backgroundItems.isEmpty {
            // Background meshes are sky/backdrop surfaces. They must contribute color but leave the depth
            // buffer at the clear value so far-plane effects (the light-source visual, atmosphere/sky
            // post, AO depth fallbacks) still see "empty sky"; main-layer geometry drawn afterwards
            // writes real depth and naturally occludes the background.
            let backgroundUsage = drawEncoder.bindingUsage(
                of: backgroundItems, cold: cold, mode: .opaque, sampleCount: sampleCount,
                colorFormat: reducedColorFormat)
            bindFragmentFrameResources(backgroundUsage)
            drawEncoder.encoderState.setDepthStencilState(pipelines.depthAlwaysReadOnlyState, on: encoder)
            drawEncoder.encoderState.setTriangleFillMode(itemFillMode, on: encoder)
            if hasClipPlane {
                drawEncoder.setClipPlane(enabled: false, into: &frameUniforms, state: &frameUniformBytes)
            }
            bindFrameUniformBytes(backgroundUsage)
            drawEncoder.drawRenderItemSnapshots(
                backgroundItems,
                cold: cold,
                encoder: encoder,
                stats: &stats,
                frameSlot: frameSlot,
                instanceFrame: instanceFrame,
                basePipeline: opaquePipeline,
                sampleCount: sampleCount,
                shaderColorFormat: targetColorFormat
            )
            if hasClipPlane {
                // Restore the cut on the CPU copy only; the main layer uploads it for the stages its
                // own draws read.
                drawEncoder.setClipPlane(enabled: true, into: &frameUniforms, state: &frameUniformBytes)
            }
        }

        if drawsOpaqueLayers && drawsViewportGrid {
            // HDR ordering: the grid alpha-blends into the scene color, so it needs the
            // format-matched variant when the pass targets the HDR transient. Without a format
            // override the variant must still match the pass's *sample count*: a debug view under
            // requested TAA renders single-sample into the drawable format, where the native grid
            // pipeline may carry the view's MSAA count (sample-count mismatch assertion — caught
            // by the feature-sweep self-check on its first run).
            let gridPipeline = targetColorFormat.map {
                pipelines.formatMatchedGridPlanePipeline(colorFormat: $0, sampleCount: sampleCount)
            }
                ?? (sampleCount == 1
                    ? (pipelines.singleSampleViewportGridPlanePipeline ?? pipelines.viewportGridPlanePipeline)
                    : pipelines.viewportGridPlanePipeline)
            if drawViewportGridIfNeeded(
                settings: options.viewportGrid,
                frameUniforms: frameUniforms,
                pipeline: gridPipeline,
                depthState: depthAlwaysReadOnlyState,
                encoder: encoder
            ) {
                frameUniformBytes = MetalForwardDrawEncoder.FrameUniformBytesState()
            }
        }

        if !mainItems.isEmpty {
            drawEncoder.encoderState.setTriangleFillMode(itemFillMode, on: encoder)
            drawEncoder.splitMainItemSnapshots(mainItems, cameraPosition: frameUniforms.cameraPositionAndTime,
                                               separateReducedResolution: separateReducedResolution,
                                               separateAdditive: usesWeightedOIT || drawsAdditiveLayer)
            // Each segment binds frame resources/bytes only when its bucket actually draws, and only
            // the slots its draws' pipelines read — state that the next segment would replace
            // unconsumed is a validation warning. Pipelines bind per draw (`drawMesh`), so no segment
            // pre-binds one a shader-material draw would immediately replace.
            if drawsOpaqueLayers && !drawEncoder.opaqueMainItemSnapshots.isEmpty {
                let opaqueUsage = drawEncoder.bindingUsage(
                    of: drawEncoder.opaqueMainItemSnapshots, cold: cold, mode: .opaque,
                    sampleCount: sampleCount, colorFormat: reducedColorFormat)
                bindFragmentFrameResources(opaqueUsage)
                drawEncoder.encoderState.setDepthStencilState(pipelines.depthState, on: encoder)
                if hasClipPlane {
                    // Draw opted-out opaque meshes (they render whole) with the cut disabled, the rest with
                    // the cut on, then fill the exposed cut faces of the clipped meshes with the cap pass.
                    // The block binds the frame bytes per group for what each group reads.
                    drawEncoder.encodeClippedOpaqueMainItems(
                        frameUniforms: &frameUniforms,
                        frameUniformBytes: &frameUniformBytes,
                        cold: cold,
                        pipeline: pipeline,
                        encoder: encoder,
                        stats: &stats,
                        frameSlot: frameSlot,
                        instanceFrame: instanceFrame,
                        sampleCount: sampleCount,
                        hiZCulledObjectIDs: hiZCulledObjectIDs,
                        shaderColorFormat: targetColorFormat
                    )
                } else {
                    bindFrameUniformBytes(opaqueUsage)
                    drawEncoder.drawOpaqueMainItemSnapshots(
                        drawEncoder.opaqueMainItemSnapshots,
                        cold: cold,
                        culledObjectIDs: hiZCulledObjectIDs,
                        encoder: encoder,
                        stats: &stats,
                        frameSlot: frameSlot,
                        instanceFrame: instanceFrame,
                        basePipeline: opaquePipeline,
                        sampleCount: sampleCount,
                        shaderColorFormat: targetColorFormat
                    )
                }
            }

            if drawsTransparentLayer,
               !drawEncoder.transparentMainItemSnapshots.isEmpty,
               let transparentPipeline,
               let depthReadOnlyState {
                let transparentMode: MetalForwardDrawEncoder.ShaderPipelineMode =
                    usesWeightedOIT ? .weightedOIT : .alphaBlend
                let transparentSampleCount = usesWeightedOIT ? 1 : sampleCount
                let transparentUsage = drawEncoder.bindingUsage(
                    of: drawEncoder.transparentMainItemSnapshots, cold: cold, mode: transparentMode,
                    sampleCount: transparentSampleCount, colorFormat: reducedColorFormat)
                bindFragmentFrameResources(transparentUsage)
                drawEncoder.encoderState.setTriangleFillMode(itemFillMode, on: encoder)
                bindFrameUniformBytes(transparentUsage)
                drawEncoder.encoderState.setDepthStencilState(depthReadOnlyState, on: encoder)
                drawEncoder.drawRenderItemSnapshots(
                    drawEncoder.transparentMainItemSnapshots,
                    cold: cold,
                    encoder: encoder,
                    stats: &stats,
                    frameSlot: frameSlot,
                    instanceFrame: instanceFrame,
                    basePipeline: transparentPipeline,
                    shaderPipelineMode: transparentMode,
                    sampleCount: transparentSampleCount,
                    shaderColorFormat: targetColorFormat
                )
            }

            // Additive surfaces under weighted OIT: drawn on their own into the scene colour, each with
            // its alpha-blend pipeline's additive twin, before the OIT composite dims them.
            if drawsAdditiveLayer,
               !drawEncoder.additiveMainItemSnapshots.isEmpty,
               let transparentPipeline,
               let depthReadOnlyState {
                let additiveUsage = drawEncoder.bindingUsage(
                    of: drawEncoder.additiveMainItemSnapshots, cold: cold, mode: .alphaBlend,
                    sampleCount: sampleCount, colorFormat: reducedColorFormat)
                bindFragmentFrameResources(additiveUsage)
                drawEncoder.encoderState.setTriangleFillMode(itemFillMode, on: encoder)
                bindFrameUniformBytes(additiveUsage)
                drawEncoder.encoderState.setDepthStencilState(depthReadOnlyState, on: encoder)
                drawEncoder.drawRenderItemSnapshots(
                    drawEncoder.additiveMainItemSnapshots,
                    cold: cold,
                    encoder: encoder,
                    stats: &stats,
                    frameSlot: frameSlot,
                    instanceFrame: instanceFrame,
                    basePipeline: transparentPipeline,
                    shaderPipelineMode: .alphaBlend,
                    sampleCount: sampleCount,
                    shaderColorFormat: targetColorFormat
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
               !drawEncoder.reducedResolutionMainItemSnapshots.isEmpty,
               let effectiveTransparentPipeline,
               let depthReadOnlyState {
                let reducedUsage = drawEncoder.bindingUsage(
                    of: drawEncoder.reducedResolutionMainItemSnapshots, cold: cold, mode: .reducedCoverage,
                    sampleCount: 1, colorFormat: reducedColorFormat)
                bindFragmentFrameResources(reducedUsage)
                drawEncoder.encoderState.setTriangleFillMode(itemFillMode, on: encoder)
                bindFrameUniformBytes(reducedUsage)
                drawEncoder.encoderState.setDepthStencilState(depthReadOnlyState, on: encoder)
                drawEncoder.drawRenderItemSnapshots(
                    drawEncoder.reducedResolutionMainItemSnapshots,
                    cold: cold,
                    encoder: encoder,
                    stats: &stats,
                    frameSlot: frameSlot,
                    instanceFrame: instanceFrame,
                    basePipeline: effectiveTransparentPipeline,
                    shaderPipelineMode: .reducedCoverage,
                    sampleCount: 1,
                    shaderColorFormat: reducedColorFormat
                )
            }
        }
    }

    // MARK: - Light tiling

    /// - Parameter frameSlot: Frames-in-flight slot whose bounds/header/index buffers the culling
    ///   pass rewrites (see `MetalForwardLightTiling.computeTilesGPU`).
    func computeForwardLightTilesGPU(
        snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        overflowObservation: MetalLightTilingObservation? = nil
    ) -> ForwardLightTileBindings? {
        lightTiling.computeTilesGPU(
            lights: snapshot.lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            overflowObservation: overflowObservation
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
        commandBuffer: MTLCommandBuffer,
        overflowObservation: MetalLightTilingObservation? = nil
    ) -> ForwardLightTileBindings? {
        reducedResolutionLightTiling.computeTilesGPU(
            lights: snapshot.lights,
            viewProjection: viewProjection,
            viewportSize: viewportSize,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer,
            overflowObservation: overflowObservation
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

    /// Start frame-local diagnostics after acquiring exclusive CPU encoding ownership. Does not
    /// touch tile/light buffers, which can still be read by older in-flight GPU commands.
    func resetOverflowDiagnostics() {
        lightTiling.resetOverflowDiagnostics()
        reducedResolutionLightTiling.resetOverflowDiagnostics()
    }

    /// Lights the last CPU tile binning could not fit into their tiles' lists, summed over both grids the
    /// pass can bin into. Read after encoding to publish ``RendererStats/forwardTileLightOverflowCount``;
    /// the GPU tiling path clamps inside its kernel and contributes nothing here.
    var lastTileLightOverflowCount: Int {
        lightTiling.tileLightOverflowCount + reducedResolutionLightTiling.tileLightOverflowCount
    }

    /// Light-ring writes since the last read, across both grids. Read-and-clear (see
    /// `MetalForwardLightTiling.takeLightRingWriteCount`).
    func takeLightRingWriteCount() -> Int {
        lightTiling.takeLightRingWriteCount() + reducedResolutionLightTiling.takeLightRingWriteCount()
    }

    /// Returns the frame's immutable forward light buffer, shared by all shading and volumetric
    /// encoders with equal light values and shadow assignments. Different versions get separate
    /// storage; the first uses the acquired slot's persistent ring allocation.
    func makeVolumetricLightBuffer(
        snapshot: RenderFrameSnapshot,
        shadows: ShadowBindings,
        frameSlot: Int
    ) -> MTLBuffer? {
        var stats = RendererStats()
        return makeVolumetricLightBuffer(snapshot: snapshot, shadows: shadows, frameSlot: frameSlot, stats: &stats)
    }

    /// Publishes writes to the encoding frame's own stats, including its first frame and offscreen
    /// frames. The diagnostic read-and-clear ring counter is not a previous-frame stats source.
    func makeVolumetricLightBuffer(
        snapshot: RenderFrameSnapshot,
        shadows: ShadowBindings,
        frameSlot: Int,
        stats: inout RendererStats
    ) -> MTLBuffer? {
        let key = MetalForwardLightUploadScope.Key(pass: ObjectIdentifier(self), frameSlot: frameSlot,
            lights: snapshot.lights.prefix(MetalRenderer.maxRasterForwardLights),
            pointSlices: shadows.pointShadowSlices, spotSlices: shadows.spotShadowSlices,
            rtLayers: shadows.rtShadowLayers, ltcTablesAvailable: ltcTablesAvailable)
        return shadows.lightUploads.resolve(key: key) { reusesSlotBuffer in
            let gpuLights = key.lights.isEmpty
                ? [GPULight.empty]
                : key.lights.enumerated().map { index, light in
                    gpuLight(from: light,
                        pointShadowSlice: key.pointSlices.indices.contains(index) ? key.pointSlices[index] : -1,
                        spotShadowSlice: key.spotSlices.indices.contains(index) ? key.spotSlices[index] : -1,
                        rtShadowLayer: key.rtLayers.indices.contains(index) ? key.rtLayers[index] : -1)
                }
            let buffer = lightTiling.uploadLights(gpuLights, frameSlot: frameSlot, reusesSlotBuffer: reusesSlotBuffer)
            if buffer != nil { stats.forwardLightRingWriteCount += 1 }
            return buffer
        }
    }

    // MARK: - Viewport grid

    /// - Returns: `true` when the grid actually drew, which must agree with the verdict
    ///   ``viewportGridOverlayWouldDraw(settings:frameUniforms:)`` gave for the same inputs.
    @discardableResult
    func drawViewportGridOverlayIfNeeded(
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms,
        encoder: MTLRenderCommandEncoder
    ) -> Bool {
        drawViewportGridIfNeeded(
            settings: settings,
            frameUniforms: frameUniforms,
            pipeline: pipelines.singleSampleViewportGridPlanePipeline,
            depthState: depthReadOnlyState,
            encoder: encoder
        )
    }

    /// Whether ``drawViewportGridOverlayIfNeeded(settings:frameUniforms:encoder:)`` would encode a
    /// draw, evaluated without an encoder.
    ///
    /// A caller that opens a render encoder solely for the grid overlay asks first: an encoder whose
    /// only intended content does not draw ends with no GPU work, which the Metal debug layer reports
    /// as `endEncoding without encoding GPU work`. Ensures the grid's vertex buffer as a side effect,
    /// exactly as the draw does, so a `true` verdict still holds at draw time.
    func viewportGridOverlayWouldDraw(
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms
    ) -> Bool {
        canDrawViewportGrid(
            settings: settings,
            frameUniforms: frameUniforms,
            pipeline: pipelines.singleSampleViewportGridPlanePipeline
        )
    }

    /// Returns `true` when the grid actually drew — it then overwrote the frame-uniform bytes at
    /// vertex/fragment index 1, so the caller must rebind them before the next layer's draws.
    @discardableResult
    private func drawViewportGridIfNeeded(
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms,
        pipeline: MTLRenderPipelineState?,
        depthState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) -> Bool {
        guard canDrawViewportGrid(settings: settings, frameUniforms: frameUniforms, pipeline: pipeline),
              let settings,
              let pipeline,
              let viewportGridPlaneVertexBuffer else {
            return false
        }

        var frameUniforms = frameUniforms
        var gridUniforms = viewportGridUniforms(for: settings)
        drawEncoder.encoderState.setRenderPipelineState(pipeline, on: encoder)
        drawEncoder.encoderState.setDepthStencilState(depthState, on: encoder)
        drawEncoder.encoderState.setCullMode(.none, on: encoder)
        drawEncoder.encoderState.setTriangleFillMode(.fill, on: encoder)
        drawEncoder.encoderState.setVertexBuffer(viewportGridPlaneVertexBuffer, offset: 0, index: 0, on: encoder)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&gridUniforms, length: MemoryLayout<GPUViewportGridUniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: viewportGridPlaneVertexCount)
        return true
    }

    /// Shared precondition for the grid draw: settings enabled, visible from this camera side, and a
    /// pipeline plus non-empty plane geometry available. Ensures the plane vertex buffer as a side
    /// effect so the verdict is not invalidated by the buffer being built later.
    private func canDrawViewportGrid(
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms,
        pipeline: MTLRenderPipelineState?
    ) -> Bool {
        guard let settings, settings.isEnabled else { return false }
        if settings.visibility == .topSideOnly, frameUniforms.cameraPositionAndTime.y < settings.elevation {
            return false
        }
        ensureViewportGridPlaneVertexBuffer(for: settings)
        return pipeline != nil && viewportGridPlaneVertexBuffer != nil && viewportGridPlaneVertexCount > 0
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
        let depth = settings.depthExtent ?? settings.extent
        let y = settings.elevation
        return [
            GPUViewportGridPlaneVertex(position: SIMD3<Float>(-extent, y, -depth)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>( extent, y, -depth)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>(-extent, y,  depth)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>( extent, y, -depth)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>( extent, y,  depth)),
            GPUViewportGridPlaneVertex(position: SIMD3<Float>(-extent, y,  depth))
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

    // MARK: - Uniform helpers

    func environmentLightingUniforms(from environment: SceneEnvironment) -> (diffuse: SIMD4<Float>, specular: SIMD4<Float>) {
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

    private func gpuLight(from light: RenderLight, pointShadowSlice: Int, spotShadowSlice: Int, rtShadowLayer: Int = -1) -> GPULight {
        let type: Float
        switch light.type {
        case .directional:
            type = 1.0
        case .spot:
            type = 2.0
        case .area:
            type = 3.0
        default:
            type = 0.0
        }

        let outer = max(light.outerConeAngle, 0.0001)
        let cosOuter = cos(outer)
        let cosInner = cos(max(min(light.innerConeAngle, outer), 0))

        // Rect area data (type 3), and a point light's shade; zero otherwise.
        // If the baked LTC tables failed to load, submit the area light with zero intensity: the
        // shader's area branch then exits before touching the (placeholder) LUTs, and index
        // alignment with the per-light shadow-slice arrays is preserved.
        var areaTangentAndHalfWidth = SIMD4<Float>.zero
        var areaData = SIMD4<Float>.zero
        var intensity = light.intensity
        if light.type == .area {
            areaTangentAndHalfWidth = SIMD4<Float>(
                light.areaTangent.x, light.areaTangent.y, light.areaTangent.z,
                max(light.areaWidth * 0.5, 0.0001)
            )
            areaData = SIMD4<Float>(max(light.areaHeight * 0.5, 0.0001), light.isTwoSided ? 1 : 0, 0, 0)
            if !ltcTablesAvailable {
                intensity = 0
            }
        }
        var shadeTransmittance = SIMD3<Float>.zero
        if light.type == .point {
            // The shade's profile (`point_light_shade`): a zero edge half-width is the shader's "no shade".
            if let shade = light.shade {
                let axis = light.shadeAxis.normalized()
                areaTangentAndHalfWidth = SIMD4<Float>(axis.x, axis.y, axis.z, max(shade.edgeSoftness, 0.0001))
                areaData.x = shade.bottomOpeningAngle
                areaData.y = shade.topOpeningAngle
                shadeTransmittance = SIMD3<Float>(shade.transmittance.x, shade.transmittance.y,
                                                  shade.transmittance.z)
            }
        }

        return GPULight(
            positionAndType: SIMD4<Float>(light.position.x, light.position.y, light.position.z, type),
            directionAndRange: SIMD4<Float>(light.direction.x, light.direction.y, light.direction.z, max(light.range, 0.001)),
            colorAndIntensity: SIMD4<Float>(light.color.x, light.color.y, light.color.z, intensity),
            shadowData: SIMD4<Float>(Float(pointShadowSlice), Float(spotShadowSlice), cosInner, cosOuter),
            volumetricData: SIMD4<Float>(
                light.participatesInVolumetrics ? 1 : 0,
                light.volumetricMultiplier,
                light.distanceFalloff.shaderValue,
                light.lightingChannels.shaderValue
            ),
            rtShadowData: SIMD4<Float>(Float(rtShadowLayer), shadeTransmittance.x, shadeTransmittance.y,
                                       shadeTransmittance.z),
            areaTangentAndHalfWidth: areaTangentAndHalfWidth,
            areaData: areaData
        )
    }

    /// Whether the baked LTC area-light fit tables are available on this device (loaded lazily,
    /// cached by the pipeline store). When `false`, `.area` lights are submitted dark so the
    /// forward shader never samples the placeholder LUT bindings.
    private var ltcTablesAvailable: Bool { pipelines.ltcTables() != nil }
}
