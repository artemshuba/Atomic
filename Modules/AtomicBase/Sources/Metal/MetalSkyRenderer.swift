import Metal
import simd

/// Draws the procedural / cubemap sky background for the forward pass (extracted from
/// `MetalForwardRenderPass`). Stateless beyond the shared pipeline store:
/// the sky pipeline, depth state, and placeholder textures all live in `MetalForwardPipelineStore`.
///
/// `@unchecked Sendable` under the same discipline as `MetalForwardRenderPass`: draws happen on the
/// frame encoding path (main thread or render worker, never both concurrently for one frame).
final class MetalSkyRenderer: @unchecked Sendable {
    private let pipelines: MetalForwardPipelineStore

    init(pipelines: MetalForwardPipelineStore) {
        self.pipelines = pipelines
    }

    /// Draws the procedural gradient sky as a fullscreen triangle at the start of the forward
    /// pass. Depth writes are off, so scene geometry drawn after it overwrites sky pixels.
    /// `targetColorFormat` binds the format-matched skybox variant when the pass targets the HDR
    /// scene color (HDR ordering); `nil` keeps the instance pipeline unchanged. `sampleCount`
    /// matches that variant to a multisampled attachment (HDR ordering under MSAA); it is ignored
    /// without a `targetColorFormat`, where the instance pipeline already carries the pass's count.
    func drawSkyIfNeeded(
        sceneEnvironment: SceneEnvironment,
        environment: MetalForwardRenderPass.EnvironmentBindings,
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
        let resolvedPipeline = targetColorFormat.map {
            pipelines.formatMatchedSkyboxPipeline(colorFormat: $0, sampleCount: sampleCount)
        } ?? pipelines.skyboxPipeline
        guard let skyboxPipeline = resolvedPipeline,
              let depthAlwaysReadOnlyState = pipelines.depthAlwaysReadOnlyState else {
            return
        }

        let zenith = sky.colorEncoding.decodeToLinear(sky.zenithColor)
        let horizon = sky.colorEncoding.decodeToLinear(sky.horizonColor)
        let ground = sky.colorEncoding.decodeToLinear(sky.groundColor)
        let authoredSun = sky.colorEncoding.decodeToLinear(sky.sunColor)
        let directionalSun = lights.first(where: { $0.type == .directional })
        let sun = atmosphere.isEnabled ? (directionalSun?.color ?? authoredSun) : authoredSun
        let sunIntensity = atmosphere.isEnabled ? (directionalSun?.intensity ?? sky.sunIntensity) : sky.sunIntensity
        let sunDir = atmosphere.isEnabled
            ? directionalSun.map { (-$0.direction).normalized() } ?? sky.sunDirection.normalized()
            : sky.sunDirection.normalized()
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
            sunColor: SIMD4<Float>(sun.x, sun.y, sun.z, sunIntensity),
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
                0),
            atmosphereOzone: SIMD4<Float>(
                atmosphere.profile.ozoneAbsorption.x,
                atmosphere.profile.ozoneAbsorption.y,
                atmosphere.profile.ozoneAbsorption.z,
                atmosphere.profile.topRadius - atmosphere.profile.bottomRadius)
        )

        encoder.setRenderPipelineState(skyboxPipeline)
        encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setFragmentBytes(&frame, length: MemoryLayout<GPUFrameUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUSkyUniforms>.stride, index: 1)
        encoder.setFragmentTexture(
            environment.equirectTexture ?? pipelines.placeholderEnvironmentTexture(),
            index: 0
        )
        encoder.setFragmentTexture(
            environment.environmentCubeTexture ?? pipelines.placeholderEnvironmentCubeTexture(),
            index: 1
        )
        encoder.setFragmentTexture(
            atmosphereTransmittanceLUT ?? pipelines.placeholderEnvironmentTexture(),
            index: 2
        )
        encoder.setFragmentTexture(
            environment.atmosphereSkyViewLUT ?? pipelines.placeholderEnvironmentTexture(),
            index: 3
        )
        encoder.setFragmentTexture(
            environment.atmosphereMultipleScatteringLUT ?? pipelines.placeholderEnvironmentTexture(),
            index: 4
        )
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
}
