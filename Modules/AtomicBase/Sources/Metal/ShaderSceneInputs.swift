import Metal
import simd

// atomic-feature: materials.shader_scene_inputs

/// The sky a frame shows, packed for shader materials that reflect it (the `sky*` fields of
/// `FrameUniforms`). It follows the sky pass: a procedural sky's
/// gradient and sun (the directional light's when the atmosphere drives the sky), a solid background
/// as a flat gradient, an environment cubemap as kind 2 with the prefiltered cube in `texture(9)`.
struct ShaderSkyUniforms: Equatable {
    var zenith: SIMD4<Float> = .zero
    var horizon: SIMD4<Float> = .zero
    var ground: SIMD4<Float> = .zero
    var sunDirection: SIMD4<Float> = .zero
    var sunColor: SIMD4<Float> = .zero

    static let none = ShaderSkyUniforms()

    enum Kind: Float {
        case none = 0
        case gradient = 1
        case environmentCube = 2
    }

    init() {}

    init(background: SceneBackground, hasEnvironmentCube: Bool, environmentIntensity: Float,
         maxSpecularMip: Float, lights: [RenderLight], atmosphere: RendererAtmosphereSettings) {
        switch background {
        case .rendererDefault:
            self = .none
        case .color(let color, let encoding):
            let linear = encoding.decodeToLinear(color)
            let flat = SIMD4<Float>(linear.x, linear.y, linear.z, 0)
            zenith = SIMD4<Float>(linear.x, linear.y, linear.z, Kind.gradient.rawValue)
            horizon = flat
            ground = flat
        case .cubemap:
            guard hasEnvironmentCube else {
                self = .none
                return
            }
            zenith = SIMD4<Float>(0, 0, 0, Kind.environmentCube.rawValue)
            horizon = SIMD4<Float>(0, 0, 0, environmentIntensity)
            ground = SIMD4<Float>(0, 0, 0, maxSpecularMip)
        case .proceduralSky(let sky):
            let zenithColor = sky.colorEncoding.decodeToLinear(sky.zenithColor)
            let horizonColor = sky.colorEncoding.decodeToLinear(sky.horizonColor)
            let groundColor = sky.colorEncoding.decodeToLinear(sky.groundColor)
            // The sun as `MetalSkyRenderer` draws it.
            let authoredSun = sky.colorEncoding.decodeToLinear(sky.sunColor)
            let directional = lights.first(where: { $0.type == .directional })
            let sun = atmosphere.isEnabled ? (directional?.color ?? authoredSun) : authoredSun
            let sunIntensity = atmosphere.isEnabled ? (directional?.intensity ?? sky.sunIntensity) : sky.sunIntensity
            let sunDirection = atmosphere.isEnabled
                ? directional.map { (-$0.direction).normalized() } ?? sky.sunDirection.normalized()
                : sky.sunDirection.normalized()
            zenith = SIMD4<Float>(zenithColor.x, zenithColor.y, zenithColor.z, Kind.gradient.rawValue)
            horizon = SIMD4<Float>(horizonColor.x, horizonColor.y, horizonColor.z, 0)
            ground = SIMD4<Float>(groundColor.x, groundColor.y, groundColor.z, 0)
            self.sunDirection = SIMD4<Float>(sunDirection.x, sunDirection.y, sunDirection.z, sky.sunGlowExponent)
            sunColor = SIMD4<Float>(sun.x, sun.y, sun.z, sunIntensity)
        }
    }
}

extension GPUFrameUniforms {
    /// Writes the frame's sky for shader materials.
    mutating func setSky(_ sky: ShaderSkyUniforms) {
        skyZenith = sky.zenith
        skyHorizon = sky.horizon
        skyGround = sky.ground
        skySunDirection = sky.sunDirection
        skySunColor = sky.sunColor
    }

    /// Writes what the pass gives shader materials: its target size, and whether the scene colour
    /// (`texture(16)`) and the opaque depth (`texture(32)`) behind the draw are real.
    mutating func setSceneInputs(viewportSize size: CGSize, hasSceneColor: Bool, hasSceneDepth: Bool) {
        let width = Float(max(size.width, 1)), height = Float(max(size.height, 1))
        viewportSize = SIMD4<Float>(width, height, 1 / width, 1 / height)
        sceneInputs = SIMD4<Float>(hasSceneColor ? 1 : 0, hasSceneDepth ? 1 : 0, 0, 0)
    }
}
