import Metal
import XCTest
@testable import AtomicBase

/// Aerial perspective on transparent / custom-fragment draws. A translucent
/// `ShaderMaterial` layer above an atmosphere-bearing surface must pick up the same limb hue-shift /
/// extinction as an opaque surface at the same depth — instead of reading as a crisp decal pasted on
/// the atmosphere-tinted planet. The engine half is bound for every transparent draw (transmittance LUT
/// at `texture(22)`, the atmosphere block in the frame buffer at `buffer(1)`); a host fragment applies it
/// by calling the public `atomic_aerial_perspective` helper. When the atmosphere is disabled the helper is
/// a no-op, so the composite is byte-identical to not calling it.
///
/// These tests build a host library from the public `AtomicShaderMaterial.h` — exactly how a consuming
/// app ships one — and drive the offscreen raster path.
@MainActor
final class ShaderMaterialAerialPerspectiveTests: XCTestCase {
    /// Compiling from a source string has no include search path, so inline the ABI header (and its shared
    /// aerial-perspective include) the same way a build-time host would resolve them from the include path.
    private func shaderMaterialSource(fragmentBody: String) throws -> String {
        try ShaderMaterialABISource.header() + "\n" + fragmentBody
    }

    /// A host *final-color* transparent fragment: outputs a fixed white layer, then applies aerial
    /// perspective (extinction + in-scatter) via the public helper before returning. It declares only the
    /// bindings the ABI documents for a custom fragment — `ShaderMaterialFrame` at buffer(1), the scene
    /// lights at buffer(2), and the transmittance LUT at texture(22).
    private static let shellFragment = """
    fragment float4 f_aerial_shell_test(ShaderMaterialVertex in [[stage_in]],
        constant ShaderMaterialParameters& params [[buffer(5)]],
        constant ShaderMaterialFrame& frame [[buffer(1)]],
        constant SceneLight* lights [[buffer(2)]],
        texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
        sampler textureSampler [[sampler(0)]]) {
        (void)textureSampler;
        float4 color = params.vector0;                // rgb = layer color, w = layer alpha
        float3 sunDir; float3 sunRadiance;
        atomic_primary_directional_light(lights, uint(frame.ambientColorAndLightCount.w), sunDir, sunRadiance);
        float3 camPos = frame.cameraPositionAndTime.xyz;
        float3 transmittance;
        float3 inscatter = atomic_aerial_perspective(camPos, in.worldPos, frame,
                                                     sunDir, sunRadiance, atmosphereTransmittanceLUT,
                                                     transmittance);
        color.rgb = color.rgb * transmittance + inscatter;
        return color;
    }
    """

    private func profile() -> AtmosphereProfile {
        AtmosphereProfile(
            planetCenter: Vector3(0, -3, 0),
            bottomRadius: 2.5,
            topRadius: 4.0,
            rayleighScattering: Vector3(0.3, 0.7, 1.6),
            rayleighScaleHeight: 0.6,
            mieScattering: 0.1,
            mieAbsorption: 0.02,
            mieScaleHeight: 0.3,
            mieAnisotropy: 0.7,
            intensity: 1)
    }

    /// A white shell above the planet ground, positioned so the space camera's view ray crosses the
    /// atmosphere shell to reach it (mirrors the opaque aerial-perspective fixture).
    private func shellScene(shellMaterial: any Material) -> (scene: Scene, camera: Node) {
        let sky = ProceduralSky(
            zenithColor: Vector3(0, 0, 0), horizonColor: Vector3(0, 0, 0), groundColor: Vector3(0, 0, 0),
            colorEncoding: .linear, sunDirection: Vector3(0, 1, 0.4),
            sunColor: Vector3(1, 1, 1), sunIntensity: 6)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(sky)))
        scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 1, 1), intensity: 4,
                       rotation: Vector3(-1.2, 0, 0))
        scene.addMesh(name: "Shell", mesh: Primitives.cube(), material: shellMaterial, position: .zero)
        let camera = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45)
        return (scene, camera)
    }

    private func registerShell(_ renderer: MetalRenderer, shaderID: String) throws {
        let source = try shaderMaterialSource(fragmentBody: Self.shellFragment)
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: shaderID, fragmentFunctionName: "f_aerial_shell_test", library: library))
    }

    private func whiteShell(shaderID: String) -> ShaderMaterial {
        ShaderMaterial(
            shaderID: shaderID,
            parameters: ShaderMaterialParameters([SIMD4<Float>(1, 1, 1, 0.85)]),
            fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 1, 1), transmission: 1),
            rasterBlendMode: .alphaBlend)
    }

    /// Sum of a channel over all rendered pixels the shell covers (background is black).
    private func channelSums(_ image: RenderedImage) -> (r: Int, g: Int, b: Int) {
        var r = 0, g = 0, b = 0
        for i in 0..<(image.width * image.height) {
            let j = i * 4
            r += Int(image.rgba8Pixels[j])
            g += Int(image.rgba8Pixels[j + 1])
            b += Int(image.rgba8Pixels[j + 2])
        }
        return (r, g, b)
    }

    /// Acceptance criterion: a white translucent shell at the limb over an atmosphere-enabled planet must
    /// shift toward the same tint as an opaque white surface at the same depth. The atmosphere's Rayleigh
    /// in-scatter is blue-dominant, so "same tint direction" is: enabling the atmosphere pushes the shell's
    /// blue channel up relative to red, matching the direction the opaque surface shifts. A shell that
    /// ignored the helper would stay neutral white (a decal) and fail this.
    func testTranslucentShellPicksUpAerialPerspectiveLikeOpaqueSurface() async throws {
        let renderer = try MetalRenderer()
        try registerShell(renderer, shaderID: "atomic.test.aerial.shell")
        let size = CGSize(width: 64, height: 64)

        // --- Translucent shell: atmosphere off vs on ---
        let shellOff = shellScene(shellMaterial: whiteShell(shaderID: "atomic.test.aerial.shell"))
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: profile())
        let __pt71 = await renderer.renderImage(
            scene: shellOff.scene, camera: shellOff.camera, size: size, supersampleFactor: 1)
        let shellOffImage = try XCTUnwrap(__pt71)

        let shellOn = shellScene(shellMaterial: whiteShell(shaderID: "atomic.test.aerial.shell"))
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: profile())
        let __pt72 = await renderer.renderImage(
            scene: shellOn.scene, camera: shellOn.camera, size: size, supersampleFactor: 1)
        let shellOnImage = try XCTUnwrap(__pt72)

        XCTAssertNotEqual(shellOffImage.rgba8Pixels, shellOnImage.rgba8Pixels,
                          "aerial perspective must change the translucent shell the view ray reaches through the shell")

        // --- Opaque white surface: atmosphere off vs on (reference tint direction) ---
        let opaqueMaterial = { BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear) }
        let opaqueOff = shellScene(shellMaterial: opaqueMaterial())
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: profile())
        let __pt73 = await renderer.renderImage(
            scene: opaqueOff.scene, camera: opaqueOff.camera, size: size, supersampleFactor: 1)
        let opaqueOffImage = try XCTUnwrap(__pt73)
        let opaqueOn = shellScene(shellMaterial: opaqueMaterial())
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: profile())
        let __pt74 = await renderer.renderImage(
            scene: opaqueOn.scene, camera: opaqueOn.camera, size: size, supersampleFactor: 1)
        let opaqueOnImage = try XCTUnwrap(__pt74)

        // Tint shift = change in (blue - red) balance when the atmosphere is enabled. Blue-dominant
        // Rayleigh in-scatter makes this positive for the atmosphere-tinted surface.
        func blueMinusRedShift(_ off: RenderedImage, _ on: RenderedImage) -> Int {
            let a = channelSums(off), b = channelSums(on)
            return (b.b - b.r) - (a.b - a.r)
        }
        let opaqueShift = blueMinusRedShift(opaqueOffImage, opaqueOnImage)
        let shellShift = blueMinusRedShift(shellOffImage, shellOnImage)

        XCTAssertGreaterThan(opaqueShift, 0,
                             "opaque reference must gain blue-dominant aerial-perspective tint (sanity)")
        XCTAssertGreaterThan(shellShift, 0,
                             "translucent shell must shift toward the same blue-dominant atmosphere tint as the opaque surface")
    }

    /// Default-off guarantee: with the atmosphere disabled the helper returns zero in-scatter and
    /// transmittance 1, so a shell that calls it composites byte-identically to a fresh renderer that never
    /// configured an atmosphere at all.
    func testDisabledAtmosphereShellCompositeIsByteIdentical() async throws {
        let size = CGSize(width: 48, height: 48)

        let plain = try MetalRenderer()
        try registerShell(plain, shaderID: "atomic.test.aerial.shell.plain")
        let plainScene = shellScene(shellMaterial: whiteShell(shaderID: "atomic.test.aerial.shell.plain"))
        let __pt75 = await plain.renderImage(
            scene: plainScene.scene, camera: plainScene.camera, size: size, supersampleFactor: 1)
        let plainImage = try XCTUnwrap(__pt75)

        let configured = try MetalRenderer()
        try registerShell(configured, shaderID: "atomic.test.aerial.shell.disabled")
        configured.atmosphere = RendererAtmosphereSettings(isEnabled: false, profile: profile())
        let disabledScene = shellScene(shellMaterial: whiteShell(shaderID: "atomic.test.aerial.shell.disabled"))
        let __pt76 = await configured.renderImage(
            scene: disabledScene.scene, camera: disabledScene.camera, size: size, supersampleFactor: 1)
        let disabledImage = try XCTUnwrap(__pt76)

        XCTAssertEqual(plainImage.rgba8Pixels, disabledImage.rgba8Pixels,
                       "a disabled atmosphere must leave the translucent shell composite byte-identical")
    }
}
