import Metal
import XCTest
@testable import AtomicBase

/// Procedural PBR surface shaders (ENGINE_CONTRACTS.md → "Procedural PBR Surface Shaders", slices B/C):
/// a host `ShaderMaterial` fragment fills an `AtomicSurface` and returns `atomic_shade_surface(...)`, so the
/// engine applies its standard forward PBR lighting instead of a host-authored final color. These tests
/// build a host library from the public `AtomicShaderMaterial.h` — exactly how a consuming app ships one.
@MainActor
final class ShaderMaterialSurfaceShaderTests: XCTestCase {
    private var metalDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
    }

    /// `AtomicSurfaceShader.h` `#include`s `AtomicShaderMaterial.h` and the shared lighting composition
    /// `AtomicForwardShading.h`. Compiling from a source string (`makeLibrary(source:)`) has no include search
    /// path, so we inline both includes here — a build-time host compiling a `.metal` file resolves them from
    /// the include path instead.
    private func surfaceShaderSource(fragmentBody: String) throws -> String {
        func read(_ name: String) throws -> String {
            try String(contentsOf: metalDirectory.appendingPathComponent(name), encoding: .utf8)
        }
        var source = try read("AtomicSurfaceShader.h")
        source = source.replacingOccurrences(of: "#include \"AtomicShaderMaterial.h\"", with: try read("AtomicShaderMaterial.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicForwardShading.h\"", with: try read("AtomicForwardShading.h"))
        // Both of the above pull in the shared aerial-perspective header; inline it too (the include guard
        // makes the second textual inclusion a no-op).
        source = source.replacingOccurrences(of: "#include \"AtomicAerialPerspective.h\"", with: try read("AtomicAerialPerspective.h"))
        return source + "\n" + fragmentBody
    }

    /// A host surface-shader fragment: fills `AtomicSurface` from its params and returns `atomic_shade_surface`,
    /// declaring the full lighting binding set the engine binds for a forward draw.
    private static let surfaceFragment = """
    fragment float4 f_surface_test(ShaderMaterialVertex in [[stage_in]],
        constant ShaderMaterialParameters& params [[buffer(5)]],
        constant MaterialUniforms& material [[buffer(0)]],
        constant FrameUniforms& frame [[buffer(1)]],
        constant SceneLight* lights [[buffer(2)]],
        constant uint4* lightTileHeaders [[buffer(3)]],
        constant uint* lightTileIndices [[buffer(4)]],
        texture2d<float> specularTexture [[texture(1)]],
        depth2d_array<float> shadowTexture [[texture(3)]],
        texturecube<float> irradianceTexture [[texture(8)]],
        texturecube<float> prefilteredTexture [[texture(9)]],
        texture2d<float> brdfLUT [[texture(10)]],
        texturecube_array<float> pointShadowTexture [[texture(11)]],
        depth2d_array<float> spotShadowTexture [[texture(12)]],
        texture2d<float> refractiveSceneTexture [[texture(16)]],
        texture2d<float> atmosphereTransmittanceLUT [[texture(22)]],
        texture2d_array<float> rtShadowMask [[texture(23)]],
        texture3d<float> atmosphereAerialRadianceLUT [[texture(27)]],
        texture3d<float> atmosphereAerialTransmittanceLUT [[texture(28)]],
        sampler textureSampler [[sampler(0)]],
        sampler shadowSampler [[sampler(1)]]) {
        AtomicSurface s;
        s.baseColor = params.vector0.rgb;
        s.opacity = 1.0;
        s.normal = in.normal;
        s.roughness = clamp(params.vector1.x, 0.04, 1.0);
        s.metallic = saturate(params.vector1.y);
        s.specular = 1.0;
        s.clearcoat = 0.0;
        s.clearcoatRoughness = 0.1;
        s.ambientOcclusion = 1.0;
        s.emission = float3(0.0);
        return atomic_shade_surface(s, in, specularTexture, shadowTexture, irradianceTexture,
            prefilteredTexture, brdfLUT, pointShadowTexture, spotShadowTexture, refractiveSceneTexture,
            atmosphereTransmittanceLUT, atmosphereAerialRadianceLUT,
            atmosphereAerialTransmittanceLUT, rtShadowMask,
            textureSampler, shadowSampler, material, frame, lights,
            lightTileHeaders, lightTileIndices);
    }
    """

    func testSurfaceShaderFragmentCompilesAndRegisters() throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.surfaceFragment)
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        XCTAssertNoThrow(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.surface.ok",
            fragmentFunctionName: "f_surface_test",
            library: library)),
            "a surface-shader fragment that fills AtomicSurface and calls atomic_shade_surface must register")
    }

    /// The core promise: a registered surface-shader fragment is lit by the engine's forward PBR
    /// path — it responds to the key light (bright toward it, dark away from it) and matches a `BasicMaterial`
    /// with the same channels — rather than returning a flat host-authored color. A side directional light
    /// splits the sphere into a lit (+X) and a shadowed (-X) half; a flat fragment would render both halves
    /// equally, so `lit > dark` is exactly the "not a final-color fragment" assertion.
    func testSurfaceShaderIsLitByTheEngineLikeABasicMaterial() async throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.surfaceFragment)
        let library = try await renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.surface.lit",
            fragmentFunctionName: "f_surface_test",
            library: library))

        let albedo = Vector3(0.6, 0.6, 0.6)
        let roughness: Float = 0.5

        func renderSphere(_ material: any Material) async throws -> RenderedImage {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
            // Side light travelling toward -X lights the +X (right) hemisphere the camera sees.
            scene.addLight(type: .directional, intensity: 1, rotation: Vector3(0, .pi / 2, 0))
            scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 1), material: material)
            let __pt77 = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            return try XCTUnwrap(__pt77)
        }

        // Half-image brightness sums (background is black, sphere centred).
        func halfBrightness(_ image: RenderedImage) -> (left: Int, right: Int, total: Int) {
            var left = 0, right = 0
            for y in 0..<image.height {
                for x in 0..<image.width {
                    let i = (y * image.width + x) * 4
                    let b = Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
                    if x < image.width / 2 { left += b } else { right += b }
                }
            }
            return (left, right, left + right)
        }

        let surfaceMaterial = ShaderMaterial(
            shaderID: "atomic.test.surface.lit",
            parameters: ShaderMaterialParameters([
                SIMD4<Float>(albedo.x, albedo.y, albedo.z, 1),
                SIMD4<Float>(roughness, 0, 0, 0)
            ]),
            fallbackSurface: SurfaceProperties(baseColor: albedo, roughness: roughness),
            rasterBlendMode: .opaque)

        let surface = halfBrightness(try await renderSphere(surfaceMaterial))
        // Key-light response: the lit (+X) half must clearly outshine the shadowed (-X) half. A flat
        // final-color fragment (no engine lighting) would make these equal.
        XCTAssertGreaterThan(surface.right, surface.left * 2,
            "surface shader must brighten toward the key light (engine lighting, not a flat color)")

        // Parity: lit like a BasicMaterial with the same channels (linear albedo, matched roughness/specular).
        let basic = BasicMaterial(color: albedo, colorEncoding: .linear,
                                  specularStrength: 1.0, roughness: roughness, metallic: 0)
        let reference = halfBrightness(try await renderSphere(basic))
        XCTAssertGreaterThan(reference.total, 0, "reference BasicMaterial must render")
        let ratio = Double(surface.total) / Double(reference.total)
        XCTAssertEqual(ratio, 1.0, accuracy: 0.25,
            "surface shader must be lit within 25% of the equivalent BasicMaterial, not diverge")
    }

    /// Append-only channel contract for the public `AtomicSurface`. Guards against silent reordering/removal
    /// that would break host surface shaders pinned to this header.
    func testAtomicSurfaceExposesExpectedChannels() throws {
        let header = try String(contentsOf: metalDirectory.appendingPathComponent("AtomicSurfaceShader.h"), encoding: .utf8)
        XCTAssertTrue(header.contains("struct AtomicSurface"))
        for channel in ["float3 baseColor;", "float opacity;", "float3 normal;", "float roughness;",
                        "float metallic;", "float specular;", "float clearcoat;", "float clearcoatRoughness;",
                        "float ambientOcclusion;", "float3 emission;"] {
            XCTAssertTrue(header.contains(channel), "AtomicSurface must declare \(channel)")
        }
        XCTAssertTrue(header.contains("float4 atomic_shade_surface("),
                      "the engine lighting entry point must be public")
    }
}
