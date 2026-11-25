import CoreGraphics
import XCTest
@testable import AtomicBase

/// Reflections that replace the environment in the specular lobes
/// (`RendererScreenSpaceReflectionSettings.replacesEnvironment`): a glowing red cube stands on a floor, and
/// the picture of the floor before it says what the floor reflects.
@MainActor
final class ReflectionInjectionTests: XCTestCase {
    private static let size = CGSize(width: 160, height: 120)
    /// Frames enough for the last one's color to carry the reflection.
    private static let frames = 12

    private func settings(isEnabled: Bool) -> RendererScreenSpaceReflectionSettings {
        RendererScreenSpaceReflectionSettings(
            isEnabled: isEnabled, intensity: 1, maxRayDistance: 12, thickness: 0.5, maxRoughness: 0.3,
            replacesEnvironment: true)
    }

    /// The scene with `floor` under the cube, seen from a little above the floor.
    private func render(floor: any Material, reflections: RendererScreenSpaceReflectionSettings,
                        antiAliasing: RendererAntiAliasingSettings = .init(mode: .temporal),
                        wall: (any Material)? = nil, hostShader: String? = nil) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.renderMode = .realtime
        renderer.antiAliasing = antiAliasing
        renderer.screenSpaceReflection = reflections
        if let hostShader { try registerLacquer(hostShader, on: renderer) }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.1, 0.1, 0.1), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.1, 0.1, 0.1))))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 20, depth: 20), material: floor)
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1.6),
                      material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false),
                      position: Vector3(0, 0.85, -2))
        if let wall {
            scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 1), material: wall,
                          position: Vector3(0, 2, -6), scale: Vector3(12, 4, 0.2))
        }
        let camera = scene.addCamera(position: Vector3(0, 1.4, 4), lookAt: Vector3(0, 0.4, -2), fov: 50)
        let image = await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: Self.size,
                                                          frames: Self.frames)
        return try XCTUnwrap(image)
    }

    /// The mean red over green of the floor just before the cube, where its mirror image lies.
    private func redness(_ image: RenderedImage) -> Int {
        var sum = 0, count = 0
        for y in (image.height * 62 / 100)..<(image.height * 74 / 100) {
            for x in (image.width * 45 / 100)..<(image.width * 55 / 100) {
                let i = (y * image.width + x) * 4
                sum += Int(image.rgba8Pixels[i]) - Int(image.rgba8Pixels[i + 1])
                count += 1
            }
        }
        return sum / max(count, 1)
    }

    private func matte(clearcoat: Float) -> BasicMaterial {
        BasicMaterial(color: Vector3(0.3, 0.3, 0.3), roughness: 0.9, clearcoat: clearcoat, clearcoatRoughness: 0.05)
    }

    func testALacqueredFloorMirrorsWhatStandsOnIt() async throws {
        let without = try await render(floor: matte(clearcoat: 1), reflections: settings(isEnabled: false))
        let with = try await render(floor: matte(clearcoat: 1), reflections: settings(isEnabled: true))

        XCTAssertGreaterThan(redness(with), redness(without) + 8, "the coat mirrors the cube")
    }

    /// Nothing smooth in the scene: the passes are left out, and the picture is the one without them.
    func testAFloorWithNoGlossIsUnchanged() async throws {
        let without = try await render(floor: matte(clearcoat: 0), reflections: settings(isEnabled: false))
        let with = try await render(floor: matte(clearcoat: 0), reflections: settings(isEnabled: true))

        XCTAssertEqual(with.rgba8Pixels, without.rgba8Pixels)
    }

    /// They replace the environment in the lobe, not add to the picture: where the floor mirrors something
    /// as dark as black, it gets darker.
    func testReflectionsReplaceTheEnvironment() async throws {
        let black = BasicMaterial(color: Vector3(0, 0, 0), specularStrength: 0, roughness: 1)
        let mirror = BasicMaterial(color: Vector3(0.02, 0.02, 0.02), roughness: 0.05, metallic: 1)
        let without = try await render(floor: mirror, reflections: settings(isEnabled: false), wall: black)
        let with = try await render(floor: mirror, reflections: settings(isEnabled: true), wall: black)

        func blue(_ image: RenderedImage) -> Int {
            let y = image.height * 66 / 100
            return (2..<(image.width / 5)).reduce(0) { $0 + Int(image.rgba8Pixels[(y * image.width + $1) * 4 + 2]) }
        }
        XCTAssertLessThanOrEqual(blue(with), blue(without), "no light is added")
    }

    /// Without temporal anti-aliasing there is no resolved frame to reflect: nothing is drawn or broken.
    func testNeedsTemporalAntiAliasing() async throws {
        let msaa = RendererAntiAliasingSettings(mode: .msaa(4))
        let without = try await render(floor: matte(clearcoat: 1), reflections: settings(isEnabled: false), antiAliasing: msaa)
        let with = try await render(floor: matte(clearcoat: 1), reflections: settings(isEnabled: true), antiAliasing: msaa)

        XCTAssertEqual(with.rgba8Pixels, without.rgba8Pixels)
    }

    /// The prepass draws a host shader material with the prepass's own pipeline, known by its fallback
    /// surface: the host's fragment would write its colour over the floor's normal, and the rays with it.
    func testAHostShadedLacquerReflectsByItsFallback() async throws {
        let shaderID = "test.reflection.lacquer"
        let floor = ShaderMaterial(shaderID: shaderID)
        floor.fallbackSurface.clearcoat = 1
        floor.fallbackSurface.clearcoatRoughness = 0.05
        let without = try await render(floor: floor, reflections: settings(isEnabled: false), hostShader: shaderID)
        let with = try await render(floor: floor, reflections: settings(isEnabled: true), hostShader: shaderID)

        XCTAssertGreaterThan(redness(with), redness(without) + 8)
    }

    /// Registers a lit host fragment, lacquered, under `shaderID`.
    private func registerLacquer(_ shaderID: String, on renderer: MetalRenderer) throws {
        let source = try ShaderMaterialSourceSupport.inlinedSurfaceShaderHeader() + """

        fragment float4 f_reflection_lacquer(ShaderMaterialVertex in [[stage_in]],
            constant ShaderMaterialParameters& params [[buffer(5)]]
            ATOMIC_SURFACE_LIGHTING_BINDINGS) {
            AtomicSurface s;
            s.baseColor = float3(0.3);
            s.opacity = 1.0;
            s.normal = in.normal;
            s.roughness = 0.9;
            s.metallic = 0.0;
            s.specular = 0.5;
            s.clearcoat = 1.0;
            s.clearcoatRoughness = 0.05;
            s.ambientOcclusion = 1.0;
            s.emission = float3(0.0);
            return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
        }
        """
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: shaderID, fragmentFunctionName: "f_reflection_lacquer", library: library))
    }
}
