import Metal
import XCTest
@testable import AtomicBase

/// The path tracer's daylight scale (`RendererPathTracerSettings.daylightScale`): the sun and the sky are
/// drawn brighter, the lamps keep their own brightness, so a host can expose a room up for its daylight
/// without the exposure lifting its lamps too.
@MainActor
final class PathTracerDaylightScaleTests: XCTestCase {
    /// The scale the tests set: about 1.5 EV.
    private static let daylightScale: Float = 3
    /// Lights this bright keep the floor below white at that scale, so the scale shows.
    private static let dimIntensity: Float = 0.3

    func testDirectionalAndAmbientLightsTakeTheScaleAndLampsDoNot() {
        let lights = [
            RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1),
                        intensity: 2, range: 10),
            RenderLight(type: .ambient, position: .zero, direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1),
                        intensity: 0.5, range: 1),
            RenderLight(type: .point, position: Vector3(0, 1, 0), direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 4, range: 5),
            RenderLight(type: .spot, position: Vector3(0, 1, 0), direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 4, range: 5),
            RenderLight(type: .area, position: Vector3(0, 1, 0), direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 4, range: 5)
        ]

        let packed = MetalPathTracerPass.packLights(lights, daylightScale: Self.daylightScale)

        XCTAssertEqual(packed[0].colorAndIntensity.w, 2 * Self.daylightScale, accuracy: 1e-5, "the sun")
        XCTAssertEqual(packed[1].colorAndIntensity.w, 0.5 * Self.daylightScale, accuracy: 1e-5, "the ambient")
        for index in 2...4 {
            XCTAssertEqual(packed[index].colorAndIntensity.w, 4, "a lamp keeps its own intensity")
        }
    }

    func testTheSunTakesAScaleOfItsOwn() {
        let sun = RenderLight(type: .directional, position: Vector3(0, 0, 0), direction: Vector3(0, -1, 0),
                              color: Vector3(1, 1, 1), intensity: 2, range: 1)
        let ambient = RenderLight(type: .ambient, position: Vector3(0, 0, 0), direction: Vector3(0, -1, 0),
                                  color: Vector3(1, 1, 1), intensity: 2, range: 1)

        let packed = MetalPathTracerPass.packLights([sun, ambient], daylightScale: Self.daylightScale,
                                                    directionalScale: 10)

        XCTAssertEqual(packed[0].colorAndIntensity.w, 20)
        XCTAssertEqual(packed[1].colorAndIntensity.w, 2 * Self.daylightScale, accuracy: 1e-5)
    }

    func testSettingsClampTheScale() {
        var settings = RendererPathTracerSettings()
        XCTAssertEqual(settings.daylightScale, 1)
        settings.daylightScale = -2
        XCTAssertEqual(settings.sanitized().daylightScale, 0)
        settings.daylightScale = 1_000_000
        XCTAssertEqual(settings.sanitized().daylightScale, RendererPathTracerSettings.maximumDaylightScale)
        settings.daylightScale = .nan
        XCTAssertEqual(settings.sanitized().daylightScale, 1)
    }

    func testTheLampsFloorStaysAndTheSunsAndSkysFloorBrightens() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }

        for light in [Light.lamp, .sun, .sky] {
            let plain = try await floorBrightness(lit: light, daylightScale: 1)
            let scaled = try await floorBrightness(lit: light, daylightScale: Self.daylightScale)

            XCTAssertGreaterThan(plain, 20, "\(light) lights the floor")
            if light == .lamp {
                XCTAssertEqual(scaled, plain, accuracy: plain * 0.05, "the lamp keeps its brightness")
            } else {
                XCTAssertGreaterThan(scaled, plain * 1.5, "\(light) is scaled up")
            }
        }
    }

    // MARK: - Fixture

    private enum Light {
        case lamp, sun, sky
    }

    /// Mean green (0–255) of a white floor lit by `lit` alone, path traced with no tone curve.
    private func floorBrightness(lit: Light, daylightScale: Float) async throws -> Float {
        let sky = lit == .sky ? Self.dimIntensity : 0
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(sky, sky, sky),
                                                                           colorEncoding: .linear),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6), material: white)
        switch lit {
        case .lamp:
            scene.addLight(name: "Lamp", type: .point, intensity: Self.dimIntensity * 3, range: 5,
                           position: Vector3(0, 1, 0))
        case .sun:
            let sun = scene.addLight(name: "Sun", type: .directional, intensity: Self.dimIntensity,
                                     position: Vector3(0, 5, 0))
            sun.lookAt(target: sun.position + Vector3(0.2, -1, 0))
        case .sky:
            break
        }
        let camera = scene.addCamera(position: Vector3(0, 3, 0.01), lookAt: Vector3(0, 0, 0), fov: 30)

        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        var settings = RendererPathTracerSettings(
            maxBounces: 1, denoiseStrength: 0, upscalerMode: .native, samplingBudget: .fixedSamples(32),
            lightSampling: .nee, pathTracerDisplayTransform: RendererToneMappingMode.none)
        settings.daylightScale = daylightScale
        renderer.pathTracerSettings = settings
        let rendered = await renderer.renderImage(scene: scene, camera: camera,
                                                  size: CGSize(width: 32, height: 32), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var total: Float = 0
        var count: Float = 0
        for y in 12..<20 {
            for x in 12..<20 {
                total += Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1])
                count += 1
            }
        }
        return total / count
    }
}
