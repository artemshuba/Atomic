import Metal
import XCTest
@testable import AtomicBase

/// A point light's body does not shadow its own light in the path tracer: a bulb mesh modelled around
/// the light at its source radius used to block every shadow ray, so a lamp lit nothing.
@MainActor
final class PathTracerLightBodyTests: XCTestCase {
    func testABulbAroundItsLightDoesNotShadowIt() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let open = try await floorBrightness(withBulb: false)
        let bulb = try await floorBrightness(withBulb: true)

        XCTAssertGreaterThan(open, 60, "the light reaches the floor")
        XCTAssertEqual(bulb, open, accuracy: open * 0.15, "its own bulb does not shadow it")
    }

    /// Mean green (0–255) of the floor under a point light 1 m up, with or without a 3 cm bulb around it.
    private func floorBrightness(withBulb: Bool) async throws -> Float {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6), material: white)
        let radius: Float = 0.03
        if withBulb {
            scene.addMesh(name: "Bulb", mesh: Primitives.sphere(radius: radius), material: white,
                          position: Vector3(0, 1, 0))
        }
        scene.addLight(name: "Lamp", type: .point, intensity: 3, range: 5, sourceRadius: radius,
                       castsShadows: true, position: Vector3(0, 1, 0))
        let camera = scene.addCamera(position: Vector3(0, 3, 0.01), lookAt: Vector3(0, 0, 0), fov: 30)

        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 1, denoiseStrength: 0, upscalerMode: .native,
            samplingBudget: .fixedSamples(32), lightSampling: .nee)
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
