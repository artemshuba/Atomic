import Metal
import XCTest
@testable import AtomicBase

/// Sky portals (`RendererSkyPortal`): a room lit only by the sky through one window renders to the
/// same brightness with and without a portal on the window, and with far less noise with it.
///
/// A 4 × 4 × 2.5 m room of 20 cm walls with a 1.2 m window in its east wall, lit by a uniform sky (the
/// scene ambient as sky radiance), seen from inside looking at the wall opposite the window.
@MainActor
final class PathTracerSkyPortalTests: XCTestCase {
    func testAPortalOnTheWindowKeepsTheBrightnessAndCutsTheNoise() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let window = RendererSkyPortal(center: Vector3(2.1, 1.4, 0), normal: Vector3(1, 0, 0),
                                       widthAxis: Vector3(0, 0, 1), width: 1.2, height: 1.2)
        let reference = try await render(portals: [window], samples: 256)
        let without = try await render(portals: [], samples: 16)
        let with = try await render(portals: [window], samples: 16)

        XCTAssertGreaterThan(reference.mean, 20, "the window lights the far wall")
        XCTAssertEqual(with.mean, reference.mean, accuracy: reference.mean * 0.15, "a portal adds no bias")
        XCTAssertEqual(without.mean, reference.mean, accuracy: reference.mean * 0.25)
        XCTAssertLessThan(with.noise, without.noise * 0.6, "aimed samples find the sky far more often")
    }

    /// Mean and standard deviation of green (0–255) over the middle of the image.
    private func render(portals: [RendererSkyPortal], samples: Int) async throws -> (mean: Float, noise: Float) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(1, 1, 1))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        func box(_ center: Vector3, _ size: Vector3) {
            scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: white, position: center, scale: size)
        }
        box(Vector3(0, -0.1, 0), Vector3(4.4, 0.2, 4.4))
        box(Vector3(0, 2.6, 0), Vector3(4.4, 0.2, 4.4))
        box(Vector3(-2.1, 1.25, 0), Vector3(0.2, 2.5, 4.4))
        box(Vector3(0, 1.25, -2.1), Vector3(4.4, 2.5, 0.2))
        box(Vector3(0, 1.25, 2.1), Vector3(4.4, 2.5, 0.2))
        box(Vector3(2.1, 0.4, 0), Vector3(0.2, 0.8, 4.4))
        box(Vector3(2.1, 2.25, 0), Vector3(0.2, 0.5, 4.4))
        box(Vector3(2.1, 1.4, -1.4), Vector3(0.2, 1.2, 1.6))
        box(Vector3(2.1, 1.4, 1.4), Vector3(0.2, 1.2, 1.6))
        let camera = scene.addCamera(position: Vector3(1.5, 1.3, 0), lookAt: Vector3(-2, 1.3, 0), fov: 50)

        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        var settings = RendererPathTracerSettings(maxBounces: 3, denoiseStrength: 0, upscalerMode: .native,
                                                  samplingBudget: .fixedSamples(samples), lightSampling: .nee)
        settings.ambientLighting = .sky
        settings.skyPortals = portals
        renderer.pathTracerSettings = settings
        let rendered = await renderer.renderImage(scene: scene, camera: camera,
                                                  size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var values: [Float] = []
        for y in 16..<32 {
            for x in 16..<32 {
                values.append(Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1]))
            }
        }
        let mean = values.reduce(0, +) / Float(values.count)
        let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
        return (mean, variance.squareRoot())
    }
}
