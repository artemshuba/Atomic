import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// The raster's rect lights (LTC) against the path tracer on a glossy floor seen at a grazing angle.
///
/// A 1 × 1 m lamp hangs 2 m over a grey plastic floor, 1.25 m to one side; the camera looks at the floor
/// from the other side, 75° from its normal, near the lamp's mirror direction. The path tracer agrees with
/// the analytic integral there. The raster weighted the LTC highlight by Fresnel at
/// N·V, which at this angle overstated it by 40%.
@MainActor
final class RectLightGrazingHighlightTests: XCTestCase {
    /// Side of the rendered square, pixels.
    private static let side = 32
    /// How far the raster may stray from the path tracer: the LTC fit and the analytic Fresnel average are
    /// approximations, and the path tracer keeps some noise at 256 samples.
    private static let tolerance = 0.08

    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
    }

    func testGrazingGlossyHighlightMatchesThePathTracer() async throws {
        let raster = try await renderFloor(mode: .realtime)
        let traced = try await renderFloor(mode: .pathTracer)

        XCTAssertGreaterThan(traced, 0.05, "the lamp lights the floor")
        XCTAssertEqual(raster, traced, accuracy: traced * Self.tolerance,
                       "raster \(raster) vs path tracer \(traced)")
    }

    // MARK: - Fixture

    /// Mean linear red of the floor's middle, rendered with `mode`.
    private func renderFloor(mode: RendererMode) async throws -> Double {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear),
                                                        ambientLight: .none))
        let floor = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), colorEncoding: .linear)
        floor.surface.roughness = 0.36
        floor.surface.specularStrength = 0.5
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 12, depth: 12), material: floor)

        let lamp = scene.addLight(type: .area, color: Vector3(1, 1, 1), intensity: 8, range: 1000,
                                  castsShadows: false, areaWidth: 1, areaHeight: 1, isTwoSided: false,
                                  position: Vector3(-1.25, 2, 0))
        lamp.lookAt(target: Vector3(-1.25, 0, 0))

        let angle: Float = 75 * .pi / 180
        let distance: Float = 3
        let camera = scene.addCamera(position: Vector3(distance * sin(angle), distance * cos(angle), 0),
                                     lookAt: .zero, fov: 3, near: 0.01, far: 50)

        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.renderMode = mode
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 1,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(256),
            pathTracerDisplayTransform: RendererToneMappingMode.none
        )
        let size = CGSize(width: Self.side, height: Self.side)
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        var sum = 0.0
        let range = (Self.side / 4)..<(Self.side * 3 / 4)
        for y in range {
            for x in range {
                let code = Double(image.rgba8Pixels[(y * image.width + x) * 4]) / 255
                sum += code <= 0.04045 ? code / 12.92 : pow((code + 0.055) / 1.055, 2.4)
            }
        }
        return sum / Double(range.count * range.count)
    }
}
