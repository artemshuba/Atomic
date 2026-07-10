import Metal
import XCTest
@testable import AtomicBase

/// Coverage for `MetalRenderer.renderAccumulatedImage(scene:camera:size:frames:)` — the offline
/// still that runs the full live frame pipeline N times into an offscreen target so temporal
/// features (TAA jitter accumulation, SSGI) converge the way they do in the viewport, then reads
/// the final frame back. No view, no drawable, no present.
@MainActor
final class AccumulatedStillRenderTests: XCTestCase {

    /// A minimal lit scene: a bright quad-ish box in front of the camera on a dark background, so a
    /// successful render is distinguishable from a cleared or unwritten target.
    private func makeLitScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        scene.addMesh(
            name: "Panel",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear,
                                    isEmissive: true, lightingEnabled: false),
            position: Vector3(0, 0, -3),
            scale: Vector3(2, 2, 0.1))
        let camera = scene.addCamera(position: .zero, lookAt: Vector3(0, 0, -1), fov: 60)
        return (scene, camera)
    }

    private func maxLuma(_ image: RenderedImage) -> UInt8 {
        var maxValue: UInt8 = 0
        var index = 0
        while index + 2 < image.rgba8Pixels.count {
            maxValue = max(maxValue, image.rgba8Pixels[index])
            index += 4
        }
        return maxValue
    }

    /// Non-temporal configuration: the accumulated still is just N live frames; the last one must
    /// come back at the requested size with the scene visible in it.
    func testAccumulatedStillRendersWithoutView() async throws {
        let renderer = try MetalRenderer()
        let (scene, camera) = makeLitScene()

        let image = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: 96, height: 64), frames: 3)
        let unwrapped = try XCTUnwrap(image, "accumulated still must render without an attached view")
        XCTAssertEqual(unwrapped.width, 96)
        XCTAssertEqual(unwrapped.height, 64)
        XCTAssertGreaterThan(maxLuma(unwrapped), 64, "the emissive panel must be visible in the still")
    }

    /// Temporal configuration (TAA replaces MSAA): the same still must render and converge — this is
    /// the configuration the one-shot `renderImage` still cannot serve (no history to accumulate).
    func testAccumulatedStillRendersWithTemporalAA() async throws {
        let renderer = try MetalRenderer()
        let (scene, camera) = makeLitScene()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)

        let image = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: 96, height: 64), frames: 8)
        let unwrapped = try XCTUnwrap(image, "temporal accumulated still must render")
        XCTAssertEqual(unwrapped.width, 96)
        XCTAssertEqual(unwrapped.height, 64)
        XCTAssertGreaterThan(maxLuma(unwrapped), 64, "the emissive panel must be visible after TAA accumulation")
    }

    /// The accumulated still is a raster-path feature; path-tracer mode reports unsupported (`nil`)
    /// instead of silently rendering something else.
    func testAccumulatedStillRefusesPathTracerMode() async throws {
        let renderer = try MetalRenderer()
        let (scene, camera) = makeLitScene()
        renderer.renderMode = .pathTracer

        let image = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: 32, height: 32), frames: 1)
        XCTAssertNil(image)
    }
}
