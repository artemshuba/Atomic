import Metal
import QuartzCore
import XCTest
@testable import AtomicBase

/// A live view rebuilt by MetalFX, from half its resolution or all of it (``RendererRasterUpscaling/temporal``).
@MainActor
final class RasterTemporalUpscalingTests: XCTestCase {
    /// The drawable, pixels.
    private static let viewSize = CGSize(width: 640, height: 480)
    /// Frames the picture has settled after: two cycles of the longest jitter.
    private static let settlingFrames = 72

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice(), MetalRasterTemporalUpscaler.supports(device) else {
            throw XCTSkip("MetalFX temporal scaling unavailable")
        }
    }

    /// Posts a pixel wide and slanted beams: half the pixels lose them, the last frames together do not.
    func testRebuildsDetailThatHalfThePixelsLose() throws {
        let full = try picture(scale: 1, upscaling: .bilinear)
        let magnified = try picture(scale: 0.5, upscaling: .bilinear)
        let rebuilt = try picture(scale: 0.5, upscaling: .temporal)

        let magnifiedError = Self.difference(magnified, full)
        let rebuiltError = Self.difference(rebuilt, full)
        print("UPSCALE mean difference from full resolution: magnified \(magnifiedError), rebuilt \(rebuiltError)")
        XCTAssertLessThan(rebuiltError, magnifiedError * 0.7)
    }

    /// At full resolution MetalFX does the anti-aliasing, and keeps the picture where it was.
    func testTakesTheTemporalResolvesPlaceAtFullResolution() throws {
        let difference = Self.difference(try picture(scale: 1, upscaling: .temporal),
                                         try picture(scale: 1, upscaling: .bilinear))
        print("UPSCALE mean difference at full resolution: \(difference)")
        XCTAssertLessThan(difference, 2)
    }

    /// Without temporal anti-aliasing there is nothing to rebuild from.
    func testLeavesAViewWithoutTemporalAntiAliasingAsItIs() throws {
        let view = try makeView(scale: 1, upscaling: .temporal)
        view.renderer.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(4))
        _ = try view.rest(frames: 4)
        XCTAssertFalse(view.renderer.stats.usedTemporalRasterUpscaling)
    }

    /// Each step of a busy view's resolution goes on from the last frame's picture.
    func testCarriesOnAsTheResolutionOfAMovingViewChanges() throws {
        for scale: Float in [0.5, 1] {
            let view = try makeView(scale: scale, upscaling: .temporal)
            _ = try view.rest(frames: Self.settlingFrames)
            for level in [1, 2, 3, 2, 1, 0] {
                let before = try MovingView.pixels(of: view.move(frames: 1, level: max(level - 1, 0)))
                let after = try MovingView.pixels(of: view.move(frames: 1, level: level))
                XCTAssertTrue(view.renderer.stats.usedTemporalRasterUpscaling)
                XCTAssertLessThan(Self.difference(before, after), 1.5, "scale \(scale), level \(level)")
            }
        }
    }

    func testJitterCoversEveryPixelOfTheOutput() {
        XCTAssertEqual(MetalRasterTemporalUpscaler.jitterSequenceLength(scale: 1),
                       MetalTemporalAAPass.jitterSequenceLength)
        XCTAssertEqual(MetalRasterTemporalUpscaler.jitterSequenceLength(scale: 0.5), 32)
    }

    // MARK: - Pictures

    private func makeView(scale: Float, upscaling: RendererRasterUpscaling) throws -> MovingView {
        let view = try MovingView(scene: makeScene(), size: Self.viewSize)
        view.renderer.rasterResolutionScale = scale
        view.renderer.rasterUpscaling = upscaling
        return view
    }

    private func picture(scale: Float, upscaling: RendererRasterUpscaling) throws -> [UInt8] {
        let view = try makeView(scale: scale, upscaling: upscaling)
        let drawable = try view.rest(frames: Self.settlingFrames)
        XCTAssertEqual(view.renderer.stats.usedTemporalRasterUpscaling, upscaling == .temporal)
        return try MovingView.pixels(of: drawable)
    }

    private func makeScene() -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.6, 0.6, 0.6), colorEncoding: .linear),
            ambientLight: .color(Vector3(1, 1, 1))))
        let dark = BasicMaterial(color: Vector3(0.02, 0.02, 0.02), roughness: 1)
        for index in -20...20 {
            scene.addMesh(name: "Post \(index)", mesh: Primitives.cube(size: 1), material: dark,
                          position: Vector3(Float(index) * 0.09, 0.6, 0), scale: Vector3(0.012, 1, 0.012))
            scene.addMesh(name: "Beam \(index)", mesh: Primitives.cube(size: 1), material: dark,
                          position: Vector3(Float(index) * 0.09, -0.6, 0), rotation: Vector3(0, 0, 0.5),
                          scale: Vector3(0.012, 1, 0.012))
        }
        _ = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 50)
        return scene
    }

    /// The mean difference of two pictures' bytes.
    private static func difference(_ first: [UInt8], _ second: [UInt8]) -> Double {
        let sum = zip(first, second).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }
        return Double(sum) / Double(first.count)
    }
}
