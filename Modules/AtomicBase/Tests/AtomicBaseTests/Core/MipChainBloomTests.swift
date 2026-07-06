import CoreGraphics
import XCTest
@testable import AtomicBase

/// High-quality bloom: the mip-chain quality mode produces a wide, smooth, ring-free glow, while
/// `.fixedKernel` stays the default. Settings packing + an end-to-end render check.
final class MipChainBloomTests: XCTestCase {
    func testQualityDefaultsAndPacking() {
        XCTAssertEqual(RendererBloomSettings().quality, .fixedKernel, "default is the historical mode")
        XCTAssertFalse(RendererBloomSettings().usesMipChain)
        XCTAssertEqual(RendererBloomSettings().gpuOptions.y, 0, "fixed-kernel → composite uses inline kernel")

        let mip = RendererBloomSettings(quality: .mipChain)
        XCTAssertTrue(mip.usesMipChain)
        XCTAssertEqual(mip.gpuOptions.y, 1, "mip-chain → composite samples the bloom texture")
        XCTAssertEqual(mip.sanitized().quality, .mipChain, "sanitize preserves quality")

        // Disabled bloom never runs the mip chain regardless of quality.
        XCTAssertFalse(RendererBloomSettings(isEnabled: false, quality: .mipChain).usesMipChain)
    }

    @MainActor
    func testMipChainBloomIsWideAndRingFree() async throws {
        let renderer = try MetalRenderer()
        renderer.bloom = RendererBloomSettings(
            isEnabled: true, threshold: 0.4, intensity: 4, radius: 4, quality: .mipChain)

        let dimension = 96
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
        let emitter = BasicMaterial(
            color: Vector3(0, 0, 0), emissionColor: Vector3(1, 1, 1), emissionStrength: 8)
        scene.addMesh(name: "Emitter", mesh: Primitives.cube(size: 0.2), material: emitter)

        let __pt31 = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: dimension, height: dimension),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        let image = try XCTUnwrap(__pt31)

        func luma(_ x: Int, _ y: Int) -> Int {
            let i = (y * image.width + x) * 4
            return Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }

        let cy = dimension / 2
        let cx = dimension / 2
        // The glow must spread well away from the small emitter core.
        XCTAssertGreaterThan(luma(dimension * 3 / 4, cy), 3, "mip-chain bloom must spread a wide glow")
        // Falloff outward from the center must not rise (a ring would be a dip-then-rise). Tolerance covers
        // 8-bit quantization noise.
        var previous = luma(cx, cy)
        for x in (cx + 1)..<dimension {
            let current = luma(x, cy)
            XCTAssertLessThanOrEqual(current, previous + 5, "glow must fall off smoothly (no ring) at x=\(x)")
            previous = current
        }
    }
}
