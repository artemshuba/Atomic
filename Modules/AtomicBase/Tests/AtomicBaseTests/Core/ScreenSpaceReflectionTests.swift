import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class ScreenSpaceReflectionTests: XCTestCase {
    /// Settings sanitize out-of-range values so host UI/sliders cannot push invalid SSR parameters.
    func testSettingsClampToValidRanges() {
        let settings = RendererScreenSpaceReflectionSettings(
            intensity: 1.5,
            maxRayDistance: -10,
            thickness: 0,
            maxRoughness: 2,
            edgeFade: 1,
            stepCount: 1000)
        XCTAssertEqual(settings.intensity, 1)
        XCTAssertGreaterThan(settings.maxRayDistance, 0)
        XCTAssertGreaterThan(settings.thickness, 0)
        XCTAssertEqual(settings.maxRoughness, 1)
        XCTAssertEqual(settings.edgeFade, 0.5)
        XCTAssertEqual(settings.stepCount, 256)

        XCTAssertEqual(RendererScreenSpaceReflectionSettings(stepCount: 2).stepCount, 8)
        XCTAssertTrue(RendererScreenSpaceReflectionSettings().sanitized() == RendererScreenSpaceReflectionSettings())
    }

    /// SSR is off by default — enabling it is an explicit opt-in (it adds passes).
    func testDisabledByDefault() {
        XCTAssertFalse(RendererScreenSpaceReflectionSettings().isEnabled)
    }

    /// The G-buffer prepass targets allocate at the requested size, in the documented format, and are
    /// reused until the size changes.
    func testGBufferTargetsAllocateInFormatAndReuse() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let pass = MetalScreenSpaceReflectionPass(device: device)

        let first = try XCTUnwrap(pass.gBufferTargets(width: 64, height: 48))
        XCTAssertEqual(first.color.width, 64)
        XCTAssertEqual(first.color.height, 48)
        XCTAssertEqual(first.color.pixelFormat, MetalScreenSpaceReflectionPass.gBufferPixelFormat)
        XCTAssertEqual(first.depth.pixelFormat, MetalScreenSpaceReflectionPass.gBufferDepthFormat)

        let reused = try XCTUnwrap(pass.gBufferTargets(width: 64, height: 48))
        XCTAssertTrue(reused.color === first.color, "same size should reuse the target")

        let resized = try XCTUnwrap(pass.gBufferTargets(width: 128, height: 96))
        XCTAssertFalse(resized.color === first.color, "a size change should reallocate")

        XCTAssertNil(pass.gBufferTargets(width: 0, height: 0))
    }
}
