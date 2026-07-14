import XCTest
@testable import AtomicBase

/// This file deliberately imports no native graphics framework. It is the compile-time proof that a
/// runtime can be constructed, driven, and torn down through the portable renderer boundary.
final class RecordingRenderBackendTests: XCTestCase {
    @MainActor
    func testNonMetalBackendDrivesSceneRuntimeFrameAndLifecycle() throws {
        let runtime = try SceneRuntime(
            backendFactory: RecordingRenderBackendFactory(),
            configuration: RenderConfiguration(rasterSampleCount: 4)
        )
        let renderer = try XCTUnwrap(runtime.renderer as? RecordingRenderer)
        let scene = Scene()
        var observerCallCount = 0
        let observer = runtime.addRenderObserver { observerCallCount += 1 }

        runtime.setScene(scene)
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)

        XCTAssertEqual(runtime.backendID, RenderBackendID(rawValue: "recording"))
        XCTAssertEqual(renderer.configuration.rasterSampleCount, 4)
        XCTAssertEqual(renderer.resourceCacheClearCount, 1)
        XCTAssertEqual(renderer.renderedFrameCount, 1)
        XCTAssertEqual(observerCallCount, 1)

        runtime.teardown()
        runtime.teardown()

        XCTAssertNil(runtime.renderLoop.scene)
        XCTAssertEqual(renderer.teardownCallCount, 1)
        withExtendedLifetime(observer) {}
    }
}
