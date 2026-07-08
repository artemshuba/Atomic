import XCTest
@testable import AtomicBase

/// Unit coverage for the ``CameraComponent`` thin-lens depth-of-field parameters. These are
/// pure value-level invariants — defaults and sanitization — independent of any GPU render.
final class CameraLensParametersTests: XCTestCase {
    @MainActor
    func testLensDefaultsToPinhole() {
        let camera = CameraComponent()
        XCTAssertEqual(camera.aperture, 0, "aperture must default to 0 (pinhole, byte-identical PT path)")
        XCTAssertGreaterThan(camera.focusDistance, 0, "focus distance default must be a valid positive value")
    }

    @MainActor
    func testApertureClampsNegativeAndNonFiniteToZero() {
        let camera = CameraComponent()
        camera.aperture = -0.5
        XCTAssertEqual(camera.aperture, 0, "negative aperture clamps to 0")
        camera.aperture = 0.25
        XCTAssertEqual(camera.aperture, 0.25, accuracy: 1e-6, "a valid positive aperture is preserved")
        camera.aperture = .nan
        XCTAssertEqual(camera.aperture, 0, "NaN aperture clamps to 0")
        camera.aperture = .infinity
        XCTAssertEqual(camera.aperture, 0, "infinite aperture clamps to 0")
    }

    @MainActor
    func testFocusDistanceSanitizesToPositive() {
        let camera = CameraComponent()
        camera.focusDistance = 4.5
        XCTAssertEqual(camera.focusDistance, 4.5, accuracy: 1e-6, "a valid focus distance is preserved")
        camera.focusDistance = 0
        XCTAssertEqual(camera.focusDistance, CameraComponent.minimumFocusDistance,
                       "zero focus distance clamps up to the minimum (no thin-lens divide by zero)")
        camera.focusDistance = -3
        XCTAssertEqual(camera.focusDistance, CameraComponent.minimumFocusDistance,
                       "negative focus distance clamps up to the minimum")
        camera.focusDistance = .nan
        XCTAssertEqual(camera.focusDistance, CameraComponent.minimumFocusDistance,
                       "NaN focus distance clamps up to the minimum")
    }

    /// The lens parameters flow into the render snapshot the path tracer consumes.
    @MainActor
    func testRenderSnapshotCapturesLensParameters() {
        let camera = CameraComponent()
        camera.aperture = 0.12
        camera.focusDistance = 6.0
        let snapshot = RenderCameraSnapshot(camera: camera)
        XCTAssertEqual(snapshot.aperture, 0.12, accuracy: 1e-6)
        XCTAssertEqual(snapshot.focusDistance, 6.0, accuracy: 1e-6)
    }
}
