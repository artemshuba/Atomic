import AtomicBase
import AtomicFPS
import XCTest

final class FirstPersonCameraRigTests: XCTestCase {
    func testDefaultRigLooksAlongNegativeZWithRightAlongPositiveX() {
        let rig = FirstPersonCameraRig()

        assertEqual(rig.forward, Vector3(0, 0, -1))
        assertEqual(rig.planarForward, Vector3(0, 0, -1))
        assertEqual(rig.right, Vector3(1, 0, 0))
        XCTAssertEqual(rig.orientation, .identity)
    }

    func testMouseRightTurnsRightAndMouseDownLooksDown() {
        var rig = FirstPersonCameraRig(lookSensitivity: 0.0025)

        rig.look(mouseDelta: Vector2(100, 0))
        XCTAssertEqual(rig.yaw, -0.25, accuracy: 1e-6)
        XCTAssertEqual(rig.pitch, 0)
        // Turning right swings the view from -Z toward +X.
        assertEqual(rig.forward, Vector3(sin(0.25), 0, -cos(0.25)))

        rig.look(mouseDelta: Vector2(0, 40))
        XCTAssertEqual(rig.pitch, -0.1, accuracy: 1e-6)
        XCTAssertEqual(rig.forward.y, sin(-0.1), accuracy: 1e-6)

        var inverted = FirstPersonCameraRig(lookSensitivity: 0.0025, isPitchInverted: true)
        inverted.look(mouseDelta: Vector2(0, 40))
        XCTAssertEqual(inverted.pitch, 0.1, accuracy: 1e-6)
    }

    func testPitchClampsExactlyAtBothLimits() {
        var rig = FirstPersonCameraRig(minPitch: -1.2, maxPitch: 1.1)

        rig.look(mouseDelta: Vector2(0, -100_000))
        XCTAssertEqual(rig.pitch, 1.1)
        XCTAssertEqual(rig.forward.y, sin(1.1), accuracy: 1e-6)

        rig.look(mouseDelta: Vector2(0, 100_000))
        XCTAssertEqual(rig.pitch, -1.2)

        rig.turn(yawRadians: 0, pitchRadians: 0.2)
        XCTAssertEqual(rig.pitch, -1.0, accuracy: 1e-6, "Leaving the clamp is immediate; no wind-up is stored.")
    }

    func testYawWrapsIntoPlusMinusPi() {
        var rig = FirstPersonCameraRig(yaw: 3.0)

        rig.turn(yawRadians: 0.5)
        XCTAssertEqual(rig.yaw, 3.5 - 2 * .pi, accuracy: 1e-5)

        rig.turn(yawRadians: -1.0)
        XCTAssertEqual(rig.yaw, 2.5, accuracy: 1e-5)

        // Many full turns stay in range and land where the plain sum says.
        for _ in 0..<1_000 {
            rig.turn(yawRadians: 0.7)
        }
        XCTAssertLessThanOrEqual(abs(rig.yaw), .pi)
        let expected = (2.5 + 700.0).remainder(dividingBy: 2 * Double.pi)
        XCTAssertEqual(Double(rig.yaw), expected, accuracy: 1e-3)
    }

    @MainActor
    func testOrientationMatchesNodeLookAtForTheSameDirection() {
        let direction = Vector3(1, 0.6, -2)
        let rig = FirstPersonCameraRig(lookingAlong: direction)
        let viaRig = Node()
        viaRig.orientation = rig.orientation
        let viaLookAt = Node()
        viaLookAt.lookAt(target: direction)

        assertEqual(viaRig.forward, direction.normalized())
        assertEqual(viaRig.forward, viaLookAt.forward)
        assertEqual(viaRig.right, viaLookAt.right)
        assertEqual(viaRig.up, viaLookAt.up)
        assertEqual(rig.forward, direction.normalized())
    }

    func testLookingAlongASteepDirectionLandsOnThePitchLimit() {
        let rig = FirstPersonCameraRig(lookingAlong: Vector3(0, 1, 0), maxPitch: 1.0)
        XCTAssertEqual(rig.pitch, 1.0)
        XCTAssertEqual(rig.yaw, 0)

        let degenerate = FirstPersonCameraRig(lookingAlong: .zero)
        XCTAssertEqual(degenerate.yaw, 0)
        XCTAssertEqual(degenerate.pitch, 0)
    }

    func testSanitizeBoundsLimitsAndRejectsNonFiniteValues() {
        var rig = FirstPersonCameraRig(yaw: .nan, pitch: .infinity, minPitch: -10, maxPitch: .nan)
        XCTAssertEqual(rig.minPitch, -.pi / 2)
        XCTAssertEqual(rig.maxPitch, .pi / 2)
        XCTAssertEqual(rig.yaw, 0)
        XCTAssertEqual(rig.pitch, 0)

        rig.turn(yawRadians: .nan, pitchRadians: 0.3)
        XCTAssertEqual(rig.yaw, 0)
        XCTAssertEqual(rig.pitch, 0, "A non-finite turn is ignored as a whole.")

        rig.minPitch = 0.5
        rig.maxPitch = 0.2
        rig.sanitize()
        XCTAssertEqual(rig.maxPitch, 0.5, "Crossed limits collapse onto the lower one.")
        XCTAssertEqual(rig.pitch, 0.5)
    }

    func testPlanarDirectionFollowsHeadingAndCapsDiagonals() {
        let rig = FirstPersonCameraRig(yaw: .pi / 2, pitch: 0.8)

        // Facing -X: forward is -X and right is -Z, whatever the pitch.
        assertEqual(rig.planarDirection(forward: 1, right: 0), Vector3(-1, 0, 0))
        assertEqual(rig.planarDirection(forward: 0, right: 1), Vector3(0, 0, -1))
        let diagonal = rig.planarDirection(forward: 1, right: 1)
        assertEqual(diagonal, Vector3(-1, 0, -1) / sqrt(2))
        XCTAssertEqual(diagonal.length(), 1, accuracy: 1e-6)
        assertEqual(rig.planarDirection(forward: 0.5, right: 0), Vector3(-0.5, 0, 0))
    }
}

func assertEqual(
    _ actual: Vector3,
    _ expected: Vector3,
    accuracy: Float = 1e-5,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, "x", file: file, line: line)
    XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, "y", file: file, line: line)
    XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, "z", file: file, line: line)
}
