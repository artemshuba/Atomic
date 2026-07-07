import XCTest
@testable import AtomicBase

final class OrbitCameraRigTests: XCTestCase {
    func testInitializesFromCameraPositionAndTarget() {
        let position = Vector3(4, 2, 5)
        let target = Vector3(0, 1, 0)

        let rig = OrbitCameraRig(cameraPosition: position, target: target)

        assertEqual(rig.cameraPosition, position, accuracy: 0.001)
    }

    func testOrbitClampsPitch() {
        var rig = OrbitCameraRig(
            target: .zero,
            distance: 4,
            yaw: 0,
            pitch: 0,
            minPitch: -0.2,
            maxPitch: 0.2,
            orbitSensitivity: 1
        )

        rig.orbit(mouseDelta: Vector2(0, 10))

        XCTAssertEqual(rig.pitch, 0.2, accuracy: 0.001)
    }

    func testZoomClampsDistance() {
        var rig = OrbitCameraRig(
            target: .zero,
            distance: 4,
            minDistance: 2,
            maxDistance: 6,
            zoomSensitivity: 1
        )

        rig.zoom(scrollDelta: 100)
        XCTAssertEqual(rig.distance, 2, accuracy: 0.001)

        rig.zoom(scrollDelta: -100)
        XCTAssertEqual(rig.distance, 6, accuracy: 0.001)
    }

    func testPanMovesTargetInCameraPlane() {
        var rig = OrbitCameraRig(
            target: .zero,
            distance: 10,
            yaw: 0,
            pitch: 0,
            panSensitivity: 0.1
        )

        rig.pan(mouseDelta: Vector2(2, 3))

        assertEqual(rig.target, Vector3(-2, 3, 0))
    }

    func testGroundPlanePanMovesTargetHorizontally() {
        var rig = OrbitCameraRig(
            target: Vector3(1, 2, 3),
            distance: 10,
            yaw: 0,
            pitch: 0,
            panSensitivity: 0.1
        )

        rig.pan(mouseDelta: Vector2(2, 3), mode: .groundPlane)

        assertEqual(rig.target, Vector3(-1, 2, 0))
    }

    @MainActor
    func testOrbitMomentumContinuesAfterMouseRelease() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, orbitSensitivity: 1)
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(1, 0))
        controller.update(deltaTime: 1.0 / 60.0)
        let yawAfterDrag = controller.rig.yaw

        Input.shared.setLeftMouseButtonPressed(false)
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertLessThan(controller.rig.yaw, yawAfterDrag)
        resetInput()
    }

    @MainActor
    func testOrbitCanRequireModifier() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, orbitSensitivity: 1),
            motionSettings: .reduced,
            orbitRequiredModifier: .option
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(1, 0))
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertEqual(controller.rig.yaw, 0, accuracy: 0.001)

        Input.shared.setKeyPressed(KeyCode.command, pressed: true)
        Input.shared.setMouseDelta(Vector2(1, 0))
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertEqual(controller.rig.yaw, 0, accuracy: 0.001)

        Input.shared.setKeyPressed(KeyCode.option, pressed: true)
        Input.shared.setMouseDelta(Vector2(1, 0))
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertLessThan(controller.rig.yaw, 0)
        resetInput()
    }

    @MainActor
    func testReducedMotionDisablesOrbitMomentum() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, orbitSensitivity: 1),
            motionSettings: .reduced
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(1, 0))
        controller.update(deltaTime: 1.0 / 60.0)
        let yawAfterDrag = controller.rig.yaw

        Input.shared.setLeftMouseButtonPressed(false)
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertEqual(controller.rig.yaw, yawAfterDrag, accuracy: 0.001)
        resetInput()
    }

    @MainActor
    func testZoomMomentumContinuesAfterScroll() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 10, zoomSensitivity: 0.1)
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.addScrollDelta(1)
        controller.update(deltaTime: 1.0 / 60.0)
        let distanceAfterScroll = controller.rig.distance

        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertLessThan(controller.rig.distance, distanceAfterScroll)
        resetInput()
    }

    @MainActor
    func testAnimatedFocusInterpolatesTarget() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 10),
            motionSettings: .native,
            focusAnimationDuration: 0.25
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        controller.focus(on: Vector3(10, 0, 0), animated: true)
        XCTAssertEqual(controller.rig.target.x, 0, accuracy: 0.001)

        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertGreaterThan(controller.rig.target.x, 0)
        XCTAssertLessThan(controller.rig.target.x, 10)

        for _ in 0..<20 {
            controller.update(deltaTime: 1.0 / 60.0)
        }
        XCTAssertEqual(controller.rig.target.x, 10, accuracy: 0.001)
        resetInput()
    }

    @MainActor
    func testImmediateFocusStillUpdatesTargetSynchronously() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 10)
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        controller.focus(on: Vector3(2, 3, 4))

        assertEqual(controller.rig.target, Vector3(2, 3, 4))
        resetInput()
    }

    private func assertEqual(
        _ actual: Vector3,
        _ expected: Vector3,
        accuracy: Float = 0.001,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, file: file, line: line)
    }

    /// Shift + left-drag pans on the ground plane (forward/back along the grid, no height change) while
    /// right-drag keeps screen-plane panning (where vertical/height movement lives) — so both remain
    /// reachable on distinct gestures.
    @MainActor
    func testShiftLeftPanUsesGroundPlaneWhileRightDragKeepsHeight() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, panSensitivity: 0.02),
            motionSettings: .reduced,
            shiftLeftPanMode: .groundPlane
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        // Shift + left-drag with a purely vertical cursor motion: ground-plane pan moves the target
        // forward/back along the grid (world Z at yaw 0) and never changes height (world Y) or strafes.
        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: true)
        Input.shared.setMouseDelta(Vector2(0, 4))
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertEqual(controller.rig.target.y, 0, accuracy: 1e-5, "ground pan must not change height")
        XCTAssertEqual(controller.rig.target.x, 0, accuracy: 1e-5, "a vertical drag must not strafe")
        XCTAssertNotEqual(controller.rig.target.z, 0, "ground pan must move forward/back along the grid")

        Input.shared.setLeftMouseButtonPressed(false)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: false)
        controller.rig.target = .zero
        Input.shared.resetTransientState()

        // Right-drag with the same vertical cursor motion: screen-plane pan changes height (world Y).
        Input.shared.setRightMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(0, 4))
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertNotEqual(controller.rig.target.y, 0, "right-drag vertical pan must change height")
        resetInput()
    }

    @MainActor
    func testElevationScrollRaisesRigWithoutZoomingOrStrafing() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, panSensitivity: 0.02),
            motionSettings: .reduced
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)
        let startDistance = controller.rig.distance

        // Shift + scroll feeds the dedicated elevation channel: the whole rig rises (target Y up), while
        // distance (zoom) and the horizontal target are untouched.
        Input.shared.addElevationDelta(6)
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertGreaterThan(controller.rig.target.y, 0, "elevation scroll must raise the rig")
        XCTAssertEqual(controller.rig.target.x, 0, accuracy: 1e-5, "elevation must not strafe")
        XCTAssertEqual(controller.rig.target.z, 0, accuracy: 1e-5, "elevation must not move forward/back")
        XCTAssertEqual(controller.rig.distance, startDistance, accuracy: 1e-5, "elevation must not zoom")
        resetInput()
    }

    @MainActor
    private func resetInput() {
        Input.shared.setLeftMouseButtonPressed(false)
        Input.shared.setRightMouseButtonPressed(false)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: false)
        Input.shared.setKeyPressed(KeyCode.command, pressed: false)
        Input.shared.setKeyPressed(KeyCode.option, pressed: false)
        Input.shared.setKeyPressed(KeyCode.control, pressed: false)
        Input.shared.resetTransientState()
    }
}
