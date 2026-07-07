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
    func testShiftScrollPansScreenPlaneHeightAndStrafeWithoutZooming() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, panSensitivity: 0.02),
            motionSettings: .reduced
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)
        let startDistance = controller.rig.distance

        // Vertical shift-scroll raises the rig (screen-plane up), no strafe, no zoom.
        Input.shared.addShiftScrollPan(Vector2(0, 6))
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertGreaterThan(controller.rig.target.y, 0, "vertical shift-scroll must raise the rig")
        XCTAssertEqual(controller.rig.target.x, 0, accuracy: 1e-5, "vertical shift-scroll must not strafe")
        XCTAssertEqual(controller.rig.distance, startDistance, accuracy: 1e-5, "shift-scroll must not zoom")

        // Horizontal shift-scroll strafes along camera-right (world X at yaw 0), no height change.
        controller.rig.target = .zero
        Input.shared.resetTransientState()
        Input.shared.addShiftScrollPan(Vector2(6, 0))
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertNotEqual(controller.rig.target.x, 0, "horizontal shift-scroll must strafe left/right")
        XCTAssertEqual(controller.rig.target.y, 0, accuracy: 1e-5, "horizontal shift-scroll must not change height")
        resetInput()
    }

    @MainActor
    func testFrameCentersTargetAndFitsDistanceToRadius() {
        resetInput()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = cameraNode.getComponent(CameraComponent.self)!
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, minDistance: 0.1, maxDistance: 500),
            motionSettings: .reduced
        )
        cameraNode.addComponent(controller)

        controller.frame(center: Vector3(3, 1, 0), radius: 2, margin: 1.4, animated: false)

        // Recenters on the sphere.
        XCTAssertEqual(controller.rig.target.x, 3, accuracy: 1e-4)
        XCTAssertEqual(controller.rig.target.y, 1, accuracy: 1e-4)
        // Distance fits the sphere into the vertical FOV: r / sin(fovY/2) * margin.
        let expected = 2 / sin(camera.fieldOfViewYRadians * 0.5) * 1.4
        XCTAssertEqual(controller.rig.distance, expected, accuracy: expected * 0.02)
        resetInput()
    }

    @MainActor
    func testZoomToCursorSlidesPivotTowardCursorAndFliesThroughMinDistance() {
        resetInput()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, minDistance: 2, maxDistance: 50),
            motionSettings: .reduced,
            zoomToCursor: true
        )
        cameraNode.addComponent(controller)
        controller.update(deltaTime: 1.0 / 60.0) // sync node pose so the cursor ray is valid

        // Cursor to the right of center: zooming in must slide the pivot toward +X (toward the cursor).
        Input.shared.setMousePosition(Vector2(90, 50), viewportSize: Vector2(100, 100))
        Input.shared.addScrollDelta(4)
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertGreaterThan(controller.rig.target.x, 0, "zoom-to-cursor must move the pivot toward the cursor")

        // Keep zooming in hard at the near limit: distance pins to min, but the pivot keeps advancing
        // (fly-through) rather than sticking.
        let targetBefore = controller.rig.target
        for _ in 0..<40 {
            Input.shared.setMousePosition(Vector2(90, 50), viewportSize: Vector2(100, 100))
            Input.shared.addScrollDelta(8)
            controller.update(deltaTime: 1.0 / 60.0)
        }
        XCTAssertEqual(controller.rig.distance, 2, accuracy: 1e-3, "distance clamps at the near limit")
        XCTAssertGreaterThan((controller.rig.target - targetBefore).length(), 0.01, "pivot keeps advancing past the near limit")
        resetInput()
    }

    @MainActor
    func testZoomOutDolliesFromPivotNotCursor() {
        resetInput()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, minDistance: 2, maxDistance: 50),
            motionSettings: .reduced,
            zoomToCursor: true
        )
        cameraNode.addComponent(controller)
        controller.update(deltaTime: 1.0 / 60.0)

        // Cursor off-center, but zooming OUT (negative scroll): the pivot must not slide toward the cursor —
        // zoom-out is a plain dolly straight back, so only distance grows and the pivot stays put.
        let targetBefore = controller.rig.target
        Input.shared.setMousePosition(Vector2(90, 50), viewportSize: Vector2(100, 100))
        Input.shared.addScrollDelta(-4)
        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertGreaterThan(controller.rig.distance, 5, "zoom-out must increase distance")
        XCTAssertEqual((controller.rig.target - targetBefore).length(), 0, accuracy: 1e-5, "zoom-out must not slide the pivot toward the cursor")
        resetInput()
    }

    @MainActor
    func testRecenterPivotKeepsCameraFixedAndMovesOrbitCenter() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(cameraPosition: Vector3(0, 0, 10), target: .zero, minDistance: 0.1, maxDistance: 100),
            motionSettings: .reduced
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)
        controller.update(deltaTime: 1.0 / 60.0)
        let cameraBefore = controller.rig.cameraPosition

        controller.recenterPivot(on: Vector3(2, 0, 0))

        // The camera does not move — only the invisible orbit center changes.
        assertEqual(controller.rig.cameraPosition, cameraBefore, accuracy: 1e-3)
        // The pivot is now the requested point, so a later orbit rotates around it.
        assertEqual(controller.rig.target, Vector3(2, 0, 0), accuracy: 1e-3)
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
