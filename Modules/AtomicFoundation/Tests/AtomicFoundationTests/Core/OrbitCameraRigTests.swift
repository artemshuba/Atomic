import XCTest
@testable import AtomicFoundation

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

    @MainActor
    private func resetInput() {
        Input.shared.setLeftMouseButtonPressed(false)
        Input.shared.setRightMouseButtonPressed(false)
        Input.shared.resetTransientState()
    }
}
