import XCTest
@testable import AtomicBase

/// Behavioral "pose contracts" for the viewport camera: each test drives the SAME input path the editor's
/// `InputCaptureView` feeds (mouse buttons + deltas, keys, scroll, shift-scroll) and then asserts the
/// camera NODE's world pose — where it ended up (`worldPosition`) and what it looks at (`forward`).
///
/// This is the layer the earlier unit tests were missing: they checked the rig's internal math
/// (`target`/`distance`/`yaw`), which is why the "orbit drifts around the cursor instead of the selected
/// object" regression passed them. These assert the observable result a human would verify by hand.
///
/// The controller mirrors the editor's configuration (ground-plane Shift-drag, zoom-to-pivot, pivot
/// re-homed on selection) so the contracts describe the shipping camera, not a lab setup.
@MainActor
final class OrbitCameraPoseContractTests: XCTestCase {
    private func makeEditorCamera(
        cameraPosition: Vector3,
        target: Vector3
    ) -> (node: Node, controller: OrbitCameraControllerComponent) {
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(
                cameraPosition: cameraPosition,
                target: target,
                minDistance: 0.1,
                maxDistance: 1000,
                orbitSensitivity: 0.006,
                panSensitivity: 0.01
            ),
            motionSettings: .reduced,            // immediate, no inertia — deterministic single-step poses
            shiftLeftPanMode: .groundPlane,       // editor: Shift+left drags the ground
            zoomToCursor: false                   // editor: smooth dolly toward the (stable) pivot
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)
        controller.update(deltaTime: 1.0 / 60.0) // sync the node pose from the rig
        return (node, controller)
    }

    // MARK: - Orbit

    /// THE regression contract: after selecting an object (pivot re-homed onto it, camera unmoved), an
    /// orbit drag rotates the camera AROUND the object — same distance to it, still looking straight at it.
    func testOrbitRotatesAroundSelectedObjectAndKeepsLookingAtIt() {
        resetInput()
        let object = Vector3(3, 1, 0)
        let (node, controller) = makeEditorCamera(cameraPosition: Vector3(3, 1, 9), target: .zero)

        // Selecting the object re-homes the orbit pivot without moving the camera (what the editor does).
        controller.recenterPivot(on: object)
        let cameraBefore = node.worldPosition
        let radiusBefore = (cameraBefore - object).length()

        // Orbit drag (left mouse).
        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(50, 0))
        controller.update(deltaTime: 1.0 / 60.0)
        Input.shared.setLeftMouseButtonPressed(false)

        let camera = node.worldPosition
        XCTAssertGreaterThan((camera - cameraBefore).length(), 0.2, "orbit must actually move the camera")
        XCTAssertEqual((camera - object).length(), radiusBefore, accuracy: 1e-2,
                       "orbit must keep the camera the same distance from the selected object")
        assertEqual(node.forward, (object - camera).normalized(), accuracy: 1e-2,
                    "camera must keep looking straight at the selected object")
    }

    /// Without a selection, orbit rotates around the current pivot and keeps looking at it.
    func testOrbitKeepsLookingAtPivotAtConstantDistance() {
        resetInput()
        let pivot = Vector3.zero
        let (node, controller) = makeEditorCamera(cameraPosition: Vector3(0, 0, 6), target: pivot)
        let radiusBefore = (node.worldPosition - pivot).length()

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(0, 40)) // pitch up
        controller.update(deltaTime: 1.0 / 60.0)
        Input.shared.setLeftMouseButtonPressed(false)

        let camera = node.worldPosition
        XCTAssertGreaterThan(camera.y, 0, "dragging up must lift the camera above the pivot")
        XCTAssertEqual((camera - pivot).length(), radiusBefore, accuracy: 1e-2, "orbit preserves distance")
        assertEqual(node.forward, (pivot - camera).normalized(), accuracy: 1e-2, "still looking at the pivot")
    }

    // MARK: - Zoom (dolly)

    /// Scroll zoom dollies the camera along its forward toward the pivot: closer to the pivot, same look
    /// direction, pivot unchanged.
    func testZoomInDolliesTowardPivotWithoutChangingLookDirection() {
        resetInput()
        let pivot = Vector3.zero
        let (node, controller) = makeEditorCamera(cameraPosition: Vector3(0, 0, 8), target: pivot)
        let forwardBefore = node.forward
        let distanceBefore = (node.worldPosition - pivot).length()

        Input.shared.addScrollDelta(4) // zoom in
        controller.update(deltaTime: 1.0 / 60.0)

        let camera = node.worldPosition
        XCTAssertLessThan((camera - pivot).length(), distanceBefore, "zoom in moves the camera toward the pivot")
        assertEqual(node.forward, forwardBefore, accuracy: 1e-3, "zoom must not change the look direction")
        assertEqual(controller.rig.target, pivot, accuracy: 1e-4, "zoom must not move the pivot")
    }

    // MARK: - Pan

    /// Shift + left drag (ground pan) slides the view across the ground: camera and pivot translate in the
    /// XZ plane, height and look direction unchanged.
    func testGroundPanTranslatesAlongGroundKeepingHeightAndLook() {
        resetInput()
        let (node, controller) = makeEditorCamera(cameraPosition: Vector3(0, 4, 8), target: Vector3(0, 0, 0))
        let heightBefore = node.worldPosition.y
        let forwardBefore = node.forward

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: true)
        Input.shared.setMouseDelta(Vector2(30, 20))
        controller.update(deltaTime: 1.0 / 60.0)
        Input.shared.setLeftMouseButtonPressed(false)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: false)

        XCTAssertEqual(node.worldPosition.y, heightBefore, accuracy: 1e-3, "ground pan must not change height")
        assertEqual(node.forward, forwardBefore, accuracy: 1e-3, "pan must not rotate the camera")
        let horizontalMove = Vector2(node.worldPosition.x, node.worldPosition.z).length()
        XCTAssertGreaterThan(horizontalMove, 0.05, "ground pan must move the camera across the ground")
    }

    /// Shift + scroll vertical raises the camera (height); horizontal strafes it; look direction unchanged.
    func testShiftScrollRaisesThenStrafesWithoutRotating() {
        resetInput()
        let (node, controller) = makeEditorCamera(cameraPosition: Vector3(0, 2, 8), target: Vector3(0, 2, 0))
        let forwardBefore = node.forward
        let yBefore = node.worldPosition.y

        // Vertical shift-scroll → height up.
        Input.shared.addShiftScrollPan(Vector2(0, 12))
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertGreaterThan(node.worldPosition.y, yBefore, "vertical shift-scroll must raise the camera")
        assertEqual(node.forward, forwardBefore, accuracy: 1e-3, "height change must not rotate the camera")

        // Horizontal shift-scroll → strafe along X (camera-right at this yaw), height held.
        let yAfterRaise = node.worldPosition.y
        let xBefore = node.worldPosition.x
        Input.shared.addShiftScrollPan(Vector2(12, 0))
        controller.update(deltaTime: 1.0 / 60.0)
        XCTAssertNotEqual(node.worldPosition.x, xBefore, accuracy: 0.05, "horizontal shift-scroll must strafe")
        XCTAssertEqual(node.worldPosition.y, yAfterRaise, accuracy: 1e-3, "strafe must not change height")
        assertEqual(node.forward, forwardBefore, accuracy: 1e-3, "strafe must not rotate the camera")
    }

    // MARK: - Frame Selected (F)

    /// Framing a bounding sphere lands the camera at a fit distance from the center, looking straight at it.
    func testFrameSelectedLandsAtFitDistanceLookingAtCenter() {
        resetInput()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = cameraNode.getComponent(CameraComponent.self)!
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, minDistance: 0.1, maxDistance: 1000),
            motionSettings: .reduced
        )
        cameraNode.addComponent(controller)

        let center = Vector3(10, 2, -4)
        controller.frame(center: center, radius: 3, margin: 1.4, animated: false)

        let expectedDistance = 3 / sin(camera.fieldOfViewYRadians * 0.5) * 1.4
        XCTAssertEqual((cameraNode.worldPosition - center).length(), expectedDistance, accuracy: expectedDistance * 0.03,
                       "F must back off to a distance that fits the sphere")
        assertEqual(cameraNode.forward, (center - cameraNode.worldPosition).normalized(), accuracy: 1e-2,
                    "F must leave the camera looking straight at the framed object")
    }

    // MARK: - Helpers

    @MainActor
    private func resetInput() {
        Input.shared.setLeftMouseButtonPressed(false)
        Input.shared.setRightMouseButtonPressed(false)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: false)
        Input.shared.resetTransientState()
    }

    private func assertEqual(_ actual: Vector3, _ expected: Vector3, accuracy: Float, _ message: String = "",
                             file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, message, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, message, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, message, file: file, line: line)
    }
}
