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

    /// At 120 Hz a 60 Hz mouse moves in every second update: the glide must not depend on which came last.
    @MainActor
    func testGlideAfterADragDoesNotDependOnHowEventsFallIntoUpdates() {
        func releaseVelocity(deltas: [Float], rate: Float) -> Float {
            resetInput()
            let controller = OrbitCameraControllerComponent(
                rig: OrbitCameraRig(target: .zero, distance: 5, orbitSensitivity: 1))
            Input.shared.setLeftMouseButtonPressed(true)
            for delta in deltas {
                Input.shared.setMouseDelta(Vector2(delta, 0))
                controller.update(deltaTime: 1 / rate)
            }
            return controller.motionSnapshot.yawVelocity
        }

        let steady = releaseVelocity(deltas: [0.1, 0.1, 0.1], rate: 60)
        XCTAssertEqual(steady, -6, accuracy: 1e-3)
        XCTAssertEqual(releaseVelocity(deltas: [0.1, 0, 0.1, 0], rate: 120), steady, accuracy: 1e-3)
        XCTAssertEqual(releaseVelocity(deltas: [0, 0.1, 0, 0.1], rate: 120), steady, accuracy: 1e-3)
        XCTAssertEqual(releaseVelocity(deltas: [0.1, 0.1, 0, 0], rate: 120), 0, "held still before the release")
        resetInput()
    }

    /// Pointer events at 60 Hz under a 120 Hz display: without easing every other frame repeats the last.
    @MainActor
    func testAnEasedDragMovesTheCameraInEveryFrame() {
        let input = Input()
        input.setLeftMouseButtonPressed(true)

        XCTAssertGreaterThan(repeatedYaws(easingTime: 0, input: input), 50)
        XCTAssertLessThanOrEqual(repeatedYaws(easingTime: 0.045, input: input), 1)
    }

    /// Easing changes when the camera arrives, not where, and lets go of a drag without a jolt.
    @MainActor
    func testAnEasedDragEndsWhereADirectOneDoes() {
        let direct = draggedController(easingTime: 0)
        let eased = draggedController(easingTime: 0.045)

        XCTAssertEqual(eased.steps.reduce(0, +), direct.steps.reduce(0, +), accuracy: 0.002)
        for (step, next) in zip(eased.steps, eased.steps.dropFirst()) {
            XCTAssertLessThan(abs(next - step), 0.2 * (eased.steps.map(abs).max() ?? 0))
        }
    }

    @MainActor
    func testADirectPanIsEasedAndNoneOfItIsLost() {
        let controller = OrbitCameraControllerComponent(rig: OrbitCameraRig(distance: 4), input: Input())
        controller.motionSettings.dragEasingTime = 0.045
        var expected = controller.rig
        for _ in 0..<10 {
            controller.pan(byScreenDelta: Vector2(4, 2), mode: .groundPlane)
            expected.pan(mouseDelta: Vector2(4, 2), mode: .groundPlane)
        }
        XCTAssertEqual(controller.rig.target.x, 0)

        for _ in 0..<120 { controller.update(deltaTime: 1.0 / 120.0) }
        XCTAssertLessThan((controller.rig.target - expected.target).length(), 0.0001)
    }

    @MainActor
    func testASceneBuiltAgainGoesOnWithTheCamerasMotion() {
        let controller = draggedController(easingTime: 0.045, glideFrames: 5).controller
        let next = OrbitCameraControllerComponent(rig: controller.rig, motionSettings: controller.motionSettings,
                                                  input: controller.input)
        next.continueMotion(of: controller)
        for _ in 0..<20 {
            controller.update(deltaTime: 1.0 / 120.0)
            next.update(deltaTime: 1.0 / 120.0)
        }
        XCTAssertEqual(next.rig.yaw, controller.rig.yaw)
        XCTAssertNotEqual(next.motionSnapshot.yawVelocity, 0)
    }

    /// How many of 120 frames of a drag with an event in every other one show the view of the frame before.
    @MainActor
    private func repeatedYaws(easingTime: Float, input: Input) -> Int {
        let controller = OrbitCameraControllerComponent(rig: OrbitCameraRig(), input: input)
        controller.motionSettings.dragEasingTime = easingTime
        var repeated = 0
        for frame in 0..<120 {
            let yaw = controller.rig.yaw
            input.setMouseDelta(Vector2(frame.isMultiple(of: 2) ? 6 : 0, 0))
            controller.update(deltaTime: 1.0 / 120.0)
            if controller.rig.yaw == yaw { repeated += 1 }
        }
        return repeated
    }

    /// A controller dragged for half a second and let go, and how far each frame turned it.
    @MainActor
    private func draggedController(easingTime: Float, glideFrames: Int = 240)
        -> (controller: OrbitCameraControllerComponent, steps: [Float]) {
        let input = Input()
        let controller = OrbitCameraControllerComponent(rig: OrbitCameraRig(), input: input)
        controller.motionSettings.dragEasingTime = easingTime
        var steps: [Float] = []
        for frame in 0..<(60 + glideFrames) {
            let yaw = controller.rig.yaw
            input.setLeftMouseButtonPressed(frame < 60)
            input.setMouseDelta(Vector2(frame < 60 ? 3 : 0, 0))
            controller.update(deltaTime: 1.0 / 120.0)
            steps.append(controller.rig.yaw - yaw)
        }
        return (controller, steps)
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
    func testMotionSnapshotReportsAnalyticZoomAndWorldDerivatives() {
        resetInput()
        let deltaTime: Float = 1.0 / 60.0
        let zoomDeceleration: Float = 14
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(
                target: Vector3(1, 2, 3),
                distance: 10,
                yaw: 0,
                pitch: 0,
                zoomSensitivity: 0.1
            ),
            motionSettings: OrbitCameraMotionSettings(
                zoomDeceleration: zoomDeceleration,
                minimumZoomVelocity: 0.0001
            )
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.addScrollDelta(1)
        controller.update(deltaTime: deltaTime)

        let snapshot = controller.motionSnapshot
        let targetDistance: Float = 9
        let expectedDistance = 10 + (targetDistance - 10) * (1 - exp(-zoomDeceleration * deltaTime))
        let expectedVelocity = zoomDeceleration * (targetDistance - expectedDistance)
        let expectedAcceleration = -zoomDeceleration * expectedVelocity
        let expectedLogVelocity = expectedVelocity / expectedDistance
        let expectedLogAcceleration = expectedAcceleration / expectedDistance - expectedLogVelocity * expectedLogVelocity

        XCTAssertEqual(snapshot.distance, expectedDistance, accuracy: 1e-5)
        XCTAssertEqual(snapshot.distanceVelocity, expectedVelocity, accuracy: 1e-4)
        XCTAssertEqual(snapshot.distanceAcceleration, expectedAcceleration, accuracy: 1e-3)
        XCTAssertEqual(snapshot.logDistance, log(expectedDistance), accuracy: 1e-5)
        XCTAssertEqual(snapshot.logDistanceVelocity, expectedLogVelocity, accuracy: 1e-5)
        XCTAssertEqual(snapshot.logDistanceAcceleration, expectedLogAcceleration, accuracy: 1e-4)
        assertEqual(snapshot.targetVelocity, .zero)
        assertEqual(snapshot.cameraPosition, Vector3(1, 2, 3 + expectedDistance), accuracy: 1e-5)
        assertEqual(snapshot.cameraVelocity, Vector3(0, 0, expectedVelocity), accuracy: 1e-4)
        assertEqual(snapshot.cameraAcceleration, Vector3(0, 0, expectedAcceleration), accuracy: 1e-3)
        XCTAssertTrue(snapshot.hasMotion)
        resetInput()
    }

    @MainActor
    func testMotionSnapshotComposesOrbitVelocityAndCentripetalAcceleration() {
        resetInput()
        let deltaTime: Float = 0.02
        let orbitSensitivity: Float = 0.02
        let orbitDeceleration: Float = 8
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(
                target: .zero,
                distance: 6,
                yaw: 0.06,
                pitch: 0.04,
                orbitSensitivity: orbitSensitivity
            ),
            motionSettings: OrbitCameraMotionSettings(
                orbitDeceleration: orbitDeceleration,
                minimumOrbitVelocity: 0.0001
            )
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(3, -2))
        controller.update(deltaTime: deltaTime)

        let snapshot = controller.motionSnapshot
        let expectedYawVelocity: Float = -3
        let expectedPitchVelocity: Float = -2
        let expectedYawAcceleration = -orbitDeceleration * expectedYawVelocity
        let expectedPitchAcceleration = -orbitDeceleration * expectedPitchVelocity

        XCTAssertEqual(snapshot.yaw, 0, accuracy: 1e-6)
        XCTAssertEqual(snapshot.pitch, 0, accuracy: 1e-6)
        XCTAssertEqual(snapshot.yawVelocity, expectedYawVelocity, accuracy: 1e-5)
        XCTAssertEqual(snapshot.pitchVelocity, expectedPitchVelocity, accuracy: 1e-5)
        XCTAssertEqual(snapshot.yawAcceleration, expectedYawAcceleration, accuracy: 1e-5)
        XCTAssertEqual(snapshot.pitchAcceleration, expectedPitchAcceleration, accuracy: 1e-5)
        assertEqual(snapshot.cameraVelocity, Vector3(-18, -12, 0), accuracy: 1e-4)
        assertEqual(snapshot.cameraAcceleration, Vector3(144, 96, -78), accuracy: 1e-3)
        resetInput()
    }

    @MainActor
    func testMotionSnapshotIncludesPanScaleAndConcurrentZoomDerivative() {
        resetInput()
        let deltaTime: Float = 0.02
        let panDeceleration: Float = 12
        let zoomDeceleration: Float = 14
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(
                target: .zero,
                distance: 10,
                yaw: 0,
                pitch: 0,
                panSensitivity: 0.1,
                zoomSensitivity: 0.1
            ),
            motionSettings: OrbitCameraMotionSettings(
                panDeceleration: panDeceleration,
                zoomDeceleration: zoomDeceleration,
                minimumPanVelocity: 0.0001,
                minimumZoomVelocity: 0.0001
            )
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setRightMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(2, 3))
        Input.shared.addScrollDelta(1)
        controller.update(deltaTime: deltaTime)

        let snapshot = controller.motionSnapshot
        let targetDistance: Float = 9
        let distance = 10 + (targetDistance - 10) * (1 - exp(-zoomDeceleration * deltaTime))
        let distanceVelocity = zoomDeceleration * (targetDistance - distance)
        let distanceAcceleration = -zoomDeceleration * distanceVelocity
        let mappedPanVelocity = Vector3(-100, 150, 0)
        let mappedPanAcceleration = Vector3(1_200, -1_800, 0)
        let targetVelocity = mappedPanVelocity * (distance * 0.1)
        let targetAcceleration =
            mappedPanVelocity * (distanceVelocity * 0.1) +
            mappedPanAcceleration * (distance * 0.1)

        assertEqual(snapshot.targetVelocity, targetVelocity, accuracy: 1e-3)
        assertEqual(snapshot.targetAcceleration, targetAcceleration, accuracy: 1e-2)
        XCTAssertEqual(snapshot.distanceVelocity, distanceVelocity, accuracy: 1e-4)
        XCTAssertEqual(snapshot.distanceAcceleration, distanceAcceleration, accuracy: 1e-3)
        assertEqual(
            snapshot.cameraVelocity,
            targetVelocity + Vector3(0, 0, distanceVelocity),
            accuracy: 1e-3
        )
        assertEqual(
            snapshot.cameraAcceleration,
            targetAcceleration + Vector3(0, 0, distanceAcceleration),
            accuracy: 1e-2
        )
        resetInput()
    }

    @MainActor
    func testMotionSnapshotReportsSmoothstepFocusDerivatives() {
        resetInput()
        let deltaTime: Float = 1.0 / 60.0
        let duration: Float = 0.5
        let targetDelta = Vector3(6, -3, 2)
        let distanceDelta: Float = -6
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 10, yaw: 0, pitch: 0),
            motionSettings: .native,
            focusAnimationDuration: duration
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        controller.focus(on: targetDelta, distance: 4, animated: true)
        controller.update(deltaTime: deltaTime)

        let snapshot = controller.motionSnapshot
        let progress = deltaTime / duration
        let first = 6 * progress * (1 - progress) / duration
        let second = 6 * (1 - 2 * progress) / (duration * duration)
        let expectedTargetVelocity = targetDelta * first
        let expectedTargetAcceleration = targetDelta * second
        let expectedDistanceVelocity = distanceDelta * first
        let expectedDistanceAcceleration = distanceDelta * second

        assertEqual(snapshot.targetVelocity, expectedTargetVelocity, accuracy: 1e-4)
        assertEqual(snapshot.targetAcceleration, expectedTargetAcceleration, accuracy: 1e-3)
        XCTAssertEqual(snapshot.distanceVelocity, expectedDistanceVelocity, accuracy: 1e-4)
        XCTAssertEqual(snapshot.distanceAcceleration, expectedDistanceAcceleration, accuracy: 1e-3)
        assertEqual(
            snapshot.cameraVelocity,
            expectedTargetVelocity + Vector3(0, 0, expectedDistanceVelocity),
            accuracy: 1e-4
        )
        assertEqual(
            snapshot.cameraAcceleration,
            expectedTargetAcceleration + Vector3(0, 0, expectedDistanceAcceleration),
            accuracy: 1e-3
        )
        resetInput()
    }

    @MainActor
    func testMotionSnapshotSuppressesOutwardPitchMomentumAtClamp() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(
                target: .zero,
                distance: 5,
                yaw: 0,
                pitch: 0.1,
                minPitch: -0.1,
                maxPitch: 0.1,
                orbitSensitivity: 1
            )
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(0, 1))
        controller.update(deltaTime: 1.0 / 60.0)

        let snapshot = controller.motionSnapshot
        XCTAssertEqual(snapshot.pitch, 0.1, accuracy: 1e-6)
        XCTAssertEqual(snapshot.pitchVelocity, 0, accuracy: 1e-6)
        XCTAssertEqual(snapshot.pitchAcceleration, 0, accuracy: 1e-6)
        assertEqual(snapshot.cameraVelocity, .zero)
        assertEqual(snapshot.cameraAcceleration, .zero)
        XCTAssertFalse(snapshot.hasMotion)
        resetInput()
    }

    @MainActor
    func testMotionSnapshotIsStationaryForReducedMotionInput() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 5, orbitSensitivity: 1),
            motionSettings: .reduced
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(1, 1))
        controller.update(deltaTime: 1.0 / 60.0)

        let snapshot = controller.motionSnapshot
        assertEqual(snapshot.targetVelocity, .zero)
        assertEqual(snapshot.targetAcceleration, .zero)
        assertEqual(snapshot.cameraVelocity, .zero)
        assertEqual(snapshot.cameraAcceleration, .zero)
        XCTAssertEqual(snapshot.distanceVelocity, 0)
        XCTAssertEqual(snapshot.distanceAcceleration, 0)
        XCTAssertEqual(snapshot.yawVelocity, 0)
        XCTAssertEqual(snapshot.yawAcceleration, 0)
        XCTAssertEqual(snapshot.pitchVelocity, 0)
        XCTAssertEqual(snapshot.pitchAcceleration, 0)
        XCTAssertFalse(snapshot.hasMotion)
        resetInput()
    }

    @MainActor
    func testMotionSnapshotDoesNotConsumePendingInput() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: .zero, distance: 10, orbitSensitivity: 0.1, zoomSensitivity: 0.1)
        )
        let node = Node(name: "Camera")
        node.addComponent(controller)

        Input.shared.setLeftMouseButtonPressed(true)
        Input.shared.setMouseDelta(Vector2(2, 0))
        Input.shared.addScrollDelta(1)

        let beforeUpdate = controller.motionSnapshot
        XCTAssertFalse(beforeUpdate.hasMotion)
        XCTAssertEqual(beforeUpdate.yaw, 0, accuracy: 1e-6)
        XCTAssertEqual(beforeUpdate.distance, 10, accuracy: 1e-6)

        controller.update(deltaTime: 1.0 / 60.0)

        XCTAssertLessThan(controller.rig.yaw, 0, "the queued drag must survive the snapshot read")
        XCTAssertLessThan(controller.rig.distance, 10, "the queued scroll must survive the snapshot read")
        XCTAssertTrue(controller.motionSnapshot.hasMotion)
        resetInput()
    }

    @MainActor
    func testMotionSnapshotKeepsDegenerateLogDistanceFinite() {
        resetInput()
        let controller = OrbitCameraControllerComponent(
            rig: OrbitCameraRig(target: Vector3(2, 3, 4), distance: 0, minDistance: 0, maxDistance: 10),
            motionSettings: .reduced
        )

        let snapshot = controller.motionSnapshot

        XCTAssertTrue(snapshot.logDistance.isFinite)
        XCTAssertEqual(snapshot.logDistance, log(1e-6 as Float), accuracy: 1e-5)
        XCTAssertEqual(snapshot.logDistanceVelocity, 0)
        XCTAssertEqual(snapshot.logDistanceAcceleration, 0)
        assertEqual(snapshot.cameraPosition, Vector3(2, 3, 4))
        assertEqual(snapshot.cameraVelocity, .zero)
        assertEqual(snapshot.cameraAcceleration, .zero)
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
