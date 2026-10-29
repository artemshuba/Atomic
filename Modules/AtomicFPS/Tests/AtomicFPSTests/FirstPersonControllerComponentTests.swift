import AtomicBase
import AtomicFPS
import AtomicGravity
import XCTest

@MainActor
final class FirstPersonControllerComponentTests: XCTestCase {
    // MARK: - Look

    func testOrientationIsAppliedOnAttachBeforeTheFirstStep() {
        let harness = FirstPersonHarness(rig: FirstPersonCameraRig(yaw: .pi / 2), mode: .look)

        assertEqual(harness.node.forward, Vector3(-1, 0, 0))
    }

    func testMouseLookTurnsTheNodeByTheSensitivityScaledDelta() {
        let harness = FirstPersonHarness(mode: .look)

        harness.source.addMouseDelta(Vector2(100, -40))
        harness.step()

        XCTAssertEqual(harness.controller.rig.yaw, -0.25, accuracy: 1e-6)
        XCTAssertEqual(harness.controller.rig.pitch, 0.1, accuracy: 1e-6)
        assertEqual(harness.node.forward, harness.controller.rig.forward)
        assertEqual(harness.node.forward, Vector3(sin(0.25) * cos(0.1), sin(0.1), -cos(0.25) * cos(0.1)))
    }

    func testPitchClampsAtTheRigLimitThroughTheController() {
        let harness = FirstPersonHarness(rig: FirstPersonCameraRig(maxPitch: 1.2), mode: .look)

        harness.source.addMouseDelta(Vector2(0, -100_000))
        harness.step()
        XCTAssertEqual(harness.controller.rig.pitch, 1.2)
        XCTAssertEqual(harness.node.forward.y, sin(1.2), accuracy: 1e-5)

        harness.source.addMouseDelta(Vector2(0, -500))
        harness.step()
        XCTAssertEqual(harness.controller.rig.pitch, 1.2, "Pressing past the clamp holds the limit.")
    }

    func testYawWrapsThroughTheController() {
        let harness = FirstPersonHarness(rig: FirstPersonCameraRig(yaw: 3.0), mode: .look)

        // Mouse left turns left, i.e. increases yaw: 200 points × 0.0025 = 0.5 rad.
        harness.source.addMouseDelta(Vector2(-200, 0))
        harness.step()

        XCTAssertEqual(harness.controller.rig.yaw, 3.5 - 2 * .pi, accuracy: 1e-5)
        assertEqual(harness.node.forward, Vector3(-sin(3.5), 0, -cos(3.5)))
    }

    func testLookWhilePointerLockedDrainsMotionGatheredBeforeTheLock() {
        let harness = FirstPersonHarness(mode: .look, lookActivation: .whilePointerLocked)

        harness.source.addMouseDelta(Vector2(100, 0))
        harness.step()
        XCTAssertEqual(harness.controller.rig.yaw, 0, "Unlocked motion does not turn the view.")

        harness.source.setPointerLocked(true)
        harness.step()
        XCTAssertEqual(harness.controller.rig.yaw, 0, "Motion from before the lock was consumed, not deferred.")

        harness.source.addMouseDelta(Vector2(100, 0))
        harness.step()
        XCTAssertEqual(harness.controller.rig.yaw, -0.25, accuracy: 1e-6)

        harness.source.setPointerLocked(false)
        harness.source.addMouseDelta(Vector2(100, 0))
        harness.step()
        XCTAssertEqual(harness.controller.rig.yaw, -0.25, accuracy: 1e-6)
    }

    func testLookWhileMouseButtonHeldTurnsOnlyWithThatButton() {
        let harness = FirstPersonHarness(mode: .look, lookActivation: .whileMouseButtonHeld(.right))

        harness.source.setMouseButton(.left, pressed: true)
        harness.source.addMouseDelta(Vector2(100, 0))
        harness.step()
        XCTAssertEqual(harness.controller.rig.yaw, 0)

        harness.source.setMouseButton(.left, pressed: false)
        harness.source.setMouseButton(.right, pressed: true)
        harness.source.addMouseDelta(Vector2(100, 0))
        harness.step()
        XCTAssertEqual(harness.controller.rig.yaw, -0.25, accuracy: 1e-6)
    }

    func testLookModeIgnoresMovementKeysAndPublishesNoIntent() {
        let harness = FirstPersonHarness(mode: .look)
        var published = 0
        harness.controller.onMovementIntent = { _ in published += 1 }

        harness.hold([KeyCode.w, KeyCode.e, KeyCode.space], for: 30)

        XCTAssertEqual(harness.node.position, .zero)
        XCTAssertEqual(harness.controller.movementIntent, .idle)
        XCTAssertEqual(published, 0)
    }

    // MARK: - Fly

    func testFlyMovesTheExpectedDistanceForHeldForwardOverFixedSteps() {
        let harness = FirstPersonHarness(mode: .fly, flySpeed: 4)

        // 60 steps of 1/60 s at 4 units/s along -Z.
        harness.hold([KeyCode.w], for: 60)
        XCTAssertEqual(harness.node.position.x, 0)
        XCTAssertEqual(harness.node.position.y, 0)
        XCTAssertEqual(harness.node.position.z, -4, accuracy: 1e-4)

        harness.step(10)
        XCTAssertEqual(harness.node.position.z, -4, accuracy: 1e-4, "Released keys stop the flight at once.")

        harness.hold([KeyCode.s], for: 15)
        XCTAssertEqual(harness.node.position.z, -3, accuracy: 1e-4)
    }

    func testFlyDiagonalsAreNotFasterAndSprintScalesSpeed() {
        let harness = FirstPersonHarness(mode: .fly, flySpeed: 4, sprintMultiplier: 3)

        // Forward + right for 0.5 s covers 2 units along the diagonal.
        harness.hold([KeyCode.w, KeyCode.d], for: 30)
        let diagonal = Float(2) / sqrt(2)
        assertEqual(harness.node.position, Vector3(diagonal, 0, -diagonal), accuracy: 1e-4)

        harness.node.position = .zero
        harness.hold([KeyCode.a, KeyCode.shift], for: 30)
        assertEqual(harness.node.position, Vector3(-6, 0, 0), accuracy: 1e-4)
    }

    func testFlyFollowsTheFullViewDirectionAndWorldUp() {
        let pitch: Float = 0.3
        let harness = FirstPersonHarness(rig: FirstPersonCameraRig(yaw: .pi / 2, pitch: pitch), mode: .fly)

        // Facing -X and looking up: forward climbs with the view.
        harness.hold([KeyCode.w], for: 60)
        assertEqual(harness.node.position, Vector3(-4 * cos(pitch), 4 * sin(pitch), 0), accuracy: 1e-4)

        // Ascend is world up, whatever the pitch.
        harness.node.position = .zero
        harness.hold([KeyCode.e], for: 60)
        assertEqual(harness.node.position, Vector3(0, 4, 0), accuracy: 1e-4)

        harness.node.position = .zero
        harness.hold([KeyCode.q], for: 30)
        assertEqual(harness.node.position, Vector3(0, -2, 0), accuracy: 1e-4)
    }

    func testIdenticalScriptedInputGivesBitIdenticalTrajectories() {
        let first = scriptedFlightTrajectory(seed: 0x5EED)
        let second = scriptedFlightTrajectory(seed: 0x5EED)

        XCTAssertEqual(first.count, 600)
        XCTAssertEqual(first, second)
        XCTAssertNotEqual(first.last, first.first, "The script must actually move the viewer.")
    }

    // MARK: - Walk

    func testWalkPublishesTheIntentAndLeavesTheNodeUnmoved() {
        let harness = FirstPersonHarness(mode: .walk)
        let start = Vector3(1, 2, 3)
        harness.node.position = start
        var intents: [CharacterMovementIntent] = []
        harness.controller.onMovementIntent = { intents.append($0) }

        harness.hold([KeyCode.w, KeyCode.d, KeyCode.shift], for: 20)

        XCTAssertEqual(harness.node.position, start)
        XCTAssertEqual(intents.count, 20)
        let intent = harness.controller.movementIntent
        assertEqual(intent.direction, Vector3(1, 0, -1) / sqrt(2), accuracy: 1e-6)
        XCTAssertTrue(intent.isSprinting)
        XCTAssertFalse(intent.jumpRequested)
        XCTAssertEqual(intents.last, intent)

        harness.step()
        XCTAssertEqual(harness.controller.movementIntent, .idle, "Released keys publish a stop.")
        XCTAssertEqual(intents.count, 21)
        XCTAssertEqual(harness.node.position, start)
    }

    func testWalkDirectionFollowsTheHeadingAndIgnoresPitch() {
        let harness = FirstPersonHarness(rig: FirstPersonCameraRig(yaw: .pi / 2, pitch: 1.3), mode: .walk)

        harness.source.keyDown(KeyCode.w)
        harness.step()
        assertEqual(harness.controller.movementIntent.direction, Vector3(-1, 0, 0), accuracy: 1e-6)
        XCTAssertEqual(harness.controller.movementIntent.direction.length(), 1, accuracy: 1e-6)

        harness.source.keyUp(KeyCode.w)
        harness.source.keyDown(KeyCode.a)
        harness.step()
        assertEqual(harness.controller.movementIntent.direction, Vector3(0, 0, 1), accuracy: 1e-6)
    }

    func testWalkJumpIsRequestedOnlyOnTheStepTheKeyGoesDown() {
        let harness = FirstPersonHarness(mode: .walk)
        var requested: [Bool] = []
        var held: [Bool] = []
        harness.controller.onMovementIntent = {
            requested.append($0.jumpRequested)
            held.append($0.isJumpHeld)
        }

        harness.step()
        harness.hold([KeyCode.space], for: 3)
        harness.step()
        harness.hold([KeyCode.space], for: 1)

        XCTAssertEqual(requested, [false, true, false, false, false, true])
        XCTAssertEqual(held, [false, true, true, true, false, true])
    }

    func testEnteringWalkWithJumpHeldDoesNotJump() {
        let harness = FirstPersonHarness(mode: .fly)

        harness.source.keyDown(KeyCode.space)
        harness.step()
        harness.controller.mode = .walk
        harness.step()

        XCTAssertFalse(harness.controller.movementIntent.jumpRequested)
        XCTAssertTrue(harness.controller.movementIntent.isJumpHeld)
    }

    func testLeavingWalkResetsTheIntentToIdle() {
        let harness = FirstPersonHarness(mode: .walk)

        harness.source.keyDown(KeyCode.w)
        harness.step()
        XCTAssertTrue(harness.controller.movementIntent.isMoving)

        harness.controller.mode = .look
        harness.step()
        XCTAssertEqual(harness.controller.movementIntent, .idle)
    }

    // MARK: - Bindings

    func testCustomBindingsReplaceTheDefaults() {
        let bindings = FirstPersonKeyBindings(
            forward: [KeyCode.f],
            backward: [],
            left: [],
            right: [],
            ascend: [],
            descend: [],
            jump: [KeyCode.r],
            sprint: [KeyCode.c]
        )
        let harness = FirstPersonHarness(mode: .fly, keyBindings: bindings, flySpeed: 4, sprintMultiplier: 3)

        harness.hold([KeyCode.w, KeyCode.upArrow, KeyCode.space, KeyCode.shift], for: 30)
        XCTAssertEqual(harness.node.position, .zero, "Default keys no longer move the viewer.")

        harness.hold([KeyCode.f], for: 15)
        assertEqual(harness.node.position, Vector3(0, 0, -1), accuracy: 1e-4)

        harness.hold([KeyCode.f, KeyCode.c], for: 15)
        assertEqual(harness.node.position, Vector3(0, 0, -4), accuracy: 1e-4)

        harness.controller.mode = .walk
        harness.hold([KeyCode.space], for: 1)
        XCTAssertFalse(harness.controller.movementIntent.jumpRequested)
        harness.hold([KeyCode.r], for: 1)
        XCTAssertTrue(harness.controller.movementIntent.jumpRequested)
    }

    // MARK: - Helpers

    /// Flies a seeded script of held keys and mouse look for 600 steps and records the node's
    /// position and orientation bit patterns after every step.
    private func scriptedFlightTrajectory(seed: UInt64) -> [[UInt32]] {
        let harness = FirstPersonHarness(mode: .fly)
        var generator = ScriptedInputGenerator(seed: seed)
        let keys = [KeyCode.w, KeyCode.a, KeyCode.s, KeyCode.d, KeyCode.e, KeyCode.q, KeyCode.shift]
        var trajectory: [[UInt32]] = []
        for _ in 0..<600 {
            for key in keys {
                if generator.unit() < 0.4 {
                    harness.source.keyDown(key)
                } else {
                    harness.source.keyUp(key)
                }
            }
            harness.source.addMouseDelta(Vector2(generator.unit() * 40 - 20, generator.unit() * 40 - 20))
            harness.step()
            let position = harness.node.position
            let orientation = harness.node.orientation
            trajectory.append([position.x, position.y, position.z, orientation.x, orientation.y, orientation.z, orientation.w]
                .map(\.bitPattern))
        }
        return trajectory
    }
}
