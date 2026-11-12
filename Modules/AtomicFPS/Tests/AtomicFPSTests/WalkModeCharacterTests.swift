import AtomicBase
import AtomicFPS
import AtomicGravity
import XCTest

/// Walk mode driving a `CharacterControllerComponent`: the layout a host builds (a body node at the
/// feet with the character controller, a camera child at eye height with the first-person
/// controller), stepped through `Scene.update` like any host.
@MainActor
final class WalkModeCharacterTests: XCTestCase {
    private static let speed: Float = 4
    private static let step: Float = 1.0 / 60.0

    func testHoldingWForTwoSecondsWalksTheExpectedDistanceAndStaysGrounded() throws {
        let rig = WalkingRig()
        let probes = TelemetryProbeRegistry()
        probes.register(TelemetryProbes.nodeWorldPosition("body.position", node: rig.body))
        probes.register(TelemetryProbes.nodeWorldPosition("eye.position", node: rig.eye))
        probes.register(ClosureTelemetryProbe(id: "body.grounded") { [character = rig.character] _ in
            .bool(character.isGrounded)
        })
        let runner = ScenarioRunner(steppable: rig.scene, probes: probes, input: rig.input)
        let perStep = Double(Self.speed * Self.step)

        let result = try runner.run([
            .advance(ticks: 2),
            .beginInvariant(id: "grounded", probeID: "body.grounded", .equalsBool(true)),
            .beginInvariant(id: "no-teleport", probeID: "body.position", .maxStepDelta(perStep + 1e-4)),
            .beginInvariant(id: "finite", probeID: "body.position", .isFinite),
            .keyDown(KeyCode.w),
            .advance(ticks: 120),
            // The intent published on a step moves the character on the next one, so after 120 W
            // steps it has walked 119 of them.
            .assert(id: "latency", probeID: "body.position", .distanceTo(point: [0, 0.01, -119 * perStep], max: 1e-3)),
            .keyUp(KeyCode.w),
            .advance(ticks: 1),
            .assert(id: "two-seconds", probeID: "body.position", .distanceTo(point: [0, 0.01, -8], max: 1e-3)),
            .advance(ticks: 30),
            .assert(id: "stopped", probeID: "body.position", .distanceTo(point: [0, 0.01, -8], max: 1e-3)),
            .assert(id: "eye-follows", probeID: "eye.position", .distanceTo(point: [0, 1.61, -8], max: 1e-3))
        ])

        XCTAssertEqual(result.status, .passed, "\(result.assertions.filter { !$0.passed }) \(result.invariantViolations)")
        XCTAssertEqual(result.assertions.count, 4)
        XCTAssertTrue(result.invariantViolations.isEmpty)
        let summary = runner.trace.summary(for: "body.position")
        XCTAssertFalse(summary.hasNonFinite)
        XCTAssertEqual(summary.maxStepDelta ?? 0, perStep, accuracy: 1e-5)
    }

    func testWalkIntentFollowsTheHeadingAndJumpReachesTheCharacter() {
        let rig = WalkingRig(rig: FirstPersonCameraRig(yaw: -.pi / 2))
        let source = VirtualInputSource(input: rig.input)
        rig.step(2)

        // Yaw -π/2 looks along +x; W walks that way, and the body (not the eye) carries the move:
        // 30 intents, the last applied on the step after the key is released.
        source.keyDown(KeyCode.w)
        rig.step(30)
        source.keyUp(KeyCode.w)
        rig.step()
        XCTAssertEqual(rig.body.position.x, 2, accuracy: 1e-3)
        XCTAssertEqual(rig.body.position.z, 0, accuracy: 1e-4)
        XCTAssertEqual(rig.eye.position.x, 0, "the first-person controller never moves its own node in walk mode")

        source.keyDown(KeyCode.space)
        rig.step(2)
        XCTAssertFalse(rig.character.isGrounded, "the jump edge reached the character")
        var landings = 0
        var takeOffs = 0
        var wasGrounded = false
        rig.step(150) {
            if !wasGrounded, rig.character.isGrounded { landings += 1 }
            if wasGrounded, !rig.character.isGrounded { takeOffs += 1 }
            wasGrounded = rig.character.isGrounded
        }
        source.keyUp(KeyCode.space)
        XCTAssertEqual(landings, 1)
        XCTAssertEqual(takeOffs, 0, "a held jump key requests one jump")
    }

    func testLeavingWalkModeStopsTheCharacter() {
        let rig = WalkingRig()
        let source = VirtualInputSource(input: rig.input)
        rig.step(2)

        source.keyDown(KeyCode.w)
        rig.step(10)
        rig.controller.mode = .look
        rig.step(30)
        let stopped = rig.body.position
        rig.step(30)

        XCTAssertEqual(rig.character.movementIntent, .idle)
        XCTAssertEqual(rig.body.position, stopped, "the character got an idle intent when walk mode ended")
        // Ten walk intents: nine applied in walk mode, the tenth on the first look step.
        XCTAssertEqual(stopped.z, -10 * Self.speed * Self.step, accuracy: 1e-3)
    }

    func testFlyMovesTheSuspendedBodyAndKeepsTheEyeAboveTheFeet() {
        let rig = WalkingRig()
        let source = VirtualInputSource(input: rig.input)
        rig.step(2)
        rig.controller.mode = .fly

        source.keyDown(KeyCode.e)
        rig.step(60)
        source.keyUp(KeyCode.e)
        XCTAssertFalse(rig.character.isEnabled, "flying suspends the character")
        XCTAssertEqual(rig.body.position.y, 0.01 + 5, accuracy: 1e-3, "fly moved the body at 5 m/s")
        XCTAssertEqual(rig.eye.position, Vector3(0, 1.6, 0), "the eye keeps its offset above the feet")

        rig.step(60)
        XCTAssertEqual(rig.body.position.y, 0.01 + 5, accuracy: 1e-3, "no gravity while flying")
    }

    func testWalkAfterFlyingResumesWithTheCameraInPlace() {
        let rig = WalkingRig()
        let source = VirtualInputSource(input: rig.input)
        rig.step(2)
        rig.controller.mode = .fly
        source.keyDown(KeyCode.e)
        rig.step(30)
        source.keyUp(KeyCode.e)
        rig.step()
        let eyeInFlight = rig.eye.worldPosition

        rig.controller.mode = .walk
        rig.step()
        XCTAssertTrue(rig.character.isEnabled, "the first walk step resumes the character")
        XCTAssertEqual(rig.eye.worldPosition, eyeInFlight, "the switch does not move the camera")
        XCTAssertEqual(rig.character.velocity, .zero, "it resumes at rest")

        rig.step(120)
        XCTAssertTrue(rig.character.isGrounded)
        XCTAssertEqual(rig.body.position.y, 0.01, accuracy: 1e-3, "it fell back onto the ground")
        XCTAssertEqual(rig.eye.worldPosition.y, 1.61, accuracy: 1e-3)
    }

    func testLookAfterFlyingLeavesTheCharacterSuspendedUntilWalk() {
        let rig = WalkingRig()
        let source = VirtualInputSource(input: rig.input)
        rig.step(2)
        rig.controller.mode = .fly
        source.keyDown(KeyCode.e)
        rig.step(30)
        source.keyUp(KeyCode.e)

        rig.controller.mode = .look
        rig.step(30)
        XCTAssertFalse(rig.character.isEnabled)
        XCTAssertEqual(rig.body.position.y, 0.01 + 2.5, accuracy: 1e-3, "look neither moves nor drops the body")

        rig.controller.mode = .walk
        rig.step(120)
        XCTAssertTrue(rig.character.isEnabled)
        XCTAssertTrue(rig.character.isGrounded)
    }

    func testAViewerThatStartsFlyingSuspendsItsCharacterBeforeTheFirstStep() {
        // Feet exactly on the ground: an enabled character would settle 1 cm up on the first step.
        let rig = WalkingRig(mode: .fly, bodyHeight: 0)
        XCTAssertFalse(rig.character.isEnabled, "suspended on attach")

        // Walk on the very first step, before any fly step ran.
        rig.controller.mode = .walk
        rig.step()
        XCTAssertTrue(rig.character.isEnabled, "the first walk step resumes it")
        XCTAssertEqual(rig.body.position.y, 0, "no step moved it while suspended")
        rig.step(30)
        XCTAssertTrue(rig.character.isGrounded)
        XCTAssertEqual(rig.body.position.y, 0.01, accuracy: 1e-4)
    }

    func testSettingFlySuspendsAtOnce() {
        let rig = WalkingRig()
        rig.step(2)
        rig.controller.mode = .fly
        XCTAssertFalse(rig.character.isEnabled, "suspended before the next step runs")
    }

    func testWalkModeLeavesAHostDisabledCharacterAlone() {
        let rig = WalkingRig()
        rig.step(2)
        rig.character.isEnabled = false
        rig.step(10)
        XCTAssertFalse(rig.character.isEnabled, "only a character fly mode suspended is resumed")
    }

    func testAnExplicitCharacterControllerTakesPrecedence() {
        let rig = WalkingRig()
        let other = Node(name: "Other")
        other.position = Vector3(5, 0.01, 0)
        let otherCharacter = CharacterControllerComponent(acceleration: .infinity)
        other.addComponent(otherCharacter)
        rig.scene.root.addChild(other)
        rig.controller.characterController = otherCharacter
        let source = VirtualInputSource(input: rig.input)
        rig.step(2)

        source.keyDown(KeyCode.w)
        rig.step(16)

        XCTAssertEqual(rig.body.position.z, 0, accuracy: 1e-6, "the ancestor is not driven")
        XCTAssertEqual(other.position.z, -1, accuracy: 1e-3)
    }
}

/// A walking viewer on a ground plane: `body` (feet, character controller) with an `eye` child
/// 1.6 m up (first-person controller in walk mode), driven through a private `Input` scope.
@MainActor
private final class WalkingRig {
    let input = Input()
    let scene = Scene()
    let body = Node(name: "Body")
    let eye = Node(name: "Eye")
    let character = CharacterControllerComponent(walkSpeed: 4, acceleration: .infinity)
    let controller: FirstPersonControllerComponent

    init(rig: FirstPersonCameraRig = FirstPersonCameraRig(), mode: FirstPersonNavigationMode = .walk,
         bodyHeight: Float = 0.01) {
        let ground = Node(name: "Ground")
        ground.addComponent(ColliderComponent(shape: .plane()))
        scene.root.addChild(ground)

        body.position = Vector3(0, bodyHeight, 0)
        body.addComponent(character)
        controller = FirstPersonControllerComponent(rig: rig, mode: mode, lookActivation: .always, input: input)
        eye.position = Vector3(0, 1.6, 0)
        // Parented before the controller attaches, so a flying controller finds the character then.
        body.addChild(eye)
        eye.addComponent(controller)
        scene.root.addChild(body)
        scene.addSystem(CharacterControllerSystem())
    }

    func step(_ count: Int = 1, each: (() -> Void)? = nil) {
        for _ in 0..<count {
            scene.update(1.0 / 60.0)
            each?()
        }
    }
}
