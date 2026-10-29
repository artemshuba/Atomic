import XCTest
@testable import AtomicBase

final class ScenarioSessionTests: XCTestCase {
    @MainActor
    private func makeProbes(scene: Scene) -> TelemetryProbeRegistry {
        let registry = TelemetryProbeRegistry()
        registry.register(TelemetryProbes.nodeWorldPosition("target", in: scene, named: "target"))
        registry.register(TelemetryProbes.nodeWorldPosition("chaser", in: scene, named: "chaser"))
        return registry
    }

    @MainActor
    func testBaselineObservationBeforeAnyStep() {
        let scene = Scene()
        let target = Node(name: "target")
        target.position = Vector3(3, 0, 0)
        scene.root.addChild(target)
        let session = ScenarioSession(steppable: scene, probes: makeProbes(scene: scene))

        XCTAssertEqual(session.frameIndex, 0)
        XCTAssertEqual(session.observation.vector("target"), [3, 0, 0])
        XCTAssertEqual(session.trace.records.count, 1, "tick-0 baseline recorded")
    }

    @MainActor
    func testStepAppliesInputAndAdvances() {
        let scene = Scene()
        let chaser = Node(name: "chaser")
        scene.root.addChild(chaser)
        let mover = InputMoverComponent()
        mover.target = chaser
        chaser.addComponent(mover)
        let session = ScenarioSession(steppable: scene, probes: makeProbes(scene: scene))

        session.step(applying: [.mouseDelta(Vector2(4, 0))], ticks: 3)

        XCTAssertEqual(session.frameIndex, 3)
        // 4 units contributed on each of 3 ticks (position is a vector probe).
        XCTAssertEqual(session.observation.vector("chaser"), [12, 0, 0])
        XCTAssertEqual(session.trace.records.count, 4, "baseline + 3 ticks")
    }

    /// Applied input, pointer lock included, reaches a controller bound to a viewport scope.
    @MainActor
    func testStepWritesTheSuppliedScopeIncludingPointerLock() {
        Input.shared.releaseAllInputs()
        let scope = Input()
        let scene = Scene()
        let chaser = Node(name: "chaser")
        scene.root.addChild(chaser)
        let look = InputMoverComponent()
        look.target = chaser
        look.input = scope
        look.requiresPointerLock = true
        chaser.addComponent(look)
        let session = ScenarioSession(steppable: scene, probes: makeProbes(scene: scene), input: scope)

        session.step(applying: [.mouseDelta(Vector2(4, 0))], ticks: 2)
        XCTAssertEqual(session.observation.vector("chaser"), [0, 0, 0], "an unlocked look ignores motion")

        session.step(applying: [.pointerLocked(true), .mouseDelta(Vector2(4, 0))], ticks: 3)
        XCTAssertEqual(session.observation.vector("chaser"), [12, 0, 0])
        XCTAssertTrue(scope.isPointerLocked)
        XCTAssertFalse(Input.shared.isPointerLocked, "the shared scope is untouched")

        session.releaseAllInput()
        XCTAssertFalse(scope.isPointerLocked)
    }

    /// The flagship: a static script cannot hit a moving target, but a closed loop can — the caller
    /// computes each input from the position it just observed.
    @MainActor
    func testClosedLoopTracksAMovingTarget() {
        let scene = Scene()
        let target = Node(name: "target")
        scene.root.addChild(target)
        let targetMover = AutoMoverComponent()
        targetMover.target = target
        targetMover.speedX = 1 // the target drifts +1 unit per tick, forever
        target.addComponent(targetMover)

        let chaser = Node(name: "chaser")
        scene.root.addChild(chaser)
        let chaserMover = InputMoverComponent()
        chaserMover.target = chaser
        chaser.addComponent(chaserMover)

        let session = ScenarioSession(steppable: scene, probes: makeProbes(scene: scene))

        // Feedback loop: steer the chaser toward the target's live position each tick. The
        // chaser can move up to 2 units/tick (faster than the target), so it closes and tracks.
        for _ in 0..<200 {
            guard let t = session.observation.vector("target")?.first,
                  let c = session.observation.vector("chaser")?.first else { break }
            let correction = max(-2, min(2, t - c))
            session.step(applying: [.mouseDelta(Vector2(Float(correction), 0))])
        }

        let targetX = try! XCTUnwrap(session.observation.vector("target")?.first)
        let chaserX = try! XCTUnwrap(session.observation.vector("chaser")?.first)
        XCTAssertGreaterThan(targetX, 100, "the target really moved far (no trivial pass at the origin)")
        XCTAssertLessThan(abs(targetX - chaserX), 2, "closed-loop control keeps the chaser locked onto the moving target")
    }

    @MainActor
    func testDispatchRunsHostCommand() throws {
        let scene = Scene()
        let target = Node(name: "target")
        scene.root.addChild(target)
        let commands = ScenarioCommandRegistry()
        commands.register("teleport") { args in
            target.position = Vector3(Float(args.double("x") ?? 0), 0, 0)
        }
        let session = ScenarioSession(steppable: scene, probes: makeProbes(scene: scene), commands: commands)

        try session.dispatch(command: "teleport", arguments: ScenarioCommandArguments(["x": .double(42)]))
        session.step()

        XCTAssertNil(session.observation.double("target"), "a vector probe is not a scalar")
        XCTAssertEqual(session.observation.vector("target"), [42, 0, 0])
    }
}

/// Moves `target` along +X by consumed horizontal mouse motion each fixed step.
@MainActor
private final class InputMoverComponent: Component {
    weak var node: Node?
    weak var target: Node?
    /// The scope read each step.
    var input: Input = .shared
    /// Applies motion only while the scope reports pointer lock (first-person look gating); motion
    /// is still drained while unlocked.
    var requiresPointerLock = false

    func update(deltaTime: Float) {
        guard let target else { return }
        let dx = input.getMouseDelta().x
        guard dx != 0, !requiresPointerLock || input.isPointerLocked else { return }
        target.position = Vector3(target.position.x + dx, target.position.y, target.position.z)
    }
}

/// Moves `target` along +X by a fixed speed each step, independent of input.
@MainActor
private final class AutoMoverComponent: Component {
    weak var node: Node?
    weak var target: Node?
    var speedX: Float = 1

    func update(deltaTime: Float) {
        guard let target else { return }
        target.position = Vector3(target.position.x + speedX, target.position.y, target.position.z)
    }
}
