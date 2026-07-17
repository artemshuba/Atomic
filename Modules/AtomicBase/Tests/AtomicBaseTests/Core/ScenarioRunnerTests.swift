import XCTest
@testable import AtomicBase

final class ScenarioRunnerTests: XCTestCase {
    @MainActor
    private func makeProbes(root: Node) -> TelemetryProbeRegistry {
        let registry = TelemetryProbeRegistry()
        registry.register(TelemetryProbes.nodeWorldPosition("pos", node: root))
        registry.register(ClosureTelemetryProbe(id: "pos.x") { [weak root] _ in
            guard let root else { return nil }
            return .double(Double(root.worldPosition.x))
        })
        return registry
    }

    // MARK: - Preflight

    @MainActor
    func testPreflightFailsOnUnknownProbeAndCommandListingAvailable() {
        let scene = Scene()
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: scene.root))
        let steps: [ScenarioStep] = [
            .assert(id: "a", probeID: "unknown.probe", .exists),
            .command(name: "unknownCommand", arguments: ScenarioCommandArguments()),
        ]

        XCTAssertThrowsError(try runner.run(steps)) { error in
            guard let preflight = error as? ScenarioPreflightError else {
                return XCTFail("expected ScenarioPreflightError, got \(error)")
            }
            XCTAssertEqual(preflight.missingProbes, ["unknown.probe"])
            XCTAssertEqual(preflight.missingCommands, ["unknownCommand"])
            XCTAssertTrue(preflight.availableProbes.contains("pos"))
            XCTAssertTrue(preflight.availableProbes.contains("pos.x"))
        }
    }

    // MARK: - Input-driven pass

    @MainActor
    func testInputDrivenRunPassesAssertion() throws {
        let scene = Scene()
        let mover = InputMoverComponent()
        mover.target = scene.root
        scene.root.addComponent(mover)
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: scene.root))

        let result = try runner.run([
            .advance(ticks: 10, perTickMouseDelta: Vector2(3, 0)),
            .assert(id: "moved", probeID: "pos.x", .greaterThan(25)),
        ])

        XCTAssertEqual(result.status, .passed)
        XCTAssertEqual(result.ticksExecuted, 10)
        XCTAssertEqual(result.assertions.count, 1)
        XCTAssertTrue(result.assertions[0].passed)
        XCTAssertEqual(result.assertions[0].observed, .double(30))
    }

    // MARK: - Invariants

    @MainActor
    func testTeleportInvariantAbortsRunAndSkipsRemainingSteps() throws {
        let scene = Scene()
        let root = scene.root
        let mover = AutoMoverComponent()
        mover.target = root
        root.addComponent(mover)
        let commands = ScenarioCommandRegistry()
        commands.register("teleport") { args in
            root.position = Vector3(Float(args.double("x") ?? 0), 0, 0)
        }
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: root), commands: commands)

        let result = try runner.run([
            .beginInvariant(id: "no-teleport", probeID: "pos", .maxStepDelta(5), abortOnViolation: true),
            .advance(ticks: 5),                                                     // smooth +2/tick
            .command(name: "teleport", arguments: ScenarioCommandArguments(["x": .double(1000)])),
            .advance(ticks: 1),                                                     // jump → violation → abort
            .advance(ticks: 10),                                                    // skipped
            .assert(id: "never", probeID: "pos.x", .greaterThan(0)),               // skipped
        ])

        XCTAssertEqual(result.status, .failed)
        XCTAssertTrue(result.aborted)
        XCTAssertEqual(result.invariantViolations.count, 1)
        XCTAssertEqual(result.invariantViolations[0].id, "no-teleport")
        XCTAssertEqual(result.ticksExecuted, 6, "aborts on the jump tick, before the trailing advance")
        XCTAssertTrue(result.assertions.isEmpty, "steps after an abort are not executed")
    }

    @MainActor
    func testInvariantWithoutAbortRecordsViolationButRunContinues() throws {
        let scene = Scene()
        let root = scene.root
        let mover = AutoMoverComponent()
        mover.target = root
        root.addComponent(mover)
        let commands = ScenarioCommandRegistry()
        commands.register("teleport") { args in
            root.position = Vector3(Float(args.double("x") ?? 0), 0, 0)
        }
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: root), commands: commands)

        let result = try runner.run([
            .beginInvariant(id: "no-teleport", probeID: "pos", .maxStepDelta(5), abortOnViolation: false),
            .advance(ticks: 3),
            .command(name: "teleport", arguments: ScenarioCommandArguments(["x": .double(1000)])),
            .advance(ticks: 2),
            .assert(id: "moved-far", probeID: "pos.x", .greaterThan(500)),
        ])

        // The assertion itself passes, but the run fails because the invariant was violated.
        XCTAssertEqual(result.status, .failed)
        XCTAssertFalse(result.aborted)
        XCTAssertGreaterThanOrEqual(result.invariantViolations.count, 1)
        XCTAssertEqual(result.ticksExecuted, 5)
        XCTAssertEqual(result.assertions.count, 1)
        XCTAssertTrue(result.assertions[0].passed)
    }

    @MainActor
    func testCommandInjectedNaNViolatesIsFiniteInvariant() throws {
        let scene = Scene()
        let root = scene.root
        let commands = ScenarioCommandRegistry()
        commands.register("corrupt") { _ in
            root.position = Vector3(.nan, 0, 0)
        }
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: root), commands: commands)

        let result = try runner.run([
            .beginInvariant(id: "finite", probeID: "pos", .isFinite),
            .advance(ticks: 3),
            .command(name: "corrupt", arguments: ScenarioCommandArguments()),
            .advance(ticks: 1),
        ])

        XCTAssertEqual(result.status, .failed)
        XCTAssertEqual(result.invariantViolations.count, 1)
        XCTAssertEqual(result.invariantViolations[0].id, "finite")
        XCTAssertFalse(result.invariantViolations[0].observed.isFinite)
    }

    // MARK: - Waits

    @MainActor
    func testWaitResolvesWhenPredicateHolds() throws {
        let scene = Scene()
        let mover = AutoMoverComponent()
        mover.speedX = 1
        mover.target = scene.root
        scene.root.addComponent(mover)
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: scene.root))

        let result = try runner.run([
            .wait(probeID: "pos.x", until: .greaterThan(9.5), timeoutTicks: 100),
        ])

        XCTAssertEqual(result.status, .passed)
        XCTAssertEqual(result.waits.count, 1)
        XCTAssertTrue(result.waits[0].resolved)
        XCTAssertEqual(result.waits[0].ticks, 10, "x reaches 10 (> 9.5) on the 10th tick")
    }

    @MainActor
    func testWaitTimesOutAndFailsRun() throws {
        let scene = Scene()
        let mover = AutoMoverComponent()
        mover.speedX = 1
        mover.target = scene.root
        scene.root.addComponent(mover)
        let runner = ScenarioRunner(steppable: scene, probes: makeProbes(root: scene.root))

        let result = try runner.run([
            .wait(probeID: "pos.x", until: .greaterThan(10000), timeoutTicks: 20),
        ])

        XCTAssertEqual(result.status, .failed)
        XCTAssertEqual(result.waits.count, 1)
        XCTAssertFalse(result.waits[0].resolved)
        XCTAssertEqual(result.waits[0].ticks, 20)
        XCTAssertEqual(result.ticksExecuted, 20)
    }
}

/// Moves `target` along +X by consumed horizontal mouse motion each fixed step (pull model).
@MainActor
private final class InputMoverComponent: Component {
    weak var node: Node?
    weak var target: Node?

    func update(deltaTime: Float) {
        guard let target else { return }
        let dx = Input.shared.getMouseDelta().x
        guard dx != 0 else { return }
        target.position = Vector3(target.position.x + dx, target.position.y, target.position.z)
    }
}

/// Moves `target` along +X by a fixed speed each step, independent of input (for wait tests).
@MainActor
private final class AutoMoverComponent: Component {
    weak var node: Node?
    weak var target: Node?
    var speedX: Float = 2

    func update(deltaTime: Float) {
        guard let target else { return }
        target.position = Vector3(target.position.x + speedX, target.position.y, target.position.z)
    }
}
