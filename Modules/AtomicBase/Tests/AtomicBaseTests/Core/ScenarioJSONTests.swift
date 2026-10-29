import XCTest
@testable import AtomicBase

final class ScenarioJSONTests: XCTestCase {
    private func decode(_ json: String) throws -> ScenarioScript {
        try ScenarioScriptDecoder.decode(Data(json.utf8))
    }

    // MARK: - Script decoding

    func testDecodeRepresentativeScript() throws {
        let json = """
        {
          "schema": "atomic.scenario-script",
          "schemaVersion": { "major": 1, "minor": 0 },
          "ticksPerSecond": 60,
          "requires": { "commands": ["spawnAt"], "probes": ["pos", "engine.camera.position"] },
          "steps": [
            { "command": { "name": "spawnAt", "args": { "point": "start", "count": 3, "at": [1, 2, 3] } } },
            { "invariant": { "id": "cam-finite", "probe": "engine.camera.position", "isFinite": true } },
            { "invariant": { "id": "cam-no-teleport", "probe": "engine.camera.position", "maxStepDelta": 2.0 } },
            { "input": { "keyDown": "w" } },
            { "advance": { "ticks": 90, "perTick": { "mouseDelta": [4, 0] } } },
            { "input": { "keyUp": "w" } },
            { "input": { "mouseButtonDown": "left" } },
            { "advance": { "ticks": 6 } },
            { "input": { "mouseButtonUp": "left" } },
            { "wait": { "probe": "pos", "insideBox": { "min": [80, 0, -12], "max": [96, 8, 4] }, "timeoutTicks": 1200 } },
            { "assert": { "id": "alive", "probe": "pos", "greaterThan": 0 } },
            { "invariantEnd": { "id": "cam-finite" } }
          ]
        }
        """
        let script = try decode(json)

        XCTAssertEqual(script.ticksPerSecond, 60)
        XCTAssertEqual(script.fixedDelta, 1.0 / 60.0)
        XCTAssertEqual(script.requiredCommands, ["spawnAt"])
        XCTAssertEqual(script.requiredProbes, ["pos", "engine.camera.position"])
        XCTAssertEqual(script.steps.count, 12)

        guard case .command(let name, let args) = script.steps[0] else { return XCTFail("step 0 should be a command") }
        XCTAssertEqual(name, "spawnAt")
        XCTAssertEqual(args.string("point"), "start")
        XCTAssertEqual(args.int("count"), 3)
        XCTAssertEqual(args.vector("at"), [1, 2, 3])

        guard case .beginInvariant(_, let p1, let pred1, _) = script.steps[1] else { return XCTFail("step 1") }
        XCTAssertEqual(p1, "engine.camera.position")
        XCTAssertEqual(pred1, .isFinite)

        guard case .beginInvariant(_, _, let pred2, _) = script.steps[2] else { return XCTFail("step 2") }
        XCTAssertEqual(pred2, .maxStepDelta(2.0))

        guard case .keyDown(let key) = script.steps[3] else { return XCTFail("step 3") }
        XCTAssertEqual(key, KeyCode.w)

        guard case .advance(let ticks, let mouse, let scroll) = script.steps[4] else { return XCTFail("step 4") }
        XCTAssertEqual(ticks, 90)
        XCTAssertEqual(mouse, Vector2(4, 0))
        XCTAssertNil(scroll)

        guard case .mouseButton(let button, let pressed) = script.steps[6] else { return XCTFail("step 6") }
        XCTAssertEqual(button, .left)
        XCTAssertTrue(pressed)

        guard case .wait(let probe, let waitPred, let timeout) = script.steps[9] else { return XCTFail("step 9") }
        XCTAssertEqual(probe, "pos")
        XCTAssertEqual(timeout, 1200)
        XCTAssertEqual(waitPred, .insideBox(min: [80, 0, -12], max: [96, 8, 4]))

        guard case .assert(let id, _, let assertPred) = script.steps[10] else { return XCTFail("step 10") }
        XCTAssertEqual(id, "alive")
        XCTAssertEqual(assertPred, .greaterThan(0))

        guard case .endInvariant(let endID) = script.steps[11] else { return XCTFail("step 11") }
        XCTAssertEqual(endID, "cam-finite")
    }

    func testDecodePointerLockedInputOperation() throws {
        let script = try decode("""
        { "steps": [ { "input": { "pointerLocked": true } }, { "input": { "pointerLocked": false } } ] }
        """)

        XCTAssertEqual(script.steps.count, 2)
        guard case .pointerLocked(let first) = script.steps[0] else { return XCTFail("step 0 should lock") }
        guard case .pointerLocked(let second) = script.steps[1] else { return XCTFail("step 1 should unlock") }
        XCTAssertTrue(first)
        XCTAssertFalse(second)
    }

    func testDecodeRejectsNonBooleanPointerLocked() {
        let json = """
        { "steps": [ { "advance": { "ticks": 1 } }, { "input": { "pointerLocked": 1 } } ] }
        """
        XCTAssertThrowsError(try decode(json)) { error in
            guard case ScenarioScriptError.invalidValue(let index, _) = error else {
                return XCTFail("expected invalidValue, got \(error)")
            }
            XCTAssertEqual(index, 1)
        }
    }

    func testDecodeRejectsCaptureStepAsUnsupported() {
        let json = """
        { "steps": [ { "capture": { "id": "x", "kind": "world" } } ] }
        """
        XCTAssertThrowsError(try decode(json)) { error in
            guard case ScenarioScriptError.unsupportedStep(let index, let kind, _) = error else {
                return XCTFail("expected unsupportedStep, got \(error)")
            }
            XCTAssertEqual(index, 0)
            XCTAssertEqual(kind, "capture")
        }
    }

    func testDecodeRejectsUnknownStepKind() {
        let json = """
        { "steps": [ { "frobnicate": {} } ] }
        """
        XCTAssertThrowsError(try decode(json)) { error in
            guard case ScenarioScriptError.unknownStepKind(_, let kind) = error else {
                return XCTFail("expected unknownStepKind, got \(error)")
            }
            XCTAssertEqual(kind, "frobnicate")
        }
    }

    func testDecodeRejectsMultiplePredicateKeys() {
        let json = """
        { "steps": [ { "assert": { "id": "a", "probe": "p", "greaterThan": 1, "lessThan": 5 } } ] }
        """
        XCTAssertThrowsError(try decode(json)) { error in
            guard case ScenarioScriptError.malformedPredicate = error else {
                return XCTFail("expected malformedPredicate, got \(error)")
            }
        }
    }

    func testDecodeRejectsIncompatibleSchemaMajor() {
        let json = """
        { "schemaVersion": { "major": 2, "minor": 0 }, "steps": [] }
        """
        XCTAssertThrowsError(try decode(json)) { error in
            guard case ScenarioScriptError.incompatibleSchemaMajor(let major) = error else {
                return XCTFail("expected incompatibleSchemaMajor, got \(error)")
            }
            XCTAssertEqual(major, 2)
        }
    }

    func testDecodeRejectsUnknownKeyName() {
        let json = """
        { "steps": [ { "input": { "keyDown": "hyperspace" } } ] }
        """
        XCTAssertThrowsError(try decode(json)) { error in
            guard case ScenarioScriptError.unknownKeyName(_, let name) = error else {
                return XCTFail("expected unknownKeyName, got \(error)")
            }
            XCTAssertEqual(name, "hyperspace")
        }
    }

    // MARK: - DiagnosticValue JSON mapping

    func testDiagnosticValueFromJSON() throws {
        XCTAssertEqual(try DiagnosticValue.fromJSON(true), .bool(true))
        XCTAssertEqual(try DiagnosticValue.fromJSON(5), .int(5))
        XCTAssertEqual(try DiagnosticValue.fromJSON(5.5), .double(5.5))
        XCTAssertEqual(try DiagnosticValue.fromJSON("x"), .string("x"))
        XCTAssertEqual(try DiagnosticValue.fromJSON([1, 2, 3]), .vector([1, 2, 3]))
        XCTAssertEqual(try DiagnosticValue.fromJSON(NSNull()), .unavailable)
    }

    func testDiagnosticValueJSONEncodesNonFiniteAsNull() {
        XCTAssertTrue(DiagnosticValue.double(.nan).jsonValue is NSNull)
        XCTAssertTrue(DiagnosticValue.unavailable.jsonValue is NSNull)
        let vector = DiagnosticValue.vector([1, .infinity, 3]).jsonValue as? [Any]
        XCTAssertEqual(vector?.count, 3)
        XCTAssertTrue(vector?[1] is NSNull)
    }

    // MARK: - Result encoding

    func testResultEncodesToSchemaWithNonFiniteAsNull() throws {
        let result = ScenarioResult(
            status: .failed,
            ticksExecuted: 5,
            assertions: [ScenarioAssertionResult(id: "a", probeID: "p", passed: false, tick: 3, observed: .vector([1, .nan, 3]))],
            invariantViolations: [],
            waits: [ScenarioWaitOutcome(probeID: "p", resolved: false, ticks: 20, lastObserved: .double(7))],
            aborted: false
        )
        let data = try ScenarioResultEncoder.encode(result, tracePath: "trace.ndjson")
        let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])

        XCTAssertEqual(object["schema"] as? String, "atomic.scenario-result")
        XCTAssertEqual(object["status"] as? String, "failed")
        XCTAssertEqual(object["ticksExecuted"] as? Int, 5)
        XCTAssertEqual(object["trace"] as? String, "trace.ndjson")

        let assertions = try XCTUnwrap(object["assertions"] as? [[String: Any]])
        XCTAssertEqual(assertions[0]["status"] as? String, "failed")
        let observed = try XCTUnwrap(assertions[0]["observed"] as? [Any])
        XCTAssertTrue(observed[1] is NSNull, "NaN component encodes as null")

        let waits = try XCTUnwrap(object["waits"] as? [[String: Any]])
        XCTAssertEqual(waits[0]["status"] as? String, "timedOut")
    }

    // MARK: - End to end

    @MainActor
    func testDecodeRunEncodeEndToEnd() throws {
        let json = """
        {
          "schema": "atomic.scenario-script",
          "schemaVersion": { "major": 1, "minor": 0 },
          "ticksPerSecond": 60,
          "steps": [
            { "advance": { "ticks": 10, "perTick": { "mouseDelta": [3, 0] } } },
            { "assert": { "id": "moved", "probe": "pos.x", "greaterThan": 25 } }
          ]
        }
        """
        let script = try decode(json)

        let scene = Scene()
        let mover = InputMoverComponent()
        mover.target = scene.root
        scene.root.addComponent(mover)
        let registry = TelemetryProbeRegistry()
        registry.register(ClosureTelemetryProbe(id: "pos.x") { [weak root = scene.root] _ in
            guard let root else { return nil }
            return .double(Double(root.worldPosition.x))
        })
        let runner = ScenarioRunner(steppable: scene, probes: registry, fixedDelta: script.fixedDelta ?? 1.0 / 60.0)

        let result = try runner.run(script.steps)
        XCTAssertEqual(result.status, .passed)

        let data = try ScenarioResultEncoder.encode(result)
        let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["status"] as? String, "passed")
        XCTAssertEqual(object["ticksExecuted"] as? Int, 10)
        let assertions = try XCTUnwrap(object["assertions"] as? [[String: Any]])
        XCTAssertEqual(assertions[0]["status"] as? String, "passed")
        XCTAssertEqual((assertions[0]["observed"] as? NSNumber)?.doubleValue, 30)
    }
}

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
