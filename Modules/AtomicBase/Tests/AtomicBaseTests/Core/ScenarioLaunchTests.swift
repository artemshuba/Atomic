import XCTest
@testable import AtomicBase

final class ScenarioLaunchTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-scenario-\(ProcessInfo.processInfo.globallyUniqueString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    // MARK: - Environment parsing

    func testRequestedParsesEnvironment() {
        let request = ScenarioLaunch.requested(from: [
            "ATOMIC_SCENARIO_SCRIPT": "script.json",
            "ATOMIC_SCENARIO_RESULT": "result.json",
            "ATOMIC_SCENARIO_TRACE": "trace.ndjson",
        ])
        XCTAssertEqual(request, ScenarioLaunch.Request(scriptPath: "script.json", resultPath: "result.json", tracePath: "trace.ndjson"))
    }

    func testRequestedIsNilWhenScriptOrResultMissing() {
        XCTAssertNil(ScenarioLaunch.requested(from: ["ATOMIC_SCENARIO_SCRIPT": "s.json"]))
        XCTAssertNil(ScenarioLaunch.requested(from: [:]))
    }

    // MARK: - Trace writer

    @MainActor
    func testTraceWriterEmitsHeaderRecordsFooter() throws {
        let trace = TelemetryTrace()
        trace.record(tick: 0, values: ["a": .double(1), "b": .unavailable])
        trace.record(tick: 1, values: ["a": .double(2), "b": .double(9)])

        let data = try TelemetryTraceWriter.ndjsonData(trace)
        let lines = String(decoding: data, as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: true)
            .map { try! JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }

        XCTAssertEqual(lines.count, 4, "header + 2 records + footer")
        XCTAssertEqual(lines[0]["schema"] as? String, "atomic.trace")
        XCTAssertEqual(lines[0]["probes"] as? [String], ["a", "b"])
        XCTAssertEqual(lines[0]["ticks"] as? Int, 2)

        let record0 = try XCTUnwrap(lines[1]["probes"] as? [String: Any])
        XCTAssertEqual((record0["a"] as? NSNumber)?.doubleValue, 1)
        XCTAssertTrue(record0["b"] is NSNull, "unavailable probe encodes as null, never zero")

        let footer = try XCTUnwrap(lines[3]["summary"] as? [String: Any])
        let summaryA = try XCTUnwrap(footer["a"] as? [String: Any])
        XCTAssertEqual(summaryA["sampleCount"] as? Int, 2)
        XCTAssertEqual((summaryA["maxStepDelta"] as? NSNumber)?.doubleValue, 1)
    }

    // MARK: - Launch run

    @MainActor
    func testRunWritesPassingResultAndTraceFiles() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let scriptURL = dir.appendingPathComponent("script.json")
        let resultURL = dir.appendingPathComponent("result.json")
        let traceURL = dir.appendingPathComponent("trace.ndjson")

        let json = """
        {
          "schema": "atomic.scenario-script",
          "schemaVersion": { "major": 1, "minor": 0 },
          "ticksPerSecond": 60,
          "steps": [
            { "advance": { "ticks": 5, "perTick": { "mouseDelta": [2, 0] } } },
            { "assert": { "id": "moved", "probe": "pos.x", "greaterThan": 8 } }
          ]
        }
        """
        try Data(json.utf8).write(to: scriptURL)

        let scene = Scene()
        let mover = InputMoverComponent()
        mover.target = scene.root
        scene.root.addComponent(mover)
        let registry = TelemetryProbeRegistry()
        registry.register(ClosureTelemetryProbe(id: "pos.x") { [weak root = scene.root] _ in
            guard let root else { return nil }
            return .double(Double(root.worldPosition.x))
        })

        let request = ScenarioLaunch.Request(scriptPath: scriptURL.path, resultPath: resultURL.path, tracePath: traceURL.path)
        let code = ScenarioLaunch.run(request, steppable: scene, probes: registry)
        XCTAssertEqual(code, .passed)

        let resultObject = try JSONSerialization.jsonObject(with: Data(contentsOf: resultURL)) as? [String: Any]
        XCTAssertEqual(resultObject?["status"] as? String, "passed")
        XCTAssertEqual(resultObject?["trace"] as? String, traceURL.path)

        let traceText = try String(contentsOf: traceURL, encoding: .utf8)
        let traceLines = traceText.split(separator: "\n", omittingEmptySubsequences: true)
        XCTAssertEqual(traceLines.count, 1 + 6 + 1, "header + (baseline + 5 ticks) + footer")
        let header = try JSONSerialization.jsonObject(with: Data(traceLines[0].utf8)) as? [String: Any]
        XCTAssertEqual(header?["schema"] as? String, "atomic.trace")
    }

    @MainActor
    func testRunReturnsUnavailableAndWritesErrorOnMissingProbe() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let scriptURL = dir.appendingPathComponent("script.json")
        let resultURL = dir.appendingPathComponent("result.json")

        let json = """
        { "steps": [ { "assert": { "id": "x", "probe": "not.registered", "exists": true } } ] }
        """
        try Data(json.utf8).write(to: scriptURL)

        let request = ScenarioLaunch.Request(scriptPath: scriptURL.path, resultPath: resultURL.path, tracePath: nil)
        let code = ScenarioLaunch.run(request, steppable: Scene(), probes: TelemetryProbeRegistry())
        XCTAssertEqual(code, .unavailable)

        let resultObject = try JSONSerialization.jsonObject(with: Data(contentsOf: resultURL)) as? [String: Any]
        XCTAssertEqual(resultObject?["status"] as? String, "error")
        let error = resultObject?["error"] as? [String: Any]
        XCTAssertEqual(error?["code"] as? String, "preflightFailed")
    }

    @MainActor
    func testRunReturnsUsageOnUnreadableScript() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let request = ScenarioLaunch.Request(
            scriptPath: dir.appendingPathComponent("does-not-exist.json").path,
            resultPath: dir.appendingPathComponent("result.json").path,
            tracePath: nil
        )
        let code = ScenarioLaunch.run(request, steppable: Scene(), probes: TelemetryProbeRegistry())
        XCTAssertEqual(code, .usageOrSchema)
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
