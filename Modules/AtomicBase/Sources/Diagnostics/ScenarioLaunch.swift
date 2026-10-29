//
//  ScenarioLaunch.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// The env-driven launch contract that lets any host become scriptable with a few startup lines.
///
/// A host checks ``requested(from:)`` at startup; when the scenario environment is set it builds its
/// own scene, probes, and commands (its domain vocabulary), calls
/// ``run(_:steppable:probes:commands:input:defaultFixedDelta:)``, and exits with the returned code. The
/// engine supplies decoding, running, result/trace writing, and the exit-code mapping; the host
/// supplies meaning.
///
/// ```swift
/// if let request = ScenarioLaunch.requested() {
///     let code = ScenarioLaunch.run(request, steppable: scene, probes: probes, commands: commands)
///     exit(code.rawValue)
/// }
/// ```
public enum ScenarioLaunch {
    /// The resolved scenario file paths from the environment.
    public struct Request: Sendable, Equatable {
        /// Path to the input `atomic.scenario-script@1` JSON.
        public let scriptPath: String
        /// Path to write the `atomic.scenario-result@1` JSON.
        public let resultPath: String
        /// Optional path to write the `atomic.trace@1` NDJSON; tracing is enabled only when set.
        public let tracePath: String?
    }

    /// Contract exit codes (aligned with the diagnostics design).
    public enum ExitCode: Int32, Sendable {
        /// The scenario ran and passed.
        case passed = 0
        /// The scenario ran but failed (assertion, invariant, or wait timeout).
        case failed = 1
        /// Usage or script-schema error (unreadable/malformed script).
        case usageOrSchema = 2
        /// A required probe or command was not registered (preflight).
        case unavailable = 3
        /// Reserved for wall-clock/tick watchdog termination (not yet produced).
        case timeout = 4
        /// The script's schema major is unsupported.
        case incompatibleSchema = 5
    }

    /// The scenario request in `environment`, or `nil` when `ATOMIC_SCENARIO_SCRIPT`/`_RESULT` are not
    /// both set (the app runs normally).
    public static func requested(
        from environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Request? {
        guard let scriptPath = environment["ATOMIC_SCENARIO_SCRIPT"],
              let resultPath = environment["ATOMIC_SCENARIO_RESULT"] else {
            return nil
        }
        return Request(
            scriptPath: scriptPath,
            resultPath: resultPath,
            tracePath: environment["ATOMIC_SCENARIO_TRACE"]
        )
    }

    /// Decodes the script, runs it against the host-supplied scene/probes/commands, writes the result
    /// (and trace, if requested), and returns the contract exit code. The script's `ticksPerSecond`
    /// sets the tick rate, falling back to `defaultFixedDelta`.
    ///
    /// - Parameter input: The scope the script's input is written to — the `Input` the host's
    ///   controllers read; defaults to the legacy ``Input/shared`` scope.
    @MainActor
    public static func run(
        _ request: Request,
        steppable: any ScenarioSteppable,
        probes: TelemetryProbeRegistry,
        commands: ScenarioCommandRegistry = ScenarioCommandRegistry(),
        input: Input = .shared,
        defaultFixedDelta: Float = 1.0 / 60.0
    ) -> ExitCode {
        // Decode.
        let script: ScenarioScript
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: request.scriptPath))
            script = try ScenarioScriptDecoder.decode(data)
        } catch let error as ScenarioScriptError {
            if case .incompatibleSchemaMajor(let major) = error {
                writeErrorResult(to: request.resultPath, code: "incompatibleSchemaMajor", message: "unsupported script schema major \(major)")
                return .incompatibleSchema
            }
            writeErrorResult(to: request.resultPath, code: "scriptSchemaError", message: "\(error)")
            return .usageOrSchema
        } catch {
            writeErrorResult(to: request.resultPath, code: "scriptUnreadable", message: "\(error)")
            return .usageOrSchema
        }

        // Run.
        let runner = ScenarioRunner(
            steppable: steppable,
            probes: probes,
            commands: commands,
            input: input,
            fixedDelta: script.fixedDelta ?? defaultFixedDelta
        )
        let result: ScenarioResult
        do {
            result = try runner.run(script.steps)
        } catch let preflight as ScenarioPreflightError {
            writeErrorResult(
                to: request.resultPath,
                code: "preflightFailed",
                message: "missing probes \(preflight.missingProbes), missing commands \(preflight.missingCommands)"
            )
            return .unavailable
        } catch {
            writeErrorResult(to: request.resultPath, code: "commandFailed", message: "\(error)")
            return .failed
        }

        // Write outputs.
        do {
            let resultData = try ScenarioResultEncoder.encode(result, tracePath: request.tracePath)
            try resultData.write(to: URL(fileURLWithPath: request.resultPath))
            if let tracePath = request.tracePath {
                try TelemetryTraceWriter.write(runner.trace, to: URL(fileURLWithPath: tracePath))
            }
        } catch {
            return .usageOrSchema
        }

        return result.status == .passed ? .passed : .failed
    }

    private static func writeErrorResult(to path: String, code: String, message: String) {
        let object: [String: Any] = [
            "schema": "atomic.scenario-result",
            "schemaVersion": ["major": 1, "minor": 0],
            "status": "error",
            "error": ["code": code, "message": message],
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]) else {
            return
        }
        try? data.write(to: URL(fileURLWithPath: path))
    }
}
