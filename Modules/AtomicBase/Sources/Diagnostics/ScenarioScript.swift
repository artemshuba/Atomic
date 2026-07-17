//
//  ScenarioScript.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A decoded `atomic.scenario-script@1` document: the tick rate, declared requirements, and the
/// ordered step timeline. Scripts are data — no loops, branches, paths, or eval — so a tool can
/// author and diff them safely.
public struct ScenarioScript: Sendable {
    /// Declared simulation rate; `nil` uses the runner default.
    public var ticksPerSecond: Int?
    /// Command names the script declares it needs (advisory; the runner preflights the real registry).
    public var requiredCommands: [String]
    /// Probe ids the script declares it needs (advisory; the runner preflights the real registry).
    public var requiredProbes: [String]
    /// The ordered step timeline.
    public var steps: [ScenarioStep]

    /// Creates a script.
    public init(
        ticksPerSecond: Int? = nil,
        requiredCommands: [String] = [],
        requiredProbes: [String] = [],
        steps: [ScenarioStep]
    ) {
        self.ticksPerSecond = ticksPerSecond
        self.requiredCommands = requiredCommands
        self.requiredProbes = requiredProbes
        self.steps = steps
    }

    /// The fixed step in seconds implied by ``ticksPerSecond``, or `nil` when unset.
    public var fixedDelta: Float? {
        guard let ticksPerSecond, ticksPerSecond > 0 else { return nil }
        return 1.0 / Float(ticksPerSecond)
    }
}

/// A failure decoding an `atomic.scenario-script@1` document. Carries enough to point the author at
/// the offending step or field.
public enum ScenarioScriptError: Error, Sendable, Equatable {
    /// The top-level JSON was not an object.
    case notAnObject
    /// A required field was missing at the given path.
    case missingField(String)
    /// The `schemaVersion.major` is not supported by this decoder.
    case incompatibleSchemaMajor(Int)
    /// A step object did not name exactly one known step kind.
    case malformedStep(index: Int, reason: String)
    /// A recognized-but-not-yet-implemented step kind (e.g. `capture` before inspectors exist).
    case unsupportedStep(index: Int, kind: String, reason: String)
    /// A step named an unknown step kind.
    case unknownStepKind(index: Int, kind: String)
    /// A key name in an `input` step was not recognized (see ``KeyCode/named(_:)``).
    case unknownKeyName(index: Int, name: String)
    /// A mouse button name was not `"left"` or `"right"`.
    case unknownMouseButton(index: Int, name: String)
    /// A predicate object did not contain exactly one predicate key.
    case malformedPredicate(index: Int, reason: String)
    /// A value was not of the expected JSON shape.
    case invalidValue(index: Int, reason: String)
}
