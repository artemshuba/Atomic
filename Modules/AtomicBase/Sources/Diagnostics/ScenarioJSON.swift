//
//  ScenarioJSON.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import CoreFoundation
import Foundation

// MARK: - DiagnosticValue JSON bridging

extension DiagnosticValue {
    /// A `DiagnosticValue` from a JSONSerialization value: `null`→``unavailable``, boolean→``bool``,
    /// integral number→``int`` else ``double``, string→``string``, number array→``vector``.
    /// - Throws: ``ScenarioScriptError/invalidValue(index:reason:)`` for an unsupported shape.
    static func fromJSON(_ any: Any, index: Int = -1) throws -> DiagnosticValue {
        if any is NSNull {
            return .unavailable
        }
        if let number = any as? NSNumber {
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                return .bool(number.boolValue)
            }
            let d = number.doubleValue
            if d.rounded() == d, let i = Int(exactly: d) {
                return .int(i)
            }
            return .double(d)
        }
        if let string = any as? String {
            return .string(string)
        }
        if let array = any as? [Any] {
            var components: [Double] = []
            components.reserveCapacity(array.count)
            for element in array {
                guard let number = element as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else {
                    throw ScenarioScriptError.invalidValue(index: index, reason: "vector element is not a number")
                }
                components.append(number.doubleValue)
            }
            return .vector(components)
        }
        throw ScenarioScriptError.invalidValue(index: index, reason: "unsupported value shape")
    }

    /// A JSONSerialization-ready representation. Non-finite numeric components encode as `null`
    /// (JSON cannot represent NaN/infinity); consumers rely on availability/finiteness flags for the
    /// signal. ``unavailable`` encodes as `null`.
    var jsonValue: Any {
        switch self {
        case .bool(let value): return value
        case .int(let value): return value
        case .double(let value): return value.isFinite ? value : NSNull()
        case .string(let value): return value
        case .vector(let components): return components.map { $0.isFinite ? ($0 as Any) : NSNull() }
        case .unavailable: return NSNull()
        }
    }
}

// MARK: - Script decoding

/// Decodes an `atomic.scenario-script@1` JSON document into a ``ScenarioScript``.
public enum ScenarioScriptDecoder {
    private static let expectedSchema = "atomic.scenario-script"
    private static let supportedMajor = 1

    /// Decodes `data`. Rejects an unsupported schema major and any malformed/unsupported step.
    public static func decode(_ data: Data) throws -> ScenarioScript {
        let root = try JSONSerialization.jsonObject(with: data)
        guard let object = root as? [String: Any] else {
            throw ScenarioScriptError.notAnObject
        }

        if let version = object["schemaVersion"] as? [String: Any],
           let major = (version["major"] as? NSNumber)?.intValue,
           major != supportedMajor {
            throw ScenarioScriptError.incompatibleSchemaMajor(major)
        }

        let ticksPerSecond = (object["ticksPerSecond"] as? NSNumber)?.intValue
        var requiredCommands: [String] = []
        var requiredProbes: [String] = []
        if let requires = object["requires"] as? [String: Any] {
            requiredCommands = (requires["commands"] as? [String]) ?? []
            requiredProbes = (requires["probes"] as? [String]) ?? []
        }

        guard let rawSteps = object["steps"] as? [Any] else {
            throw ScenarioScriptError.missingField("steps")
        }

        var steps: [ScenarioStep] = []
        steps.reserveCapacity(rawSteps.count)
        for (index, rawStep) in rawSteps.enumerated() {
            steps.append(try decodeStep(rawStep, index: index))
        }

        return ScenarioScript(
            ticksPerSecond: ticksPerSecond,
            requiredCommands: requiredCommands,
            requiredProbes: requiredProbes,
            steps: steps
        )
    }

    private static func decodeStep(_ raw: Any, index: Int) throws -> ScenarioStep {
        guard let object = raw as? [String: Any], object.count == 1, let kind = object.keys.first else {
            throw ScenarioScriptError.malformedStep(index: index, reason: "expected an object with one step-kind key")
        }
        let body = object[kind]

        switch kind {
        case "input":
            return try decodeInput(body, index: index)
        case "advance":
            return try decodeAdvance(body, index: index)
        case "command":
            return try decodeCommand(body, index: index)
        case "wait":
            return try decodeWait(body, index: index)
        case "assert":
            return try decodeAssert(body, index: index)
        case "invariant":
            return try decodeInvariant(body, index: index)
        case "invariantEnd":
            let dict = try objectBody(body, index: index)
            return .endInvariant(id: try string(dict["id"], index: index, field: "id"))
        case "capture":
            throw ScenarioScriptError.unsupportedStep(
                index: index,
                kind: "capture",
                reason: "world/graph capture inspectors are not implemented in this checkout"
            )
        default:
            throw ScenarioScriptError.unknownStepKind(index: index, kind: kind)
        }
    }

    private static func decodeInput(_ body: Any?, index: Int) throws -> ScenarioStep {
        let dict = try objectBody(body, index: index)
        guard dict.count == 1, let op = dict.keys.first else {
            throw ScenarioScriptError.malformedStep(index: index, reason: "input needs exactly one operation")
        }
        switch op {
        case "keyDown", "keyUp":
            let name = try string(dict[op], index: index, field: op)
            guard let code = KeyCode.named(name) else {
                throw ScenarioScriptError.unknownKeyName(index: index, name: name)
            }
            return op == "keyDown" ? .keyDown(code) : .keyUp(code)
        case "mouseButtonDown", "mouseButtonUp":
            let button = try mouseButton(dict[op], index: index)
            return .mouseButton(button, pressed: op == "mouseButtonDown")
        case "click":
            return .click(try decodeClick(dict[op], index: index))
        case "pointerLocked":
            guard let flag = dict[op] as? NSNumber, CFGetTypeID(flag) == CFBooleanGetTypeID() else {
                throw ScenarioScriptError.invalidValue(index: index, reason: "pointerLocked must be true or false")
            }
            return .pointerLocked(flag.boolValue)
        default:
            throw ScenarioScriptError.malformedStep(index: index, reason: "unknown input operation '\(op)'")
        }
    }

    private static func decodeAdvance(_ body: Any?, index: Int) throws -> ScenarioStep {
        let dict = try objectBody(body, index: index)
        let ticks = try uint(dict["ticks"], index: index, field: "ticks")
        var mouseDelta: Vector2?
        var scrollDelta: Float?
        if let perTick = dict["perTick"] as? [String: Any] {
            if let raw = perTick["mouseDelta"] {
                let v = try doubleArray(raw, index: index, count: 2)
                mouseDelta = Vector2(Float(v[0]), Float(v[1]))
            }
            if let raw = perTick["scrollDelta"] {
                scrollDelta = Float(try number(raw, index: index))
            }
        }
        return .advance(ticks: ticks, perTickMouseDelta: mouseDelta, perTickScrollDelta: scrollDelta)
    }

    private static func decodeCommand(_ body: Any?, index: Int) throws -> ScenarioStep {
        let dict = try objectBody(body, index: index)
        let name = try string(dict["name"], index: index, field: "name")
        var values: [String: DiagnosticValue] = [:]
        if let args = dict["args"] as? [String: Any] {
            for (key, raw) in args {
                values[key] = try DiagnosticValue.fromJSON(raw, index: index)
            }
        }
        return .command(name: name, arguments: ScenarioCommandArguments(values))
    }

    private static func decodeWait(_ body: Any?, index: Int) throws -> ScenarioStep {
        let dict = try objectBody(body, index: index)
        let probe = try string(dict["probe"], index: index, field: "probe")
        let timeout = try uint(dict["timeoutTicks"], index: index, field: "timeoutTicks")
        let predicate = try decodePredicate(dict, index: index)
        return .wait(probeID: probe, until: predicate, timeoutTicks: timeout)
    }

    private static func decodeAssert(_ body: Any?, index: Int) throws -> ScenarioStep {
        let dict = try objectBody(body, index: index)
        let id = try string(dict["id"], index: index, field: "id")
        let probe = try string(dict["probe"], index: index, field: "probe")
        let predicate = try decodePredicate(dict, index: index)
        return .assert(id: id, probeID: probe, predicate)
    }

    private static func decodeInvariant(_ body: Any?, index: Int) throws -> ScenarioStep {
        let dict = try objectBody(body, index: index)
        let id = try string(dict["id"], index: index, field: "id")
        let probe = try string(dict["probe"], index: index, field: "probe")
        let abort = (dict["abortOnViolation"] as? NSNumber)?.boolValue ?? false
        let predicate = try decodePredicate(dict, index: index)
        return .beginInvariant(id: id, probeID: probe, predicate, abortOnViolation: abort)
    }

    // MARK: predicate

    private static let reservedPredicateKeys: Set<String> = ["id", "probe", "timeoutTicks", "abortOnViolation"]

    private static func decodePredicate(_ dict: [String: Any], index: Int) throws -> ScenarioPredicate {
        let keys = dict.keys.filter { !reservedPredicateKeys.contains($0) }
        guard keys.count == 1, let key = keys.first else {
            throw ScenarioScriptError.malformedPredicate(index: index, reason: "expected exactly one predicate key, found \(keys.sorted())")
        }
        let value = dict[key]

        switch key {
        case "exists":
            return .exists
        case "isFinite":
            return .isFinite
        case "equals":
            if let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() {
                return .equalsBool(number.boolValue)
            }
            return .equalsDouble(try number(value, index: index))
        case "lessThan":
            return .lessThan(try number(value, index: index))
        case "greaterThan":
            return .greaterThan(try number(value, index: index))
        case "maxStepDelta":
            return .maxStepDelta(try number(value, index: index))
        case "approxEquals":
            let sub = try object(value, index: index)
            return .approxEquals(value: try number(sub["value"], index: index), tolerance: try number(sub["tolerance"], index: index))
        case "inRange":
            let sub = try object(value, index: index)
            return .inRange(min: try number(sub["min"], index: index), max: try number(sub["max"], index: index))
        case "insideBox":
            let sub = try object(value, index: index)
            return .insideBox(min: try doubleArray(sub["min"], index: index), max: try doubleArray(sub["max"], index: index))
        case "distanceTo":
            let sub = try object(value, index: index)
            return .distanceTo(point: try doubleArray(sub["point"], index: index), max: try number(sub["max"], index: index))
        default:
            throw ScenarioScriptError.malformedPredicate(index: index, reason: "unknown predicate '\(key)'")
        }
    }

    private static func decodeClick(_ body: Any?, index: Int) throws -> PointerClick {
        let dict = try objectBody(body, index: index)
        let position = try doubleArray(dict["position"], index: index, count: 2)
        let viewport = try doubleArray(dict["viewportSize"], index: index, count: 2)
        let clickCount = (dict["clickCount"] as? NSNumber)?.intValue ?? 1
        return PointerClick(
            position: Vector2(Float(position[0]), Float(position[1])),
            viewportSize: Vector2(Float(viewport[0]), Float(viewport[1])),
            clickCount: clickCount
        )
    }

    // MARK: primitives

    private static func objectBody(_ body: Any?, index: Int) throws -> [String: Any] {
        guard let dict = body as? [String: Any] else {
            throw ScenarioScriptError.malformedStep(index: index, reason: "step body must be an object")
        }
        return dict
    }

    private static func object(_ value: Any?, index: Int) throws -> [String: Any] {
        guard let dict = value as? [String: Any] else {
            throw ScenarioScriptError.invalidValue(index: index, reason: "expected an object")
        }
        return dict
    }

    private static func string(_ value: Any?, index: Int, field: String) throws -> String {
        guard let string = value as? String else {
            throw ScenarioScriptError.missingField("[\(index)].\(field)")
        }
        return string
    }

    private static func number(_ value: Any?, index: Int) throws -> Double {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else {
            throw ScenarioScriptError.invalidValue(index: index, reason: "expected a number")
        }
        return number.doubleValue
    }

    private static func uint(_ value: Any?, index: Int, field: String) throws -> UInt64 {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else {
            throw ScenarioScriptError.missingField("[\(index)].\(field)")
        }
        let d = number.doubleValue
        guard d >= 0, d.rounded() == d, let value = UInt64(exactly: d) else {
            throw ScenarioScriptError.invalidValue(index: index, reason: "\(field) must be a non-negative integer")
        }
        return value
    }

    private static func doubleArray(_ value: Any?, index: Int, count: Int? = nil) throws -> [Double] {
        guard let array = value as? [Any] else {
            throw ScenarioScriptError.invalidValue(index: index, reason: "expected an array of numbers")
        }
        let doubles = try array.map { try number($0, index: index) }
        if let count, doubles.count != count {
            throw ScenarioScriptError.invalidValue(index: index, reason: "expected \(count) numbers, got \(doubles.count)")
        }
        return doubles
    }

    private static func mouseButton(_ value: Any?, index: Int) throws -> MouseButton {
        let name = (value as? String)?.lowercased()
        switch name {
        case "left": return .left
        case "right": return .right
        default: throw ScenarioScriptError.unknownMouseButton(index: index, name: (value as? String) ?? "")
        }
    }
}

// MARK: - Result encoding

/// Encodes a ``ScenarioResult`` as an `atomic.scenario-result@1` JSON document (sorted keys, pretty
/// printed).
public enum ScenarioResultEncoder {
    /// Encodes `result`, optionally recording the companion trace file path.
    public static func encode(_ result: ScenarioResult, tracePath: String? = nil) throws -> Data {
        var object: [String: Any] = [
            "schema": "atomic.scenario-result",
            "schemaVersion": ["major": 1, "minor": 0],
            "status": result.status.rawValue,
            "aborted": result.aborted,
            "ticksExecuted": Int(result.ticksExecuted),
            "assertions": result.assertions.map { assertion in
                [
                    "id": assertion.id,
                    "probe": assertion.probeID,
                    "status": assertion.passed ? "passed" : "failed",
                    "tick": Int(assertion.tick),
                    "observed": assertion.observed.jsonValue,
                ] as [String: Any]
            },
            "invariantViolations": result.invariantViolations.map { violation in
                [
                    "id": violation.id,
                    "probe": violation.probeID,
                    "tick": Int(violation.tick),
                    "observed": violation.observed.jsonValue,
                ] as [String: Any]
            },
            "waits": result.waits.map { wait in
                [
                    "probe": wait.probeID,
                    "status": wait.resolved ? "resolved" : "timedOut",
                    "ticks": Int(wait.ticks),
                    "lastObserved": wait.lastObserved.jsonValue,
                ] as [String: Any]
            },
        ]
        if let tracePath {
            object["trace"] = tracePath
        }
        return try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    }
}
