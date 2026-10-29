//
//  ScenarioModel.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A predicate over one probe's sampled ``DiagnosticValue`` (and, for step-change bounds, the prior
/// sample). Used by scenario assertions, invariants, and waits.
///
/// A predicate that cannot apply to the observed value's shape (e.g. ``insideBox`` on a scalar)
/// evaluates to `false` — it does not hold — so a mismatch surfaces as a failure rather than a
/// silent pass. The exception is ``maxStepDelta`` with no comparable prior sample, which holds
/// (nothing to measure yet).
public enum ScenarioPredicate: Sendable, Equatable {
    /// Holds when the probe has a value this tick (not ``DiagnosticValue/unavailable``).
    case exists
    /// Holds when every numeric component is finite (catches NaN/infinite).
    case isFinite
    /// Holds when the value is the given boolean.
    case equalsBool(Bool)
    /// Holds when the scalar value equals the target exactly.
    case equalsDouble(Double)
    /// Holds when the scalar value is within `tolerance` of `value`.
    case approxEquals(value: Double, tolerance: Double)
    /// Holds when the scalar value is strictly less than the bound.
    case lessThan(Double)
    /// Holds when the scalar value is strictly greater than the bound.
    case greaterThan(Double)
    /// Holds when the scalar value is within `[min, max]` inclusive.
    case inRange(min: Double, max: Double)
    /// Holds when a vector value lies within the axis-aligned box `[min, max]` (same length).
    case insideBox(min: [Double], max: [Double])
    /// Holds when a vector value is within `max` Euclidean distance of `point` (same length).
    case distanceTo(point: [Double], max: Double)
    /// Holds when the change from the prior sample does not exceed the bound — the teleport/spike
    /// guard. Holds vacuously when there is no comparable prior sample.
    case maxStepDelta(Double)

    /// Whether this predicate holds for `value`, using `previous` where a step change is needed.
    public func holds(value: DiagnosticValue, previous: DiagnosticValue?) -> Bool {
        switch self {
        case .exists:
            return value != .unavailable
        case .isFinite:
            return value.isFinite
        case .equalsBool(let target):
            if case .bool(let v) = value { return v == target }
            return false
        case .equalsDouble(let target):
            guard let v = value.scalar else { return false }
            return v == target
        case .approxEquals(let target, let tolerance):
            guard let v = value.scalar else { return false }
            return abs(v - target) <= tolerance
        case .lessThan(let bound):
            guard let v = value.scalar else { return false }
            return v < bound
        case .greaterThan(let bound):
            guard let v = value.scalar else { return false }
            return v > bound
        case .inRange(let lo, let hi):
            guard let v = value.scalar else { return false }
            return v >= lo && v <= hi
        case .insideBox(let mn, let mx):
            guard case .vector(let c) = value, c.count == mn.count, c.count == mx.count else { return false }
            for i in c.indices where c[i] < mn[i] || c[i] > mx[i] { return false }
            return true
        case .distanceTo(let point, let maxDistance):
            guard case .vector(let c) = value, c.count == point.count else { return false }
            let sumSquares = zip(c, point).reduce(0.0) { acc, pair in
                let d = pair.0 - pair.1
                return acc + d * d
            }
            return sumSquares.squareRoot() <= maxDistance
        case .maxStepDelta(let bound):
            guard let previous, let delta = DiagnosticValue.stepDistance(from: previous, to: value) else {
                return true
            }
            return delta <= bound
        }
    }
}

/// One step in a scenario timeline. Executed top to bottom; only ``advance`` and ``wait`` consume
/// simulation ticks. Host domain vocabulary appears only as command names and probe ids — never in
/// this engine type.
public enum ScenarioStep: Sendable {
    /// Press a key (held until ``keyUp``).
    case keyDown(UInt16)
    /// Release a key.
    case keyUp(UInt16)
    /// Set a mouse button's held state.
    case mouseButton(MouseButton, pressed: Bool)
    /// Post a pending primary click, consumed by the next tick.
    case click(PointerClick)
    /// Set whether the input scope reports pointer lock (``Input/isPointerLocked``), held until set
    /// again or the run ends. See ``VirtualInputSource/setPointerLocked(_:)``.
    case pointerLocked(Bool)
    /// Dispatch a registered host command with arguments.
    case command(name: String, arguments: ScenarioCommandArguments)
    /// Advance `ticks` fixed steps, contributing the optional transient input on each tick.
    case advance(ticks: UInt64, perTickMouseDelta: Vector2? = nil, perTickScrollDelta: Float? = nil)
    /// Advance until `until` holds for `probeID`, up to `timeoutTicks`. Timing out fails the run.
    case wait(probeID: String, until: ScenarioPredicate, timeoutTicks: UInt64)
    /// Evaluate `predicate` on `probeID` once, at the current tick.
    case assert(id: String, probeID: String, ScenarioPredicate)
    /// Begin checking `predicate` on `probeID` every subsequent tick until ``endInvariant``. Each
    /// violation is recorded; `abortOnViolation` stops the run at the first one.
    case beginInvariant(id: String, probeID: String, ScenarioPredicate, abortOnViolation: Bool = false)
    /// Stop checking the invariant with the given id.
    case endInvariant(id: String)
}

/// The outcome of one ``ScenarioStep/assert(id:probeID:_:)``.
public struct ScenarioAssertionResult: Sendable, Equatable {
    /// The assertion's author-supplied id.
    public let id: String
    /// The probe the assertion evaluated.
    public let probeID: String
    /// Whether the predicate held.
    public let passed: Bool
    /// The tick at which it was evaluated.
    public let tick: UInt64
    /// The value observed at evaluation.
    public let observed: DiagnosticValue
}

/// One recorded violation of an active invariant.
public struct ScenarioInvariantViolation: Sendable, Equatable {
    /// The invariant's author-supplied id.
    public let id: String
    /// The probe the invariant guards.
    public let probeID: String
    /// The tick at which the violation was observed.
    public let tick: UInt64
    /// The offending value.
    public let observed: DiagnosticValue
}

/// The outcome of one ``ScenarioStep/wait(probeID:until:timeoutTicks:)``.
public struct ScenarioWaitOutcome: Sendable, Equatable {
    /// The probe waited on.
    public let probeID: String
    /// Whether the predicate held before the timeout.
    public let resolved: Bool
    /// Ticks consumed by the wait.
    public let ticks: UInt64
    /// The probe's value when the wait ended (resolved or timed out).
    public let lastObserved: DiagnosticValue
}

/// The machine-readable outcome of a scenario run.
public struct ScenarioResult: Sendable, Equatable {
    /// Overall pass/fail.
    public enum Status: String, Sendable, Equatable {
        case passed
        case failed
    }

    /// Overall status: `failed` if any assertion failed, any invariant was violated, any wait timed
    /// out, or the run aborted.
    public let status: Status
    /// Number of fixed steps executed (excludes the tick-0 baseline sample).
    public let ticksExecuted: UInt64
    /// Every assertion result, in evaluation order.
    public let assertions: [ScenarioAssertionResult]
    /// Every invariant violation, in observation order.
    public let invariantViolations: [ScenarioInvariantViolation]
    /// Every wait outcome, in execution order.
    public let waits: [ScenarioWaitOutcome]
    /// Whether the run stopped early because an `abortOnViolation` invariant fired.
    public let aborted: Bool
}

/// Thrown by ``ScenarioRunner/run(_:)`` before any tick when the script references a probe or
/// command the host did not register. Lists what is missing and what is available so the caller can
/// correct the script or the registration.
public struct ScenarioPreflightError: Error, Sendable, Equatable {
    /// Probe ids referenced by the script but not registered.
    public let missingProbes: [String]
    /// Command names referenced by the script but not registered.
    public let missingCommands: [String]
    /// Probe ids the host actually registered.
    public let availableProbes: [String]
    /// Command names the host actually registered.
    public let availableCommands: [String]
}
