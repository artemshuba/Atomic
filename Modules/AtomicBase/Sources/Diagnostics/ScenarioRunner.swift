//
//  ScenarioRunner.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Something a ``ScenarioRunner`` can advance one deterministic fixed step at a time without
/// rendering. ``RenderLoop`` conforms via ``RenderLoop/step(fixedDeltaTime:)``; ``Scene`` conforms
/// by advancing its own update, for GPU-free headless gameplay runs.
@MainActor
public protocol ScenarioSteppable {
    /// Advances by exactly `fixedDeltaTime` seconds.
    func step(fixedDeltaTime: Float)
}

extension RenderLoop: ScenarioSteppable {}

extension Scene: ScenarioSteppable {
    /// Advances the scene by one fixed step (no renderer involved).
    public func step(fixedDeltaTime: Float) {
        update(fixedDeltaTime)
    }
}

/// Runs a ``ScenarioStep`` timeline against a scene the way a player would: applies virtual input,
/// dispatches host commands, advances deterministic fixed steps, samples telemetry probes into a
/// ``TelemetryTrace``, and evaluates asserts/invariants/waits — producing a ``ScenarioResult``.
///
/// The engine supplies only transport here: input, ticking, sampling, and predicate evaluation. All
/// gameplay meaning lives in the host's probe values and command handlers. This in-process runner is
/// the core that a JSON script parser, launch contract, and CLI wrap in later slices.
///
/// - Important: ``run(_:)`` releases all input on its scope at start and end (including on abort),
///   pointer lock included, so a run begins and ends from a clean input baseline.
@MainActor
public final class ScenarioRunner {
    private let steppable: any ScenarioSteppable
    private let probes: TelemetryProbeRegistry
    private let commands: ScenarioCommandRegistry
    private let input: VirtualInputSource
    private let fixedDelta: Float

    /// The trace recorded by the most recent ``run(_:)`` (baseline tick 0 plus one record per tick).
    public private(set) var trace = TelemetryTrace()

    /// Creates a runner.
    /// - Parameters:
    ///   - steppable: What to advance each tick (a ``Scene`` or a ``RenderLoop``).
    ///   - probes: The probes sampled every tick.
    ///   - commands: The host command registry (empty by default; input alone is fully scriptable).
    ///   - input: The scope script input is written to — pass the `Input` the host's controllers
    ///     read (a viewport scope); defaults to the legacy ``Input/shared`` scope.
    ///   - fixedDelta: The simulation step in seconds (defaults to 60 Hz).
    public init(
        steppable: any ScenarioSteppable,
        probes: TelemetryProbeRegistry,
        commands: ScenarioCommandRegistry = ScenarioCommandRegistry(),
        input: Input = .shared,
        fixedDelta: Float = 1.0 / 60.0
    ) {
        self.steppable = steppable
        self.probes = probes
        self.commands = commands
        self.input = VirtualInputSource(input: input)
        self.fixedDelta = fixedDelta
    }

    /// Runs `steps` and returns the result. Records a fresh ``trace``.
    /// - Throws: ``ScenarioPreflightError`` if the script references an unregistered probe or command,
    ///   or whatever a command handler throws during dispatch.
    public func run(_ steps: [ScenarioStep]) throws -> ScenarioResult {
        try preflight(steps)

        trace = TelemetryTrace()
        input.releaseAll()
        defer { input.releaseAll() }

        var state = RunState()
        // Tick-0 baseline: sample the initial state before any simulation, so the first tick has a
        // prior value for step-delta invariants and pre-run asserts have something to read.
        state.latest = probes.sampleAll(context: context(state.frameIndex))
        trace.record(tick: state.frameIndex, values: state.latest)

        stepLoop: for step in steps {
            if state.aborted { break }
            switch step {
            case .keyDown(let key):
                input.keyDown(key)
            case .keyUp(let key):
                input.keyUp(key)
            case .mouseButton(let button, let pressed):
                input.setMouseButton(button, pressed: pressed)
            case .click(let click):
                input.postClick(click)
            case .pointerLocked(let locked):
                input.setPointerLocked(locked)
            case .command(let name, let arguments):
                _ = try commands.dispatch(name, arguments)
            case .advance(let ticks, let mouseDelta, let scrollDelta):
                for _ in 0..<ticks {
                    if state.aborted { break }
                    if let mouseDelta { input.addMouseDelta(mouseDelta) }
                    if let scrollDelta { input.addScrollDelta(scrollDelta) }
                    tickOnce(&state)
                }
            case .wait(let probeID, let predicate, let timeoutTicks):
                var resolved = false
                var elapsed: UInt64 = 0
                while elapsed < timeoutTicks {
                    if state.aborted { break }
                    tickOnce(&state)
                    elapsed += 1
                    let value = state.latest[probeID] ?? .unavailable
                    if predicate.holds(value: value, previous: state.previous[probeID]) {
                        resolved = true
                        break
                    }
                }
                state.waits.append(ScenarioWaitOutcome(
                    probeID: probeID,
                    resolved: resolved,
                    ticks: elapsed,
                    lastObserved: state.latest[probeID] ?? .unavailable
                ))
            case .assert(let id, let probeID, let predicate):
                let value = state.latest[probeID] ?? .unavailable
                let passed = predicate.holds(value: value, previous: state.previous[probeID])
                state.assertions.append(ScenarioAssertionResult(
                    id: id,
                    probeID: probeID,
                    passed: passed,
                    tick: state.frameIndex,
                    observed: value
                ))
            case .beginInvariant(let id, let probeID, let predicate, let abortOnViolation):
                state.invariants.append(ActiveInvariant(
                    id: id,
                    probeID: probeID,
                    predicate: predicate,
                    abortOnViolation: abortOnViolation
                ))
                // Evaluate immediately so a violation already present at declaration is caught.
                evaluate(state.invariants[state.invariants.count - 1], state: &state)
            case .endInvariant(let id):
                state.invariants.removeAll { $0.id == id }
            }
        }

        let failed = !state.assertions.allSatisfy(\.passed)
            || !state.invariantViolations.isEmpty
            || state.waits.contains { !$0.resolved }
            || state.aborted

        return ScenarioResult(
            status: failed ? .failed : .passed,
            ticksExecuted: state.frameIndex,
            assertions: state.assertions,
            invariantViolations: state.invariantViolations,
            waits: state.waits,
            aborted: state.aborted
        )
    }

    // MARK: - Internals

    private struct ActiveInvariant {
        let id: String
        let probeID: String
        let predicate: ScenarioPredicate
        let abortOnViolation: Bool
    }

    private struct RunState {
        var frameIndex: UInt64 = 0
        var latest: [String: DiagnosticValue] = [:]
        var previous: [String: DiagnosticValue] = [:]
        var invariants: [ActiveInvariant] = []
        var assertions: [ScenarioAssertionResult] = []
        var invariantViolations: [ScenarioInvariantViolation] = []
        var waits: [ScenarioWaitOutcome] = []
        var aborted = false
    }

    private func tickOnce(_ state: inout RunState) {
        state.frameIndex += 1
        steppable.step(fixedDeltaTime: fixedDelta)
        state.previous = state.latest
        state.latest = probes.sampleAll(context: context(state.frameIndex))
        trace.record(tick: state.frameIndex, values: state.latest)
        for invariant in state.invariants {
            evaluate(invariant, state: &state)
        }
    }

    private func evaluate(_ invariant: ActiveInvariant, state: inout RunState) {
        let value = state.latest[invariant.probeID] ?? .unavailable
        guard !invariant.predicate.holds(value: value, previous: state.previous[invariant.probeID]) else {
            return
        }
        state.invariantViolations.append(ScenarioInvariantViolation(
            id: invariant.id,
            probeID: invariant.probeID,
            tick: state.frameIndex,
            observed: value
        ))
        if invariant.abortOnViolation {
            state.aborted = true
        }
    }

    private func preflight(_ steps: [ScenarioStep]) throws {
        let probeIDs = Set(probes.registeredIDs)
        let commandNames = Set(commands.registeredNames)
        var missingProbes: Set<String> = []
        var missingCommands: Set<String> = []

        for step in steps {
            switch step {
            case .wait(let probeID, _, _), .assert(_, let probeID, _), .beginInvariant(_, let probeID, _, _):
                if !probeIDs.contains(probeID) { missingProbes.insert(probeID) }
            case .command(let name, _):
                if !commandNames.contains(name) { missingCommands.insert(name) }
            default:
                break
            }
        }

        guard missingProbes.isEmpty, missingCommands.isEmpty else {
            throw ScenarioPreflightError(
                missingProbes: missingProbes.sorted(),
                missingCommands: missingCommands.sorted(),
                availableProbes: probeIDs.sorted(),
                availableCommands: commandNames.sorted()
            )
        }
    }

    private func context(_ frameIndex: UInt64) -> SceneUpdateContext {
        SceneUpdateContext(
            deltaTime: fixedDelta,
            simulationTime: Float(frameIndex) * fixedDelta,
            frameIndex: frameIndex
        )
    }
}
