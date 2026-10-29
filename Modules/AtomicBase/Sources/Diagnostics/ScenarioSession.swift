//
//  ScenarioSession.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// One imperative input contribution applied to a ``ScenarioSession`` tick. Persistent ops
/// (``keyDown``/``keyUp``/``mouseButton``/``pointerLocked``) latch; transient ops
/// (``mouseDelta``/``scroll``/``click``) are contributed on each advanced tick they accompany.
public enum ScenarioInput: Sendable, Equatable {
    case keyDown(UInt16)
    case keyUp(UInt16)
    case mouseButton(MouseButton, pressed: Bool)
    case mouseDelta(Vector2)
    case scroll(Float)
    case click(PointerClick)
    /// Sets the scope's reported pointer lock (``Input/isPointerLocked``); see
    /// ``VirtualInputSource/setPointerLocked(_:)``.
    case pointerLocked(Bool)
}

/// A snapshot of every probe value at one tick, with typed accessors.
public struct ScenarioObservation: Sendable, Equatable {
    /// The tick this snapshot was taken at.
    public let frameIndex: UInt64
    /// Probe id → value (``DiagnosticValue/unavailable`` for probes with no value this tick).
    public let values: [String: DiagnosticValue]

    /// The value for `probeID`, or ``DiagnosticValue/unavailable`` if unseen.
    public func value(_ probeID: String) -> DiagnosticValue {
        values[probeID] ?? .unavailable
    }

    /// The scalar value for `probeID`, or `nil` if absent/non-scalar.
    public func double(_ probeID: String) -> Double? {
        values[probeID]?.scalar
    }

    /// The vector value for `probeID`, or `nil` if absent/non-vector.
    public func vector(_ probeID: String) -> [Double]? {
        if case .vector(let components) = values[probeID] { return components }
        return nil
    }
}

/// Closed-loop, imperative driver: the caller advances a tick (optionally applying input), reads the
/// resulting ``observation``, decides, and advances again — the feedback loop lives in the caller
/// (an automation script, a host controller, or a test). This is what a static
/// ``ScenarioScript`` cannot do: react to live state (track and hit a moving target), because the
/// caller computes each input from what it just observed.
///
/// Same engine transport as ``ScenarioRunner`` (virtual input, deterministic stepping, probe
/// sampling); only the control flow differs — here it is external and adaptive. The engine still
/// supplies no domain meaning: the caller names probes/commands and computes intent.
@MainActor
public final class ScenarioSession {
    private let steppable: any ScenarioSteppable
    private let probes: TelemetryProbeRegistry
    private let commands: ScenarioCommandRegistry
    private let input: VirtualInputSource
    private let fixedDelta: Float
    private let recordsTrace: Bool

    /// The current tick index (0 at the baseline sample taken on init).
    public private(set) var frameIndex: UInt64 = 0
    /// The most recent probe snapshot.
    public private(set) var observation: ScenarioObservation
    /// The per-tick trace (empty of records when `recordTrace` is `false`).
    public let trace = TelemetryTrace()

    /// Creates a session and takes the tick-0 baseline sample.
    /// - Parameters:
    ///   - steppable: What to advance each tick (a ``Scene`` or ``RenderLoop``).
    ///   - probes: The probes sampled after every tick.
    ///   - commands: Host commands the caller may dispatch.
    ///   - input: The scope applied ``ScenarioInput`` is written to — pass the `Input` the host's
    ///     controllers read (a viewport scope); defaults to the legacy ``Input/shared`` scope.
    ///   - fixedDelta: The simulation step in seconds.
    ///   - recordTrace: Whether to record each tick into ``trace``.
    public init(
        steppable: any ScenarioSteppable,
        probes: TelemetryProbeRegistry,
        commands: ScenarioCommandRegistry = ScenarioCommandRegistry(),
        input: Input = .shared,
        fixedDelta: Float = 1.0 / 60.0,
        recordTrace: Bool = true
    ) {
        self.steppable = steppable
        self.probes = probes
        self.commands = commands
        self.input = VirtualInputSource(input: input)
        self.fixedDelta = fixedDelta
        self.recordsTrace = recordTrace

        let baseline = probes.sampleAll(context: SceneUpdateContext(deltaTime: fixedDelta, simulationTime: 0, frameIndex: 0))
        observation = ScenarioObservation(frameIndex: 0, values: baseline)
        if recordTrace {
            trace.record(tick: 0, values: baseline)
        }
    }

    /// Applies `inputs`, advances `ticks` fixed steps, and returns the resulting ``observation``.
    /// Transient inputs are contributed on each advanced tick; persistent ones latch (idempotent when
    /// re-applied). `ticks` must be ≥ 1.
    @discardableResult
    public func step(applying inputs: [ScenarioInput] = [], ticks: Int = 1) -> ScenarioObservation {
        precondition(ticks >= 1, "step(ticks:) must advance at least one tick")
        for _ in 0..<ticks {
            apply(inputs)
            frameIndex += 1
            steppable.step(fixedDeltaTime: fixedDelta)
            let values = probes.sampleAll(context: SceneUpdateContext(
                deltaTime: fixedDelta,
                simulationTime: Float(frameIndex) * fixedDelta,
                frameIndex: frameIndex
            ))
            observation = ScenarioObservation(frameIndex: frameIndex, values: values)
            if recordsTrace {
                trace.record(tick: frameIndex, values: values)
            }
        }
        return observation
    }

    /// Dispatches a registered host command.
    /// - Returns: `true` if a handler ran; `false` if no such command is registered.
    /// - Throws: whatever the handler throws.
    @discardableResult
    public func dispatch(command name: String, arguments: ScenarioCommandArguments = ScenarioCommandArguments()) throws -> Bool {
        try commands.dispatch(name, arguments)
    }

    /// Releases all held keys and buttons, ends pointer lock and clears transient input.
    public func releaseAllInput() {
        input.releaseAll()
    }

    private func apply(_ inputs: [ScenarioInput]) {
        for op in inputs {
            switch op {
            case .keyDown(let key): input.keyDown(key)
            case .keyUp(let key): input.keyUp(key)
            case .mouseButton(let button, let pressed): input.setMouseButton(button, pressed: pressed)
            case .mouseDelta(let delta): input.addMouseDelta(delta)
            case .scroll(let amount): input.addScrollDelta(amount)
            case .click(let click): input.postClick(click)
            case .pointerLocked(let locked): input.setPointerLocked(locked)
            }
        }
    }
}
