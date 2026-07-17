//
//  TelemetryProbe.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// One named, periodically sampled diagnostic value.
///
/// A host publishes application values (e.g. `player.health`) by conforming a type to this protocol
/// or using ``ClosureTelemetryProbe``; the engine registers built-ins (see ``TelemetryProbes``).
/// The engine never interprets a probe's name or value — it only samples and records it — so the
/// telemetry layer carries no domain vocabulary.
///
/// - Note: The `engine.` name prefix is reserved for engine built-in probes.
@MainActor
public protocol TelemetryProbeProvider {
    /// Stable identifier for this probe, e.g. `"player.health"`.
    var probeID: String { get }
    /// The current value, or `nil` when unavailable this tick (recorded as
    /// ``DiagnosticValue/unavailable``, never as zero).
    func sample(context: SceneUpdateContext) -> DiagnosticValue?
}

/// A ``TelemetryProbeProvider`` backed by a closure — the simplest way to publish a value.
@MainActor
public struct ClosureTelemetryProbe: TelemetryProbeProvider {
    public let probeID: String
    private let sampler: @MainActor (SceneUpdateContext) -> DiagnosticValue?

    /// Creates a probe that samples through `sample`.
    /// - Parameters:
    ///   - id: The probe's stable identifier.
    ///   - sample: Returns the current value, or `nil` when unavailable this tick.
    public init(id: String, sample: @escaping @MainActor (SceneUpdateContext) -> DiagnosticValue?) {
        self.probeID = id
        self.sampler = sample
    }

    public func sample(context: SceneUpdateContext) -> DiagnosticValue? {
        sampler(context)
    }
}

/// Factories for engine built-in probes. These read engine-owned state only; host vocabulary stays
/// in the host.
public enum TelemetryProbes {
    /// A probe reporting a node's world-space position as a `[x, y, z]` vector.
    ///
    /// The node is captured weakly: after it is released the probe reports
    /// ``DiagnosticValue/unavailable`` rather than a stale value.
    /// - Parameters:
    ///   - id: The probe's identifier, e.g. `"engine.camera.position"`.
    ///   - node: The node whose world position is sampled.
    @MainActor
    public static func nodeWorldPosition(_ id: String, node: Node) -> ClosureTelemetryProbe {
        ClosureTelemetryProbe(id: id) { [weak node] _ in
            guard let node else { return nil }
            return .vector3(node.worldPosition)
        }
    }
}

/// An ordered set of telemetry probes sampled together each tick.
///
/// Registration rejects a duplicate ``TelemetryProbeProvider/probeID`` so a name collision is caught
/// at setup rather than silently shadowing an earlier probe. Iteration/sampling order matches
/// registration order for deterministic output.
@MainActor
public final class TelemetryProbeRegistry {
    private var probes: [any TelemetryProbeProvider] = []
    private var knownIDs: Set<String> = []

    /// Creates an empty registry.
    public init() {}

    /// Registers `probe` unless its ``TelemetryProbeProvider/probeID`` is already taken.
    /// - Returns: `true` if registered; `false` if a probe with the same id already exists.
    @discardableResult
    public func register(_ probe: any TelemetryProbeProvider) -> Bool {
        guard knownIDs.insert(probe.probeID).inserted else { return false }
        probes.append(probe)
        return true
    }

    /// The registered probe identifiers, in registration order.
    public var registeredIDs: [String] {
        probes.map(\.probeID)
    }

    /// Samples every registered probe once, mapping id → value. A probe returning `nil` is recorded
    /// as ``DiagnosticValue/unavailable``.
    public func sampleAll(context: SceneUpdateContext) -> [String: DiagnosticValue] {
        var values: [String: DiagnosticValue] = [:]
        values.reserveCapacity(probes.count)
        for probe in probes {
            values[probe.probeID] = probe.sample(context: context) ?? .unavailable
        }
        return values
    }
}
