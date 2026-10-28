//
//  TelemetryTrace.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Per-probe summary of a recorded telemetry trace, for cheap anomaly triage without rereading the
/// whole stream.
public struct TelemetryProbeSummary: Sendable, Equatable {
    /// Total samples recorded for the probe.
    public var sampleCount: Int
    /// Samples that carried a value (not ``DiagnosticValue/unavailable``).
    public var availableCount: Int
    /// Whether any sample had a non-finite numeric component (NaN or infinite).
    public var hasNonFinite: Bool
    /// Largest change between two adjacent available, comparable samples, or `nil` when fewer than
    /// two such samples exist. Bounds per-tick motion — a spike here is the teleport signal.
    public var maxStepDelta: Double?

    /// Samples with no value (``sampleCount`` − ``availableCount``).
    public var unavailableCount: Int {
        sampleCount - availableCount
    }
}

/// In-memory recorder of per-tick probe values, with derived per-probe summaries.
///
/// A driver records one entry per sampled tick (see ``TelemetryProbeRegistry/sampleAll(context:)``);
/// consumers read ``records`` or the derived ``summaries()``. Streaming this to NDJSON on disk is a
/// later slice; this type is the source the writer and in-process assertions share.
@MainActor
public final class TelemetryTrace {
    /// One recorded tick: the tick index and each probe's value that tick.
    public struct Record: Sendable, Equatable {
        /// The fixed-step tick index this sample was taken at.
        public let tick: UInt64
        /// Probe id → value for this tick.
        public let values: [String: DiagnosticValue]

        /// Creates a recorded tick.
        public init(tick: UInt64, values: [String: DiagnosticValue]) {
            self.tick = tick
            self.values = values
        }
    }

    /// Recorded ticks, in the order they were appended.
    public private(set) var records: [Record] = []

    /// Creates an empty trace.
    public init() {}

    /// Appends one tick's sampled values.
    public func record(tick: UInt64, values: [String: DiagnosticValue]) {
        records.append(Record(tick: tick, values: values))
    }

    /// Summarizes one probe across all recorded ticks. A probe never recorded yields a zero-sample
    /// summary with `nil` ``TelemetryProbeSummary/maxStepDelta``.
    public func summary(for probeID: String) -> TelemetryProbeSummary {
        var sampleCount = 0
        var availableCount = 0
        var hasNonFinite = false
        var maxStepDelta: Double?
        var previous: DiagnosticValue?

        for record in records {
            guard let value = record.values[probeID] else { continue }
            sampleCount += 1
            let available = value != .unavailable
            if available { availableCount += 1 }
            if !value.isFinite { hasNonFinite = true }

            if let previous, let delta = DiagnosticValue.stepDistance(from: previous, to: value) {
                maxStepDelta = max(maxStepDelta ?? delta, delta)
            }
            // Carry only available samples forward, so a gap does not fabricate a jump across it.
            previous = available ? value : nil
        }

        return TelemetryProbeSummary(
            sampleCount: sampleCount,
            availableCount: availableCount,
            hasNonFinite: hasNonFinite,
            maxStepDelta: maxStepDelta
        )
    }

    /// Summaries for every probe id seen across the trace, keyed by probe id.
    public func summaries() -> [String: TelemetryProbeSummary] {
        var ids: Set<String> = []
        for record in records {
            ids.formUnion(record.values.keys)
        }
        var result: [String: TelemetryProbeSummary] = [:]
        result.reserveCapacity(ids.count)
        for id in ids {
            result[id] = summary(for: id)
        }
        return result
    }
}
