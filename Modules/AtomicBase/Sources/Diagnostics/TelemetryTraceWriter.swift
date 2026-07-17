//
//  TelemetryTraceWriter.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Serializes a ``TelemetryTrace`` to `atomic.trace@1` NDJSON: a header line, one record line per
/// tick, and a footer line of per-probe summaries — so cheap triage needs only the first and last
/// lines. Unavailable probe values are recorded as `null`, never zero.
///
/// - Note: This writes an already-recorded in-memory trace. Streaming records to disk as they are
///   sampled (for very long runs) is a later optimization; the line format is identical.
public enum TelemetryTraceWriter {
    /// The NDJSON bytes for `trace`. `probeIDs` fixes the column set and order; when omitted, every
    /// probe seen in the trace is used, sorted.
    @MainActor
    public static func ndjsonData(_ trace: TelemetryTrace, probeIDs explicitIDs: [String]? = nil) throws -> Data {
        let ids = explicitIDs ?? Array(Set(trace.records.flatMap { $0.values.keys })).sorted()

        var lines: [Data] = []
        lines.append(try line([
            "schema": "atomic.trace",
            "schemaVersion": ["major": 1, "minor": 0],
            "probes": ids,
            "ticks": trace.records.count,
        ]))

        for record in trace.records {
            var probes: [String: Any] = [:]
            for id in ids {
                probes[id] = (record.values[id] ?? .unavailable).jsonValue
            }
            lines.append(try line(["tick": Int(record.tick), "probes": probes]))
        }

        var summary: [String: Any] = [:]
        for id in ids {
            let stats = trace.summary(for: id)
            summary[id] = [
                "sampleCount": stats.sampleCount,
                "availableCount": stats.availableCount,
                "hasNonFinite": stats.hasNonFinite,
                "maxStepDelta": stats.maxStepDelta ?? NSNull(),
            ] as [String: Any]
        }
        lines.append(try line(["summary": summary]))

        var output = Data()
        for lineData in lines {
            output.append(lineData)
            output.append(0x0A) // newline
        }
        return output
    }

    /// Writes the NDJSON for `trace` to `url`.
    @MainActor
    public static func write(_ trace: TelemetryTrace, to url: URL, probeIDs: [String]? = nil) throws {
        try ndjsonData(trace, probeIDs: probeIDs).write(to: url)
    }

    private static func line(_ object: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }
}
