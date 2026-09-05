import Darwin
import Foundation
@testable import AtomicBase

/// Emits the machine-readable metrics the perf/memory regression gate compares (the plan v0.9
/// item 8). Purely additive to the measurement harness: `ScaleBaselineTests` already renders each
/// fixture at full scale and collects `RendererStats`; this writes those numbers to
/// `$ATOMIC_PERF_JSON_DIR/<fixture>.json` when that variable is set, and no-ops otherwise. The
/// comparison + tiered policy live outside the tests; this side only records.
///
/// The JSON groups metrics exactly as the comparator classifies them:
///   - `counters` — deterministic per-frame counts (exact match in the gate);
///   - `memory`   — renderer cache + device-allocated + process footprint bytes (tight band);
///   - `timing`   — CPU/GPU milliseconds (advisory; the real timing gate is the A/B run).
enum PerfGateMetrics {

    /// The output directory, or `nil` when the gate is not recording this run.
    static var outputDirectory: String? {
        guard let dir = ProcessInfo.processInfo.environment["ATOMIC_PERF_JSON_DIR"],
              !dir.isEmpty else { return nil }
        return dir
    }

    struct FixtureMetrics: Encodable {
        let fixture: String
        let counters: [String: Int]
        let memory: [String: Int]
        let timing: [String: Double]
    }

    /// Physical memory footprint of this process (the number Xcode's memory gauge shows), via
    /// `TASK_VM_INFO.phys_footprint`. A failed query is unavailable, never a zero-byte improvement.
    static func processFootprintBytes() throws -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rebound, &count)
            }
        }
        return try validatedFootprint(result: result, bytes: info.phys_footprint)
    }

    enum CaptureError: Error, Equatable {
        case footprintUnavailable(kern_return_t)
        case invalidFootprint
    }

    /// Separate validation permits deterministic failure tests without depending on kernel failures.
    static func validatedFootprint(result: kern_return_t, bytes: UInt64) throws -> Int {
        guard result == KERN_SUCCESS else { throw CaptureError.footprintUnavailable(result) }
        guard let value = Int(exactly: bytes), value > 0 else { throw CaptureError.invalidFootprint }
        return value
    }

    /// The p-th percentile (0...1) of `values` using the same nearest-rank rule as the baseline harness.
    static func percentile(_ values: [Double], _ p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let index = max(0, min(sorted.count - 1, Int((Double(sorted.count) * p).rounded(.up)) - 1))
        return sorted[index]
    }

    /// Builds the metric record for one fixture from a settled frame's `stats`, the measured CPU/GPU
    /// millisecond samples, and the live `deviceAllocatedBytes`.
    static func capture(
        fixture: String,
        stats: RendererStats,
        cpuActiveMs: [Double],
        cpuFrameMs: [Double],
        gpuMs: [Double],
        deviceAllocatedBytes: Int
    ) throws -> FixtureMetrics {
        let counters: [String: Int] = [
            "forwardMeshDrawCallCount": stats.forwardMeshDrawCallCount,
            "instancedDrawCallCount": stats.instancedDrawCallCount,
            "drawnMeshInstanceCount": stats.drawnMeshInstanceCount,
            "drawnTriangleCount": stats.drawnTriangleCount,
            "largestInstanceBatch": stats.largestInstanceBatch,
            "instanceBufferByteCount": stats.instanceBufferByteCount,
            "instancingFallbackCount": stats.instancingFallbackCount,
            "culledMeshCount": stats.culledMeshCount,
            "lightCount": stats.lightCount,
            // The submitted-light count alone cannot prove a many-light fixture is being shaded: a light
            // can reach the renderer and still miss a dense tile's 64-entry list. Gate both so a future
            // budget change cannot look green while quietly losing light in tiles.
            "forwardTileLightOverflowCount": stats.forwardTileLightOverflowCount,
            // Redundant per-encode re-uploads of byte-identical light data. Gated
            // so the dedupe cannot silently regress once it lands.
            "forwardLightRingWriteCount": stats.forwardLightRingWriteCount,
            "indexEntriesUpdatedCount": stats.indexEntriesUpdatedCount,
            "indexRebuildCount": stats.indexRebuildCount,
            "meshUploadCount": stats.meshUploadCount,
            "textureUploadCount": stats.textureUploadCount,
        ]
        let memory: [String: Int] = [
            "rendererCacheBytes": stats.totalResourceMemoryByteCount,
            "deviceAllocatedBytes": deviceAllocatedBytes,
            "processFootprintBytes": try processFootprintBytes(),
        ]
        let timing: [String: Double] = [
            "cpuActiveMsP95": percentile(cpuActiveMs, 0.95),
            "cpuFrameMsP95": percentile(cpuFrameMs, 0.95),
            "gpuMsP95": percentile(gpuMs, 0.95),
        ]
        return FixtureMetrics(fixture: fixture, counters: counters, memory: memory, timing: timing)
    }

    /// Writes `<fixture>.json` into `ATOMIC_PERF_JSON_DIR` when set. No-op otherwise, so leaving the
    /// call in the harness costs nothing on ordinary runs.
    static func writeIfEnabled(_ metrics: FixtureMetrics) throws {
        guard let directory = outputDirectory else { return }
        let url = URL(fileURLWithPath: directory)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(metrics)
        let fileURL = url.appendingPathComponent("\(metrics.fixture).json")
        try data.write(to: fileURL, options: .atomic)
    }
}
