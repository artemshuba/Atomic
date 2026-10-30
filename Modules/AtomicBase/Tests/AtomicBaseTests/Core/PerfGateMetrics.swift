import Darwin
import Foundation
@testable import AtomicBase

/// Emits machine-readable metrics and raw observations for the 1.0 perf/memory regression gate. Purely additive to the measurement harness: `ScaleBaselineTests` already renders each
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

    struct Observations: Encodable {
        let viewportPixels: [Int]
        let rasterSampleCount: Int
        let rasterResolutionScale: Float
        let warmupFrames: Int
        let cpuWorkerEncodeMs: [Double]
        let cpuActiveMs: [Double]
        let cpuFrameMs: [Double]
        let gpuMs: [Double]
        let controlCpuFrameMs: [Double]
        let controlGpuMs: [Double]
    }

    struct FixtureMetrics: Encodable {
        let fixture: String
        let counters: [String: Int]
        let memory: [String: Int]
        let timing: [String: Double]
        let observations: Observations
        // Raw samples are written beside the metric files, not mixed into the numeric schema.
        private enum CodingKeys: String, CodingKey { case fixture, counters, memory, timing }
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
        case timingUnavailable(String)
        case unknownCounter(String)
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
        cpuWorkerEncodeMs: [Double],
        cpuFrameMs: [Double],
        gpuMs: [Double],
        deviceAllocatedBytes: Int,
        shadowMapLightCount: Int,
        viewportSize: CGSize,
        rasterResolutionScale: Float,
        warmupFrames: Int,
        controlCpuFrameMs: [Double] = [],
        controlGpuMs: [Double] = [],
        counterTotals: [String: Int] = [:]
    ) throws -> FixtureMetrics {
        try validateTimingSamples(cpuWorkerEncodeMs, name: "cpuWorkerEncodeMs")
        try validateTimingSamples(cpuActiveMs, name: "cpuActiveMs")
        try validateTimingSamples(cpuFrameMs, name: "cpuFrameMs")
        try validateTimingSamples(gpuMs, name: "gpuMs")
        var counters: [String: Int] = [
            "forwardMeshDrawCallCount": stats.forwardMeshDrawCallCount,
            "instancedDrawCallCount": stats.instancedDrawCallCount,
            "drawnMeshInstanceCount": stats.drawnMeshInstanceCount,
            "drawnTriangleCount": stats.drawnTriangleCount,
            "largestInstanceBatch": stats.largestInstanceBatch,
            "instanceBufferByteCount": stats.instanceBufferByteCount,
            "instancingFallbackCount": stats.instancingFallbackCount,
            "culledMeshCount": stats.culledMeshCount,
            "lightCount": stats.lightCount,
            "shadowMapLightCount": shadowMapLightCount,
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
            // Frame-path resource work (world-streaming referee): 0 on every settled static fixture.
            "synchronousTextureLoadCount": stats.synchronousTextureLoadCount,
            "framePathUploadByteCount": stats.framePathUploadByteCount,
            "textureRedecodeCount": stats.textureRedecodeCount,
            "meshBufferReuploadCount": stats.meshBufferReuploadCount,
        ]
        // A moving workload gates its run totals instead of one settled frame (streamGrid).
        for (name, total) in counterTotals {
            guard counters[name] != nil else { throw CaptureError.unknownCounter(name) }
            counters[name] = total
        }
        let memory: [String: Int] = [
            "rendererCacheBytes": stats.totalResourceMemoryByteCount,
            "deviceAllocatedBytes": deviceAllocatedBytes,
            "processFootprintBytes": try processFootprintBytes(),
        ]
        let timing: [String: Double] = [
            "cpuWorkerEncodeMsP95": percentile(cpuWorkerEncodeMs, 0.95),
            "cpuActiveMsP95": percentile(cpuActiveMs, 0.95),
            "cpuFrameMsP95": percentile(cpuFrameMs, 0.95),
            "gpuMsP95": percentile(gpuMs, 0.95),
        ]
        return FixtureMetrics(fixture: fixture, counters: counters, memory: memory, timing: timing,
            observations: Observations(viewportPixels: [Int(viewportSize.width), Int(viewportSize.height)],
                rasterSampleCount: stats.rasterSampleCount, rasterResolutionScale: rasterResolutionScale,
                warmupFrames: warmupFrames, cpuWorkerEncodeMs: cpuWorkerEncodeMs, cpuActiveMs: cpuActiveMs, cpuFrameMs: cpuFrameMs, gpuMs: gpuMs,
                controlCpuFrameMs: controlCpuFrameMs, controlGpuMs: controlGpuMs))
    }

    static func validateTimingSamples(_ samples: [Double], name: String) throws {
        guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw CaptureError.timingUnavailable(name)
        }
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
        let sampleDirectory = url.appendingPathComponent("samples", isDirectory: true)
        try FileManager.default.createDirectory(at: sampleDirectory, withIntermediateDirectories: true)
        try encoder.encode(metrics.observations).write(
            to: sampleDirectory.appendingPathComponent("\(metrics.fixture).json"), options: .atomic)
    }
}
