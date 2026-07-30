import Foundation
import QuartzCore

/// Thread-safe holder for timing data from the most recently completed command buffers.
///
/// Command buffer completion handlers run off the main thread, so the measured
/// GPU duration and completed-frame cadence are parked here and picked up by
/// the next frame's stats on the main thread. The values are therefore always
/// one frame late.
final class MetalGPUFrameTimeStore: @unchecked Sendable {
    private let lock = NSLock()
    private var storedSeconds: Double = 0
    private var previousCompletionTime: CFTimeInterval?
    private var storedFramesPerSecond: Double = 0

    var lastFrameSeconds: Double {
        lock.lock()
        defer { lock.unlock() }
        return storedSeconds
    }

    var completedFramesPerSecond: Double {
        lock.lock()
        defer { lock.unlock() }
        return storedFramesPerSecond
    }

    private var pendingPartialSeconds: Double = 0

    /// Adds one command buffer's GPU span to the frame currently completing, ahead of the frame-final
    /// ``record(seconds:completedAt:)``.
    ///
    /// A frame that splits its GPU work across several command buffers (the path-traced preview: the
    /// heavy trace buffer, then the chrome buffer carrying the slot handler) must report the **sum** —
    /// recording only the final buffer is how an 8×-sample trace reported a flat sub-millisecond GPU
    /// time. Partials accumulate until the final record folds them in and clears
    /// the accumulator. Buffers on one queue complete in commit order, so every partial for a frame
    /// lands before that frame's final record.
    func recordPartial(seconds: Double) {
        lock.lock()
        defer { lock.unlock() }
        pendingPartialSeconds += max(seconds, 0)
    }

    func record(seconds: Double) {
        record(seconds: seconds, completedAt: CACurrentMediaTime())
    }

    func record(seconds: Double, completedAt timestamp: CFTimeInterval) {
        lock.lock()
        defer { lock.unlock() }
        // Backends that cannot measure GPU time report zero or negative spans. A multi-buffer frame's
        // parked partial spans join here so the published number covers the whole frame's GPU work.
        storedSeconds = max(seconds, 0) + pendingPartialSeconds
        pendingPartialSeconds = 0
        if let previousCompletionTime {
            let frameInterval = timestamp - previousCompletionTime
            if frameInterval > 0 {
                let instantaneousFramesPerSecond = 1 / frameInterval
                storedFramesPerSecond = storedFramesPerSecond > 0
                    ? storedFramesPerSecond * 0.9 + instantaneousFramesPerSecond * 0.1
                    : instantaneousFramesPerSecond
            }
        }
        previousCompletionTime = timestamp
    }
}

/// Thread-safe holder for the per-pass GPU timing buckets from the most recently completed command
/// buffer, sitting beside ``MetalGPUFrameTimeStore``.
///
/// The realtime raster path (when a host opted into ``Renderer/collectsPassTimings`` and the device
/// supports timestamp counter sampling) stamps a GPU timestamp between each render-graph pass; the
/// command-buffer completion handler resolves those timestamps, converts them to per-pass milliseconds,
/// and parks the buckets here. Like the whole-frame GPU time, they are read back by the next frame's
/// stats on the main thread, so the published values are always one frame late. When sampling is off or
/// unsupported the store stays empty and ``lastFramePassTimings`` returns `[]`.
final class MetalGPUPassTimingStore: @unchecked Sendable {
    private let lock = NSLock()
    private var storedPassTimings: [RendererPassTiming] = []

    /// The per-pass buckets from the most recently completed frame, or `[]` when none were sampled.
    var lastFramePassTimings: [RendererPassTiming] {
        lock.lock()
        defer { lock.unlock() }
        return storedPassTimings
    }

    /// Replaces the parked buckets with the ones resolved from a just-completed command buffer. Pass
    /// `[]` to clear (e.g. a frame that sampled nothing) so a stale breakdown never lingers.
    func record(passTimings: [RendererPassTiming]) {
        lock.lock()
        defer { lock.unlock() }
        storedPassTimings = passTimings
    }
}

struct MetalFrameTiming {
    private struct CPUFrameTimeAggregate {
        var average: Double
        var minimum: Double
        var maximum: Double
    }

    private var cpuFrameTimeSamples: [(timestamp: CFTimeInterval, duration: Double)] = []
    private let cpuFrameTimeSampleWindowSeconds: CFTimeInterval = 1.0

    /// Resolves the public active-encode metric. Submitted raster frames publish explicit main/worker
    /// phases so asynchronous queueing, worker-side drawable availability, and the main completion hop
    /// cannot masquerade as command-encoding work. Early exits and non-phased paths retain the historical
    /// wall-minus-known-waits fallback.
    static func cpuEncodeTime(
        frameTime: Double,
        mainDrawableWait: Double,
        frameThrottleWait: Double,
        mainPreparation: Double,
        mainCompletion: Double,
        workerEncode: Double
    ) -> Double {
        let mainPreparation = max(0, mainPreparation)
        let mainCompletion = max(0, mainCompletion)
        let workerEncode = max(0, workerEncode)
        if mainPreparation > 0 || mainCompletion > 0 || workerEncode > 0 {
            return mainPreparation + mainCompletion + workerEncode
        }
        return max(0, frameTime - mainDrawableWait - frameThrottleWait)
    }

    mutating func updateCPUFrameTimeAggregate(
        for stats: inout RendererStats,
        previousStats: RendererStats,
        at timestamp: CFTimeInterval
    ) {
        guard stats.didRenderFrame else {
            stats.cpuAverageFrameTimeSeconds = previousStats.cpuAverageFrameTimeSeconds
            stats.cpuMinimumFrameTimeSeconds = previousStats.cpuMinimumFrameTimeSeconds
            stats.cpuMaximumFrameTimeSeconds = previousStats.cpuMaximumFrameTimeSeconds
            return
        }

        let cutoff = timestamp - cpuFrameTimeSampleWindowSeconds
        cpuFrameTimeSamples.append((timestamp, stats.cpuFrameTimeSeconds))
        cpuFrameTimeSamples.removeAll { $0.timestamp < cutoff }

        let aggregate = cpuFrameTimeAggregate()
        stats.cpuAverageFrameTimeSeconds = aggregate.average
        stats.cpuMinimumFrameTimeSeconds = aggregate.minimum
        stats.cpuMaximumFrameTimeSeconds = aggregate.maximum
    }

    private func cpuFrameTimeAggregate() -> CPUFrameTimeAggregate {
        guard let first = cpuFrameTimeSamples.first else {
            return CPUFrameTimeAggregate(average: 0, minimum: 0, maximum: 0)
        }

        var total = 0.0
        var minimum = first.duration
        var maximum = first.duration

        for sample in cpuFrameTimeSamples {
            total += sample.duration
            minimum = min(minimum, sample.duration)
            maximum = max(maximum, sample.duration)
        }

        return CPUFrameTimeAggregate(
            average: total / Double(cpuFrameTimeSamples.count),
            minimum: minimum,
            maximum: maximum
        )
    }
}
