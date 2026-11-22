import Foundation
import QuartzCore

/// Thread-safe holder for timing data from the most recently completed command buffers.
///
/// Command buffer completion handlers run off the main thread, so the measured
/// GPU duration and completed-frame cadence are parked here and picked up by
/// the next frame's stats on the main thread. The values are therefore always
/// one frame late.
final class MetalGPUFrameTimeStore: @unchecked Sendable {
    /// Weight of the newest completion interval in the running average.
    private static let intervalSmoothing = 0.1
    /// A gap between completions longer than this, in seconds, is the viewport idling, not a slow
    /// frame: the average starts over from the next interval instead of averaging the pause in.
    static let idleGapSeconds: CFTimeInterval = 1

    private let lock = NSLock()
    private var storedSeconds: Double = 0
    private var previousCompletionTime: CFTimeInterval?
    /// Running average of the time between completed frames; `nil` until two frames completed in a row.
    private var smoothedInterval: Double?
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

    func record(seconds: Double) {
        record(seconds: seconds, completedAt: CACurrentMediaTime())
    }

    func record(seconds: Double, completedAt timestamp: CFTimeInterval) {
        lock.lock()
        defer { lock.unlock() }
        // The completion group supplies the sum for one fully successful frame. No shared partial
        // accumulator can carry a failed frame's GPU time into a later successful frame.
        storedSeconds = max(seconds, 0)
        // The rate is the inverse of the average interval, not an average of per-frame rates: frames
        // completing in bursts (one right behind another, then a long wait) would otherwise read as
        // hundreds of frames per second while the viewport updates a few times a second.
        if let previousCompletionTime {
            let frameInterval = timestamp - previousCompletionTime
            if frameInterval > Self.idleGapSeconds {
                smoothedInterval = nil
            } else if frameInterval > 0 {
                let interval = smoothedInterval.map {
                    $0 + (frameInterval - $0) * Self.intervalSmoothing
                } ?? frameInterval
                smoothedInterval = interval
                storedFramesPerSecond = 1 / interval
            }
        }
        previousCompletionTime = timestamp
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
