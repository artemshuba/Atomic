import Foundation

struct MetalFrameTiming {
    private struct CPUFrameTimeAggregate {
        var average: Double
        var minimum: Double
        var maximum: Double
    }

    private var previousFrameStartTime: CFTimeInterval?
    private var cpuFrameTimeSamples: [(timestamp: CFTimeInterval, duration: Double)] = []
    private let cpuFrameTimeSampleWindowSeconds: CFTimeInterval = 1.0

    mutating func measuredFramesPerSecond(at frameStart: CFTimeInterval, previousFPS: Double) -> Double {
        defer {
            previousFrameStartTime = frameStart
        }

        guard let previousFrameStartTime else {
            return 0
        }

        let frameInterval = frameStart - previousFrameStartTime
        guard frameInterval > 0 else {
            return previousFPS
        }

        let instantaneousFramesPerSecond = 1 / frameInterval
        guard previousFPS > 0 else {
            return instantaneousFramesPerSecond
        }

        return previousFPS * 0.9 + instantaneousFramesPerSecond * 0.1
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
