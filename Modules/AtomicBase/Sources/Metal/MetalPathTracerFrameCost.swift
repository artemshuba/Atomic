import Foundation
import Metal
import os

/// What tracing one pixel has cost the live path tracer lately, from the GPU time of its trace encoder.
///
/// The trace encoder is timed on its own, by timestamps at its start and end, when the device has a timestamp
/// counter set; otherwise by its whole command buffer. The difference matters: the rest of a frame (resolve,
/// composite, chrome) costs about the same however few pixels a slice traces, and counted into the pixels'
/// cost it made each slice look dearer than it was, so the slicing cut samples ever finer and left the GPU
/// idle for half of every frame.
///
/// Command buffers complete on Metal's own threads, so the record is guarded by a lock. The estimate is a
/// running blend, so one slow frame (a material bake, the system busy) does not swing the slicing at once.
final class MetalPathTracerFrameCost: @unchecked Sendable {
    /// Weight of the newest frame in the blended estimate.
    private static let newestWeight = 0.25
    /// Shortest stretch, nanoseconds, between the CPU/GPU timestamp correlations that convert GPU ticks to
    /// time: closer pairs give a noisy scale, and frames timed before it are not recorded.
    private static let minimumCorrelationNanoseconds: UInt64 = 50_000_000

    private let device: MTLDevice
    /// The device's timestamp counter set, when it can sample at a compute encoder's start and end.
    private let timestampCounterSet: MTLCounterSet?
    private let originCPUTimestamp: MTLTimestamp
    private let originGPUTimestamp: MTLTimestamp
    private let lock = OSAllocatedUnfairLock<Double?>(initialState: nil)

    /// GPU milliseconds per traced pixel, or nil before any frame has completed.
    var millisecondsPerPixel: Double? {
        lock.withLock { $0 }
    }

    init(device: MTLDevice) {
        self.device = device
        timestampCounterSet = device.supportsCounterSampling(.atStageBoundary)
            ? device.counterSets?.first { $0.name.lowercased().contains("timestamp") && !$0.counters.isEmpty }
            : nil
        let origin = device.sampleTimestamps()
        originCPUTimestamp = origin.cpu
        originGPUTimestamp = origin.gpu
    }

    /// Opens the trace encoder of a frame that traces `pixels` pixels, timed so that the frame's cost is
    /// recorded once `commandBuffer` completes.
    func makeTimedEncoder(commandBuffer: MTLCommandBuffer, pixels: Int) -> MTLComputeCommandEncoder? {
        guard let sampleBuffer = makeSampleBuffer() else {
            commandBuffer.addCompletedHandler { [self] buffer in
                record(milliseconds: (buffer.gpuEndTime - buffer.gpuStartTime) * 1000, pixels: pixels)
            }
            return commandBuffer.makeComputeCommandEncoder()
        }

        let descriptor = MTLComputePassDescriptor()
        if let attachment = descriptor.sampleBufferAttachments[0] {
            attachment.sampleBuffer = sampleBuffer
            attachment.startOfEncoderSampleIndex = 0
            attachment.endOfEncoderSampleIndex = 1
        }
        let timing = EncoderTiming(cost: self, sampleBuffer: sampleBuffer, pixels: pixels)
        commandBuffer.addCompletedHandler { _ in timing.record() }
        return commandBuffer.makeComputeCommandEncoder(descriptor: descriptor)
    }

    /// Folds in a completed frame that traced `pixels` pixels in `milliseconds` of GPU time.
    func record(milliseconds: Double, pixels: Int) {
        guard milliseconds > 0, milliseconds.isFinite, pixels > 0 else { return }

        let perPixel = milliseconds / Double(pixels)
        lock.withLock { estimate in
            estimate = estimate.map { $0 + (perPixel - $0) * Self.newestWeight } ?? perPixel
        }
    }

    /// Forgets the estimate, for a scene whose cost has nothing to do with the last one's.
    func reset() {
        lock.withLock { $0 = nil }
    }

    private func makeSampleBuffer() -> MTLCounterSampleBuffer? {
        guard let timestampCounterSet else { return nil }

        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = timestampCounterSet
        descriptor.storageMode = .shared
        descriptor.sampleCount = 2
        return try? device.makeCounterSampleBuffer(descriptor: descriptor)
    }

    /// Records the span between an encoder's two timestamps. An unwritten or backwards pair, or a tick scale
    /// not yet settled, drops the frame instead of recording a wrong cost.
    private func record(sampleBuffer: MTLCounterSampleBuffer, pixels: Int) {
        guard let data = try? sampleBuffer.resolveCounterRange(0..<2),
              data.count >= MemoryLayout<MTLCounterResultTimestamp>.stride * 2 else { return }
        let stamps: [UInt64] = data.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            return [base[0].timestamp, base[1].timestamp]
        }
        guard stamps[0] != MTLCounterErrorValue, stamps[1] != MTLCounterErrorValue, stamps[1] > stamps[0] else {
            return
        }

        let now = device.sampleTimestamps()
        guard now.cpu > originCPUTimestamp + Self.minimumCorrelationNanoseconds,
              now.gpu > originGPUTimestamp else { return }

        let nanosecondsPerTick = Double(now.cpu - originCPUTimestamp) / Double(now.gpu - originGPUTimestamp)
        record(milliseconds: Double(stamps[1] - stamps[0]) * nanosecondsPerTick / 1_000_000, pixels: pixels)
    }

    /// Carries the non-`Sendable` sample buffer into the command buffer's completion handler, which runs
    /// strictly after encoding finished with it.
    private final class EncoderTiming: @unchecked Sendable {
        private let cost: MetalPathTracerFrameCost
        private let sampleBuffer: MTLCounterSampleBuffer
        private let pixels: Int

        init(cost: MetalPathTracerFrameCost, sampleBuffer: MTLCounterSampleBuffer, pixels: Int) {
            self.cost = cost
            self.sampleBuffer = sampleBuffer
            self.pixels = pixels
        }

        func record() {
            cost.record(sampleBuffer: sampleBuffer, pixels: pixels)
        }
    }
}
