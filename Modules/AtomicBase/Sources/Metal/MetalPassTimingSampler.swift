import Foundation
import Metal

/// Lightweight per-pass GPU timing for the realtime raster render graph, using a
/// `MTLCounterSampleBuffer` of timestamp counters sampled at **stage boundaries**.
///
/// ## Why stage-boundary sampling via a standalone blit encoder
///
/// The render graph's passes each encode their own render/compute encoders inside opaque `execute`
/// closures (via the per-pass helper types), so there is no single place to attach
/// `sampleBufferAttachments` on every pass descriptor. Instead this sampler stamps a boundary timestamp
/// *between* passes with a tiny **blit encoder** whose blit-pass descriptor samples a timestamp at its
/// start-of-encoder stage boundary (`MTLBlitPassDescriptor.sampleBufferAttachments`). The encoder does
/// only a trivial 16-byte scratch copy (a stamp encoder with *no* GPU work does not reliably register
/// its boundary timestamp), so this brackets a render pass, a compute pass, or a blit pass identically
/// without touching any pass helper. `N` passes produce `N + 1` boundary timestamps; pass *i*'s GPU cost
/// is `timestamp[i+1] - timestamp[i]`, so consecutive buckets abut and their sum is the span from the
/// first pass's start to the last pass's end.
///
/// `.atStageBoundary` (not `.atBlitBoundary`) is the right gate: modern Apple-silicon GPUs advertise
/// stage-boundary sampling — which covers render, compute, **and blit** encoder stage boundaries — but
/// **not** the blit-encoder `sampleCounters(...)` method (`.atBlitBoundary`). Stage-boundary sampling is
/// therefore the portable choice for the realtime raster path this feature targets.
///
/// ## Device support
///
/// Only usable when the device advertises `supportsCounterSampling(.atStageBoundary)` **and** exposes a
/// timestamp counter set. ``make(device:)`` returns `nil` otherwise, so a frame simply never samples and
/// ``RendererStats/passTimingsMilliseconds`` stays empty — no error, no fallback cost.
///
/// ## Unit conversion
///
/// Timestamp counters are raw GPU ticks in an unspecified domain. Rather than correlate ticks→seconds
/// with a separate `MTLDevice.sampleTimestamps` call, ``resolve(sampleBuffer:sampleCount:frameGPUSeconds:passNames:)``
/// scales the tick span to the command buffer's already-reported whole-frame GPU time
/// (`gpuEndTime - gpuStartTime`, in seconds). This is unit-safe on every backend and makes the buckets
/// sum to that sampled span by construction. The sum is therefore slightly *less* than the whole-frame
/// GPU time (by the command-buffer setup before the first sampled pass and teardown after the last),
/// which is documented on the public field.
///
/// Internal engine utility — not part of the public API.
final class MetalPassTimingSampler {
    /// Maximum boundary timestamps a single frame's sample buffer holds. The realtime raster graph has
    /// well under this many passes (~12 in the heaviest configuration); the cap keeps the per-frame
    /// allocation bounded and lets a frame that would exceed it skip sampling rather than overflow.
    static let maximumSampleCount = 32

    private let device: MTLDevice
    private let counterSet: MTLCounterSet
    /// Tiny private scratch buffers copied byte-for-byte inside each boundary encoder. A stamp encoder
    /// that does *no* GPU work does not reliably register its stage-boundary timestamp (the trailing
    /// boundary, with nothing after it, resolves to 0 on Apple silicon), so each boundary encoder does a
    /// trivial 16-byte private→private copy — enough real work to anchor the timestamp, far too small to
    /// affect the frame's GPU time. Allocated once and reused across frames.
    private let scratchSource: MTLBuffer
    private let scratchDestination: MTLBuffer
    /// Byte count of the per-boundary anchor copy — a single cache line, negligible GPU work.
    private static let scratchByteCount = 16

    private init(device: MTLDevice, counterSet: MTLCounterSet, scratchSource: MTLBuffer, scratchDestination: MTLBuffer) {
        self.device = device
        self.counterSet = counterSet
        self.scratchSource = scratchSource
        self.scratchDestination = scratchDestination
    }

    /// Creates a sampler if `device` supports timestamp counter sampling at a stage boundary and exposes
    /// a timestamp counter set; otherwise `nil` (the frame then never samples and reports empty pass
    /// timings).
    static func make(device: MTLDevice) -> MetalPassTimingSampler? {
        guard device.supportsCounterSampling(.atStageBoundary) else { return nil }
        guard let counterSets = device.counterSets,
              let timestampSet = timestampCounterSet(in: counterSets) else { return nil }
        guard let scratchSource = device.makeBuffer(length: scratchByteCount, options: .storageModePrivate),
              let scratchDestination = device.makeBuffer(length: scratchByteCount, options: .storageModePrivate) else {
            return nil
        }
        return MetalPassTimingSampler(
            device: device, counterSet: timestampSet,
            scratchSource: scratchSource, scratchDestination: scratchDestination)
    }

    /// Finds the timestamp counter set among `counterSets`. Devices name it by the common
    /// `MTLCommonCounterSet.timestamp` set name (`"timestamp"`); the individual counter within it may be
    /// the common `"timestamp"` or a vendor spelling (e.g. Apple silicon exposes `"GPUTimestamp"`), so
    /// the set is matched by name and any counter in it is accepted, with a name-substring fallback.
    private static func timestampCounterSet(in counterSets: [MTLCounterSet]) -> MTLCounterSet? {
        if let byCommonName = counterSets.first(where: {
            $0.name == MTLCommonCounterSet.timestamp.rawValue && !$0.counters.isEmpty
        }) {
            return byCommonName
        }
        return counterSets.first { $0.name.lowercased().contains("timestamp") && !$0.counters.isEmpty }
    }

    /// Allocates a fresh sample buffer holding up to `count` boundary timestamps (a frame allocates one
    /// per frame, sized to `passCount + 1`, clamped to ``maximumSampleCount``). Returns `nil` if the
    /// buffer cannot be created, so the frame falls back to no sampling.
    func makeSampleBuffer(count: Int) -> MTLCounterSampleBuffer? {
        let clamped = max(1, min(count, Self.maximumSampleCount))
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = counterSet
        descriptor.storageMode = .shared
        descriptor.sampleCount = clamped
        return try? device.makeCounterSampleBuffer(descriptor: descriptor)
    }

    /// Stamps a boundary timestamp into `sampleBuffer` at `index` using a blit encoder on `commandBuffer`
    /// whose blit-pass descriptor samples a timestamp at its start-of-encoder stage boundary. The encoder
    /// does a trivial 16-byte scratch copy so the boundary timestamp reliably registers (see
    /// ``scratchSource``); `MTLCounterDontSample` on the end index leaves that slot unwritten (a single
    /// boundary sample per encoder).
    func sampleBoundary(
        into commandBuffer: MTLCommandBuffer,
        sampleBuffer: MTLCounterSampleBuffer,
        index: Int
    ) {
        guard index < sampleBuffer.sampleCount else { return }
        let descriptor = MTLBlitPassDescriptor()
        guard let attachment = descriptor.sampleBufferAttachments[0] else { return }
        attachment.sampleBuffer = sampleBuffer
        attachment.startOfEncoderSampleIndex = index
        attachment.endOfEncoderSampleIndex = MTLCounterDontSample
        guard let blit = commandBuffer.makeBlitCommandEncoder(descriptor: descriptor) else { return }
        blit.copy(
            from: scratchSource, sourceOffset: 0,
            to: scratchDestination, destinationOffset: 0, size: Self.scratchByteCount)
        blit.endEncoding()
    }

    /// Mutable per-frame state shared between the render-graph `boundary` hook (which stamps timestamps
    /// and accumulates the executed pass names, on the encoding thread) and the command-buffer
    /// completion handler (which resolves the buffer off-main). The two never run concurrently — the
    /// completion handler fires only after the command buffer completes, which is strictly after
    /// encoding finishes — so the fields are plain `var`s and the box is `@unchecked Sendable`.
    final class PassTimingFrameContext: @unchecked Sendable {
        let sampler: MetalPassTimingSampler
        let sampleBuffer: MTLCounterSampleBuffer
        /// Boundary timestamps stamped so far; also the next sample index to write.
        var sampleCount = 0
        /// Executed pass names in order; `passNames[i]` is bracketed by samples `i` and `i + 1`.
        var passNames: [String] = []

        init(sampler: MetalPassTimingSampler, sampleBuffer: MTLCounterSampleBuffer) {
            self.sampler = sampler
            self.sampleBuffer = sampleBuffer
        }
    }

    /// Resolves `sampleCount` boundary timestamps into per-pass buckets.
    ///
    /// `passNames[i]` is the name of the pass whose GPU cost is `timestamp[i+1] - timestamp[i]`, so
    /// `passNames.count` must be `sampleCount - 1`. Tick deltas are scaled to seconds via
    /// `frameGPUSeconds / totalTicks` (see the type doc) and reported as milliseconds. Returns `[]` when
    /// the buffer cannot be resolved, any boundary is an error value, or the tick span is non-positive
    /// (so a bad read never publishes garbage buckets).
    func resolve(
        sampleBuffer: MTLCounterSampleBuffer,
        sampleCount: Int,
        frameGPUSeconds: Double,
        passNames: [String]
    ) -> [RendererPassTiming] {
        guard sampleCount >= 2, passNames.count == sampleCount - 1, frameGPUSeconds > 0 else { return [] }
        guard let data = try? sampleBuffer.resolveCounterRange(0..<sampleCount),
              data.count >= MemoryLayout<MTLCounterResultTimestamp>.stride * sampleCount else {
            return []
        }

        let timestamps: [UInt64] = data.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            return (0..<sampleCount).map { base[$0].timestamp }
        }
        // `MTLCounterErrorValue` (~0) marks a sample the GPU could not write; any error voids the frame.
        if timestamps.contains(MTLCounterErrorValue) { return [] }
        // Timestamps must be monotonically non-decreasing for the deltas to be meaningful.
        for pair in zip(timestamps, timestamps.dropFirst()) where pair.1 < pair.0 { return [] }

        let totalTicks = timestamps[sampleCount - 1] - timestamps[0]
        guard totalTicks > 0 else { return [] }
        let secondsPerTick = frameGPUSeconds / Double(totalTicks)

        return (0..<passNames.count).map { i in
            let deltaTicks = timestamps[i + 1] - timestamps[i]
            return RendererPassTiming(
                name: passNames[i],
                gpuMilliseconds: Double(deltaTicks) * secondsPerTick * 1000
            )
        }
    }
}
