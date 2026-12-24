import CoreAudio
import Foundation
import Synchronization

/// Calls a group's callback once per cycle of the device and hands the samples to its sources.
///
/// The system asks every source separately, one after another, with the same host time in one cycle. The first source
/// of a cycle has the block rendered, and the others read what is already there. Sources that started in different
/// cycles may want a frame more or less, because each has its own converter to the device's rate.
final class SoundGroupRenderer: Sendable {
    /// Where one source reads.
    private struct Reader {
        /// The next frame, counted from the group's first.
        var frame = 0
        /// The last cycle that asked.
        var cycle = -1
    }

    /// What only the thread inside ``read(_:frameCount:hostTime:into:)`` touches.
    private struct State {
        var hostTime: UInt64 = 0
        var cycle = 0
        /// Sources that asked in this cycle.
        var askers = 0
        /// Where this cycle begins, and the furthest frame any source has read.
        var start = 0
        var end = 0
        /// The frames in memory reach from `base` to `produced`.
        var base = 0
        var produced = 0
        /// Everything from this frame on is silent so far.
        var silence = 0
        /// Frames spent waiting for all sources to be asked.
        var waited = 0
    }

    /// Frames kept ready beyond the longest request, so that a source that wants one more needs no extra call.
    static let reserve = 2
    /// Frames kept behind the start of a cycle for a source that is slightly late.
    private static let history = 2
    /// The longest request of one cycle.
    private static let longestRequest = 16_384
    /// Sources of a new device start within a few cycles of each other. The group waits for the last one this long.
    private static let longestWaitSeconds = 0.5

    let transport: SoundTransport
    let sampleRate: Double

    private let render: @Sendable (SoundGroupBlock) -> Void
    private let sourceCount: Int
    private let channelCount: Int
    /// Frames in memory per channel.
    private let length: Int
    private nonisolated(unsafe) let samples: UnsafeMutablePointer<Float>
    private nonisolated(unsafe) let channels: UnsafeMutableBufferPointer<UnsafeMutablePointer<Float>>
    private nonisolated(unsafe) let firstChannels: UnsafeMutableBufferPointer<Int>
    private nonisolated(unsafe) let readers: UnsafeMutableBufferPointer<Reader>
    private let isRendering = Atomic<Bool>(false)
    private let mustWaitForAll = Atomic<Bool>(false)
    private nonisolated(unsafe) var state = State()

    init(sampleRate: Double, channelCounts: [Int], render: @escaping @Sendable (SoundGroupBlock) -> Void) {
        self.sampleRate = sampleRate
        self.render = render
        transport = SoundTransport(sampleRate: sampleRate)
        sourceCount = channelCounts.count
        channelCount = channelCounts.reduce(0, +)

        length = Self.longestRequest + Self.history + Self.reserve
        samples = .allocate(capacity: length * channelCount)
        samples.initialize(repeating: 0, count: length * channelCount)
        channels = .allocate(capacity: channelCount)
        for channel in 0..<channelCount { channels.initializeElement(at: channel, to: samples + channel * length) }
        firstChannels = .allocate(capacity: sourceCount)
        var next = 0
        for (source, count) in channelCounts.enumerated() {
            firstChannels.initializeElement(at: source, to: next)
            next += count
        }
        readers = .allocate(capacity: sourceCount)
        readers.initialize(repeating: Reader())
    }

    deinit {
        samples.deallocate()
        channels.deallocate()
        firstChannels.deallocate()
        readers.deallocate()
    }

    /// Holds the content until every source is asked. Call it before a device gets the sources.
    func waitForAll() {
        mustWaitForAll.store(true, ordering: .releasing)
    }

    /// Copies the samples of one source. Returns false if there are none.
    func read(
        _ source: Int, frameCount: Int, hostTime: UInt64, into buffers: UnsafeMutableAudioBufferListPointer
    ) -> Bool {
        guard !isRendering.exchange(true, ordering: .acquiring) else { return false }
        defer { isRendering.store(false, ordering: .releasing) }

        let isNewCycle = hostTime != state.hostTime
        if isNewCycle { finishCycle() }
        // A source that was not asked in the last cycle joins the others where they are now.
        let isContinuing = readers[source].cycle >= state.cycle - (isNewCycle ? 0 : 1)
        if isNewCycle { beginCycle(hostTime, at: isContinuing ? readers[source].frame : state.end) }
        let isWithinMemory = readers[source].frame >= state.base && readers[source].frame <= state.produced
        let start = isContinuing && isWithinMemory ? readers[source].frame : state.start
        guard start - state.base + frameCount + Self.reserve <= length else { return false }

        readers[source] = Reader(frame: start + frameCount, cycle: state.cycle)
        state.askers += 1

        // The first source of a cycle fills the reserve, so that the others need no call of their own.
        let missing = start + frameCount + Self.reserve - state.produced
        if missing > (isNewCycle ? 0 : Self.reserve) { produce(missing) }
        state.end = max(state.end, start + frameCount)
        for (index, buffer) in buffers.enumerated() {
            let from = channels[firstChannels[source] + index] + (start - state.base)
            buffer.mData?.assumingMemoryBound(to: Float.self).update(from: from, count: frameCount)
        }
        return start < state.silence
    }

    /// Lets the content start once every source was asked in one cycle, or after waiting long enough.
    private func finishCycle() {
        guard mustWaitForAll.load(ordering: .acquiring) else { return }

        state.waited += state.end - state.start
        guard state.askers == sourceCount || Double(state.waited) > Self.longestWaitSeconds * sampleRate else { return }

        state.waited = 0
        mustWaitForAll.store(false, ordering: .releasing)
    }

    /// Moves the few frames still needed to the front of the memory.
    private func beginCycle(_ hostTime: UInt64, at start: Int) {
        state.hostTime = hostTime
        state.cycle += 1
        state.askers = 0
        state.start = start
        state.end = max(state.end, start)

        let base = max(state.base, min(start - Self.history, state.produced))
        let kept = state.produced - base
        if base > state.base && kept > 0 {
            for channel in channels {
                memmove(channel, channel + (base - state.base), kept * MemoryLayout<Float>.stride)
            }
        }
        state.base = base
    }

    private func produce(_ frameCount: Int) {
        let offset = state.produced - state.base
        for channel in channels { (channel + offset).update(repeating: 0, count: frameCount) }
        state.produced += frameCount
        guard !mustWaitForAll.load(ordering: .relaxed), let span = transport.begin(frameCount) else { return }

        state.silence = state.produced - frameCount + span.frames
        render(SoundGroupBlock(
            frameCount: span.frames, channels: UnsafeBufferPointer(channels),
            firstChannels: UnsafeBufferPointer(firstChannels), offset: offset))
        for frame in 0..<span.frames {
            let gain = transport.nextGain()
            guard gain != 1 else { continue }

            for channel in channels { channel[offset + frame] *= gain }
        }
    }
}
