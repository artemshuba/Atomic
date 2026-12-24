import CoreAudio
import Foundation
import Synchronization

/// The voice of a source that plays its own stream or buffer.
final class SingleVoice: SoundVoice {
    let channelCount: Int
    let sampleRate: Double
    let transport: SoundTransport

    private let content: SoundContent
    private let heartbeat: SoundHeartbeat
    /// A replaced output may ask once more while its successor starts. Only one of them may enter.
    private let isRendering = Atomic<Bool>(false)
    /// The next frame of a buffer. Only the thread inside ``render(frameCount:hostTime:into:)`` touches it.
    private nonisolated(unsafe) var cursor = 0

    init(_ content: SoundContent, channelCount: Int, heartbeat: SoundHeartbeat) {
        self.content = content
        self.channelCount = channelCount
        self.heartbeat = heartbeat
        sampleRate = content.sampleRate
        transport = SoundTransport(sampleRate: content.sampleRate)
    }

    func setGain(_ value: Float) {
        transport.setGain(value)
    }

    func render(frameCount: Int, hostTime: UInt64, into buffers: UnsafeMutableAudioBufferListPointer) -> Bool {
        for buffer in buffers {
            if let samples = buffer.mData { memset(samples, 0, Int(buffer.mDataByteSize)) }
        }
        heartbeat.beat()

        guard buffers.count == channelCount,
              !isRendering.exchange(true, ordering: .acquiring) else { return false }
        defer { isRendering.store(false, ordering: .releasing) }

        guard let span = transport.begin(frameCount) else { return false }

        if span.isStart { cursor = 0 }
        let block = SoundBlock(frameCount: span.frames, buffers: buffers)
        let isFinished = fill(block)
        for frame in 0..<block.frameCount {
            let gain = transport.nextGain()
            for channel in 0..<block.channelCount { block[channel][frame] *= gain }
        }
        if isFinished { transport.finish() }
        return true
    }

    /// Returns true once a buffer that does not loop has ended.
    private func fill(_ block: SoundBlock) -> Bool {
        switch content {
        case .stream(_, let render):
            render(block)
            return false
        case .buffer(let buffer, let loops):
            return copy(buffer, loops: loops, to: block)
        }
    }

    private func copy(_ buffer: SoundBuffer, loops: Bool, to block: SoundBlock) -> Bool {
        var written = 0
        while written < block.frameCount {
            let count = min(block.frameCount - written, buffer.frameCount - cursor)
            for channel in 0..<block.channelCount {
                buffer.channels[channel].withUnsafeBufferPointer { samples in
                    guard let source = samples.baseAddress, let target = block[channel].baseAddress else { return }

                    (target + written).update(from: source + cursor, count: count)
                }
            }
            written += count
            cursor += count

            if cursor == buffer.frameCount {
                cursor = 0
                if !loops { return true }
            }
        }

        return false
    }
}
