import CoreAudio
import Foundation
import Synchronization

/// The voice of one source in a group.
final class GroupVoice: SoundVoice {
    let channelCount: Int
    var sampleRate: Double { renderer.sampleRate }
    var transport: SoundTransport { renderer.transport }

    private let renderer: SoundGroupRenderer
    private let index: Int
    private let heartbeat: SoundHeartbeat
    private let gain = Atomic<UInt32>(Float(1).bitPattern)
    /// Only the thread inside ``render(frameCount:hostTime:into:)`` touches it.
    private nonisolated(unsafe) var ramp: SoundRamp

    init(_ renderer: SoundGroupRenderer, index: Int, channelCount: Int, heartbeat: SoundHeartbeat) {
        self.renderer = renderer
        self.index = index
        self.channelCount = channelCount
        self.heartbeat = heartbeat
        ramp = SoundRamp(length: Int(renderer.sampleRate * SoundTransport.rampSeconds))
        ramp.jump(to: 1)
    }

    func setGain(_ value: Float) {
        gain.store(value.bitPattern, ordering: .relaxed)
    }

    func render(frameCount: Int, hostTime: UInt64, into buffers: UnsafeMutableAudioBufferListPointer) -> Bool {
        for buffer in buffers {
            if let samples = buffer.mData { memset(samples, 0, Int(buffer.mDataByteSize)) }
        }
        heartbeat.beat()
        guard buffers.count == channelCount,
              renderer.read(index, frameCount: frameCount, hostTime: hostTime, into: buffers) else { return false }

        ramp.move(to: Float(bitPattern: gain.load(ordering: .relaxed)))
        guard ramp.remaining > 0 || ramp.value != 1 else { return true }

        for frame in 0..<frameCount {
            let gain = ramp.next()
            for buffer in buffers { buffer.mData?.assumingMemoryBound(to: Float.self)[frame] *= gain }
        }
        return true
    }
}
