import CoreAudio
import Synchronization

/// A positioned source with the occluders' loss in its samples.
final class MuffledVoice: SoundStream {
    let muffler: SoundMuffler
    private let voice: any SoundVoice
    /// A replaced output may ask once more while its successor starts.
    private let isRendering = Atomic<Bool>(false)

    var channelCount: Int { voice.channelCount }
    var sampleRate: Double { voice.sampleRate }

    init(_ voice: any SoundVoice) {
        self.voice = voice
        muffler = SoundMuffler(sampleRate: voice.sampleRate)
    }

    func render(frameCount: Int, hostTime: UInt64, into buffers: UnsafeMutableAudioBufferListPointer) -> Bool {
        let isAudible = voice.render(frameCount: frameCount, hostTime: hostTime, into: buffers)
        guard !isRendering.exchange(true, ordering: .acquiring) else { return isAudible }
        defer { isRendering.store(false, ordering: .releasing) }

        if isAudible, let samples = buffers.first?.mData {
            muffler.apply(to: samples.assumingMemoryBound(to: Float.self), count: frameCount)
        } else {
            muffler.skip()
        }
        return isAudible
    }
}
