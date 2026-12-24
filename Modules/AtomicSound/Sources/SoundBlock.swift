import CoreAudio

/// The samples one call of a stream must fill. Valid only during the call.
public struct SoundBlock {
    /// Frames to write in every channel.
    public let frameCount: Int
    private let buffers: UnsafeMutableAudioBufferListPointer

    /// One channel for a positioned source, left and right for a stereo one.
    public var channelCount: Int { buffers.count }

    init(frameCount: Int, buffers: UnsafeMutableAudioBufferListPointer) {
        self.frameCount = frameCount
        self.buffers = buffers
    }

    /// The samples of a channel, from -1 to 1. They hold zeros until the stream writes them.
    public subscript(channel: Int) -> UnsafeMutableBufferPointer<Float> {
        let samples = buffers[channel].mData?.assumingMemoryBound(to: Float.self)
        return UnsafeMutableBufferPointer(start: samples, count: frameCount)
    }
}
