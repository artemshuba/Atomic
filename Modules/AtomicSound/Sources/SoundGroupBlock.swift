/// The samples one call of a group must fill, for every source at the same moment. Valid only during the call.
public struct SoundGroupBlock {
    /// Frames to write in every channel of every source.
    public let frameCount: Int
    /// Sources in the group, in the order of their placements.
    public var sourceCount: Int { firstChannels.count }

    private let channels: UnsafeBufferPointer<UnsafeMutablePointer<Float>>
    /// The place of each source's first channel in `channels`.
    private let firstChannels: UnsafeBufferPointer<Int>
    private let offset: Int

    init(
        frameCount: Int, channels: UnsafeBufferPointer<UnsafeMutablePointer<Float>>,
        firstChannels: UnsafeBufferPointer<Int>, offset: Int
    ) {
        self.frameCount = frameCount
        self.channels = channels
        self.firstChannels = firstChannels
        self.offset = offset
    }

    /// The samples of a source, from -1 to 1. They hold zeros until the group writes them.
    ///
    /// - Parameter channel: 0 for a positioned source. 0 is left and 1 is right for a stereo one.
    public subscript(source: Int, channel: Int = 0) -> UnsafeMutableBufferPointer<Float> {
        let samples = channels[firstChannels[source] + channel] + offset
        return UnsafeMutableBufferPointer(start: samples, count: frameCount)
    }
}
