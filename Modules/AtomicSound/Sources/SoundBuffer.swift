/// Decoded samples that sources can share.
public struct SoundBuffer: Sendable {
    /// Frames per second.
    public let sampleRate: Double
    /// Frames in every channel.
    public let frameCount: Int
    /// One array of samples per channel.
    let channels: [[Float]]

    /// Takes one channel for a positioned source, or left and right for a stereo one.
    ///
    /// - Throws: ``SoundFailure`` if the channels are empty or differ in length, or if there are more than two.
    public init(channels: [[Float]], sampleRate: Double) throws {
        guard let frameCount = channels.first?.count, frameCount > 0, channels.count <= 2,
              channels.allSatisfy({ $0.count == frameCount })
        else { throw SoundFailure(.source, reason: "A sound buffer needs one or two channels of the same length.") }

        self.channels = channels
        self.sampleRate = sampleRate
        self.frameCount = frameCount
    }
}
