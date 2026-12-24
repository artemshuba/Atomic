import CoreAudio

/// Samples that the audio thread asks for.
protocol SoundStream: Sendable {
    var channelCount: Int { get }
    var sampleRate: Double { get }

    /// Fills the buffers on the audio thread. Returns false if they hold only silence.
    ///
    /// - Parameter hostTime: Every stream of an output gets the same time in one cycle of the device.
    func render(frameCount: Int, hostTime: UInt64, into buffers: UnsafeMutableAudioBufferListPointer) -> Bool
}
