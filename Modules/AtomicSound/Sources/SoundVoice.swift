/// The part of a source that the audio thread reads.
protocol SoundVoice: SoundStream {
    /// Play, pause and stop.
    var transport: SoundTransport { get }

    func setGain(_ value: Float)
}
