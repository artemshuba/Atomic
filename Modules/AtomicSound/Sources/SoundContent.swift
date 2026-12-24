/// What a source plays.
public enum SoundContent: Sendable {
    /// Samples the host computes as they are needed.
    ///
    /// - Important: `render` runs on the audio thread. It must not allocate, wait for a lock another thread can hold
    ///   for long, or touch the main actor. A late return is heard as a gap.
    case stream(sampleRate: Double, render: @Sendable (SoundBlock) -> Void)
    /// Decoded samples, once or in a loop.
    case buffer(SoundBuffer, loops: Bool)

    var sampleRate: Double {
        switch self {
        case .stream(let sampleRate, _): sampleRate
        case .buffer(let buffer, _): buffer.sampleRate
        }
    }
}
