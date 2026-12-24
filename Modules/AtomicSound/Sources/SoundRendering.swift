/// Which kind of output positioned sounds are rendered for.
public enum SoundRendering: Sendable {
    /// The system decides from the current output device.
    case automatic
    /// Always render around the head, as for headphones.
    case headphones
    /// Always pan between the speakers.
    case speakers
}
