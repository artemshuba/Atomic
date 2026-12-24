/// How a source reaches the ears.
public enum SoundPlacement: Sendable {
    /// Left and right go to the output as they are, past the listener, the occluders and the reverb.
    case stereo
    /// One channel is heard from the source's position.
    case positioned(SoundAttenuation = .inverse())

    var channelCount: Int {
        switch self {
        case .stereo: 2
        case .positioned: 1
        }
    }
}
