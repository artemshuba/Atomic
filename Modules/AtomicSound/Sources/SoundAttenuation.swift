/// How loud a positioned source is at a distance from the listener.
///
/// The module turns the system's own distance model off, so this curve is the only one that applies.
public struct SoundAttenuation: Sendable {
    /// The same volume at any distance.
    public static let none = SoundAttenuation { _ in 1 }

    private let curve: @Sendable (Float) -> Float

    /// Takes a curve from a distance in world units to a linear gain. ``SoundOutput/update()`` calls it on the main
    /// actor.
    public init(_ gain: @escaping @Sendable (_ distance: Float) -> Float) {
        curve = gain
    }

    /// Full volume up to `reference`, then falls with distance. A `rolloff` of 1 halves the gain at twice the
    /// reference.
    public static func inverse(reference: Float = 1, rolloff: Float = 1) -> SoundAttenuation {
        SoundAttenuation { distance in
            guard reference > 0, distance > reference else { return 1 }

            return reference / (reference + rolloff * (distance - reference))
        }
    }

    /// The gain at a distance. A curve's negative or undefined result is silence.
    public func gain(at distance: Float) -> Float {
        let gain = curve(distance)
        return gain.isFinite ? max(0, gain) : 0
    }
}
