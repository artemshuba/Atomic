// atomic-feature: environment.wind
import simd

/// A snapshot of horizontal air flow. Coordinates are world (X, Z) in metres, velocities in m/s.
/// Advance once per simulation tick, then share the value across consumers.
public struct WindField: Sendable {
    /// Unit vector pointing downwind. A zero or invalid heading selects positive X.
    public let direction: SIMD2<Float>
    /// Background speed. Invalid or negative values select calm.
    public let speed: Float
    /// How much the ripples add and take, as a share of ``speed`` from 0 to 1.
    public let gustiness: Float
    /// Downwind distance travelled by the ripples, wrapped at a full wavelength.
    public private(set) var phase: Float = 0
    /// The current gust, if any. Starting another replaces it.
    public private(set) var gust: Gust?

    /// A travelling band of faster air perpendicular to the wind.
    public struct Gust: Sendable {
        /// Signed downwind coordinate of the peak, relative to the world origin (metres).
        public fileprivate(set) var crest: Float
        /// Additional speed at the peak in m/s.
        public let strength: Float
        /// Distance from peak to either edge in metres.
        public let radius: Float
        /// Speed of the crest in m/s.
        public let travelSpeed: Float
    }

    /// Starts with a steady heading and no gust. Pass a nonzero heading for directional gusts in calm air.
    /// - Parameter gustiness: Near 1 the air comes in soft puffs with lulls between them.
    public init(direction: SIMD2<Float> = SIMD2(1, 0), speed: Float = 0, gustiness: Float = 0.32) {
        let length = simd_length(direction)
        self.direction = length.isFinite && length > 0 ? direction / length : SIMD2(1, 0)
        self.speed = speed.isFinite ? max(0, speed) : 0
        self.gustiness = gustiness.isFinite ? min(max(0, gustiness), 1) : 0
    }

    /// Launches a band centred on a world position. Ignores invalid or nonpositive parameters.
    public mutating func launchGust(at position: SIMD2<Float>, strength: Float,
                                    radius: Float, travelSpeed: Float) {
        let crest = simd_dot(position, direction)
        guard crest.isFinite, strength.isFinite, strength > 0, radius.isFinite, radius > 0,
              travelSpeed.isFinite, travelSpeed > 0 else { return }
        gust = Gust(crest: crest, strength: strength, radius: radius, travelSpeed: travelSpeed)
    }

    /// Advances the flow by a positive finite duration in seconds.
    public mutating func advance(by seconds: Float) {
        guard seconds.isFinite, seconds > 0 else { return }
        let offset = phase + speed * seconds
        if offset.isFinite { phase = offset.truncatingRemainder(dividingBy: 12) }
        if let pulse = gust {
            let next = pulse.crest + pulse.travelSpeed * seconds
            if next.isFinite { gust?.crest = next } else { gust = nil }
        }
    }

    /// Returns horizontal velocity at a finite world position, including the local gust and ripples.
    public func velocity(at position: SIMD2<Float>) -> SIMD2<Float> {
        let along = simd_dot(direction, position)
        let across = simd_dot(SIMD2(-direction.y, direction.x), position)
        let wave = sin((along - phase) * (.pi / 6) + 0.7 * sin(across * 0.8))
        var local = speed * (1 + gustiness * wave)
        if let gust {
            let u = min(1, abs(along - gust.crest) / gust.radius)
            local += gust.strength * (1 - u * u * (3 - 2 * u))
        }
        return direction * local
    }
}

/// A critically damped two-axis spring for flexible objects. Keep one value per independent branch.
/// The response is in the units of the target, e.g. displacement in metres or rotation in radians.
public struct WindResponse: Sendable {
    /// Current deflection, initially at rest.
    public private(set) var value: SIMD2<Float> = .zero
    private var velocity: SIMD2<Float> = .zero

    /// Creates an unloaded spring.
    public init() {}

    /// Follows a constant target over the step. Larger angular frequencies (rad/s) respond faster.
    /// Invalid inputs and nonpositive steps leave the previous state intact.
    public mutating func advance(toward target: SIMD2<Float>, angularFrequency: Float, seconds: Float) {
        let w = angularFrequency
        guard w.isFinite, w > 0, seconds.isFinite, seconds > 0, target.x.isFinite, target.y.isFinite else { return }
        let decay = exp(-w * seconds)
        if decay == 0 { value = target; velocity = .zero; return }
        let offset = value - target
        let impulse = (velocity + offset * w) * seconds
        value = target + (offset + impulse) * decay
        velocity = (velocity - impulse * w) * decay
    }
}
