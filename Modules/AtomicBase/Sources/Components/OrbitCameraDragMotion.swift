/// The pointer's motion over the last ``window`` of a drag.
///
/// Updates come at the display's rate and pointer events at their own, so one update may hold no event, or
/// two: a glide started from the last update alone would come out missing or doubled.
struct OrbitCameraDragMotion {
    private struct Sample {
        var delta: Vector2
        var duration: Float
    }

    /// How much of the drag counts, seconds: one 60 Hz update. An update that long or longer counts alone.
    private static let window: Float = 1 / 60
    /// Slack for rounding, seconds, so that two 120 Hz updates fill the window.
    private static let tolerance: Float = 1.0e-4

    private var samples: [Sample] = []

    /// Pixels per second over the window.
    var velocity: Vector2 {
        guard let latest = samples.last else { return .zero }

        let earlier = samples.dropLast()
        let delta = earlier.reduce(latest.delta) { $0 + $1.delta }
        return delta / earlier.reduce(latest.duration) { $0 + $1.duration }
    }

    /// Adds an update in which the pointer moved by `delta`; what the window no longer needs is forgotten.
    mutating func add(_ delta: Vector2, duration: Float) {
        samples.append(Sample(delta: delta, duration: duration))
        var total = samples.reduce(0) { $0 + $1.duration }
        while let oldest = samples.first, total - oldest.duration >= Self.window - Self.tolerance {
            samples.removeFirst()
            total -= oldest.duration
        }
    }
}
