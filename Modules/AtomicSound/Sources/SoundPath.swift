import simd

/// How a sound gets from a source to the listener.
enum SoundPath: Equatable {
    /// Nothing is in between.
    case free
    /// The straight way is blocked.
    ///
    /// `through` is what the obstacles let pass. `around` is nil if there is no way around them.
    case blocked(through: SoundLoss, around: SoundDetour?)
}

/// The way around obstacles.
struct SoundDetour: Equatable {
    /// Metres by which it is longer than the straight way.
    let length: Float
    /// Where the sound arrives from, as a unit vector that points away from the listener.
    let direction: SIMD3<Float>
}
