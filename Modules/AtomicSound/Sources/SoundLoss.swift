import Foundation

/// The share of a sound's energy that is left, for its low and for its high notes.
///
/// A gain and a low-pass filter follow from the two values.
struct SoundLoss: Equatable {
    /// Nothing is lost.
    static let none = SoundLoss(low: 1, high: 1)
    private static let speedOfSound: Float = 343
    /// Maekawa's factor for the number of half waves in a detour.
    private static let lossPerHalfWave: Float = 20
    /// The frequencies, in hertz, the two values belong to.
    private static let lowFrequency: Float = 250
    private static let highFrequency: Float = 4000

    /// Energy left at 250 Hz, from 0 to 1.
    let low: Float
    /// Energy left at 4 kHz. Never more than ``low``.
    let high: Float

    /// Linear gain of the low notes.
    var gain: Float { low.squareRoot() }

    init(low: Float, high: Float) {
        self.low = min(1, max(0, low))
        self.high = min(self.low, max(0, high))
    }

    /// What passes through a material that reduces the level by so many decibels.
    init(lowDecibels: Float, highDecibels: Float) {
        self.init(low: pow(10, -lowDecibels / 10), high: pow(10, -highDecibels / 10))
    }

    /// What is left of a sound that bends around an obstacle.
    ///
    /// Follows Maekawa's measurements of sound barriers: the longer the detour in wavelengths, the weaker the sound.
    /// High notes have short waves, so they lose more. Unlike the original curve this one starts without a loss, so
    /// that the level does not jump when a source passes an edge.
    ///
    /// - Parameter detour: Metres by which the way around is longer than the straight one.
    init(detour: Float) {
        func energy(_ frequency: Float) -> Float {
            1 / (1 + Self.lossPerHalfWave * 2 * max(0, detour) * frequency / Self.speedOfSound)
        }
        self.init(low: energy(Self.lowFrequency), high: energy(Self.highFrequency))
    }

    /// One loss after another.
    static func * (first: SoundLoss, second: SoundLoss) -> SoundLoss {
        SoundLoss(low: first.low * second.low, high: first.high * second.high)
    }

    /// Two ways at once. Together they are never louder than the free sound.
    static func + (first: SoundLoss, second: SoundLoss) -> SoundLoss {
        SoundLoss(
            low: first.low + second.low * (1 - first.low), high: first.high + second.high * (1 - first.high))
    }

    /// Changes the level of all notes by a linear gain.
    func scaled(by gain: Float) -> SoundLoss {
        SoundLoss(low: low * gain * gain, high: high * gain * gain)
    }

    /// The share of a new sample that a one-pole low-pass filter lets in, so that the high notes lose what they should.
    func coefficient(sampleRate: Double) -> Float {
        guard low > 0, high < low else { return 1 }

        let cutoff = Self.highFrequency / (low / max(high, .leastNormalMagnitude) - 1).squareRoot()
        return 1 - exp(-2 * .pi * cutoff / Float(sampleRate))
    }
}
