import Synchronization

/// Makes a source quieter and duller by what is in its way.
///
/// It works on the source's own samples, so there is always one sound and never two that interfere.
final class SoundMuffler: Sendable {
    private struct State {
        var gain: SoundRamp
        var coefficient: SoundRamp
        /// The filter's memory.
        var low: Float = 0
        /// The source was silent, so its next sound starts with the latest loss at once.
        var isFresh = true
    }

    /// Time a change of the way takes. Longer than for the volume, because the way changes once per video frame.
    static let rampSeconds = 0.03

    private let sampleRate: Double
    private let gain = Atomic<UInt32>(Float(1).bitPattern)
    private let coefficient = Atomic<UInt32>(Float(1).bitPattern)
    /// Only the thread that renders the source touches it.
    private nonisolated(unsafe) var state: State

    init(sampleRate: Double) {
        self.sampleRate = sampleRate
        let ramp = SoundRamp(length: Int(sampleRate * Self.rampSeconds))
        state = State(gain: ramp, coefficient: ramp)
    }

    func set(_ loss: SoundLoss) {
        gain.store(loss.gain.bitPattern, ordering: .relaxed)
        coefficient.store(loss.coefficient(sampleRate: sampleRate).bitPattern, ordering: .relaxed)
    }

    // MARK: - Audio thread

    /// Changes samples in place. With nothing in the way they stay exactly as they are.
    func apply(to samples: UnsafeMutablePointer<Float>, count: Int) {
        guard count > 0 else { return }

        let wantedGain = Float(bitPattern: gain.load(ordering: .relaxed))
        let wantedCoefficient = Float(bitPattern: coefficient.load(ordering: .relaxed))
        if state.isFresh {
            state.isFresh = false
            state.low = 0
            state.gain.jump(to: wantedGain)
            state.coefficient.jump(to: wantedCoefficient)
        }
        state.gain.move(to: wantedGain)
        state.coefficient.move(to: wantedCoefficient)
        let isSettled = state.gain.remaining == 0 && state.coefficient.remaining == 0
        if isSettled && state.gain.value == 1 && state.coefficient.value == 1 {
            state.low = samples[count - 1]
            return
        }

        for index in 0..<count {
            state.low += state.coefficient.next() * (samples[index] - state.low)
            samples[index] = state.low * state.gain.next()
        }
    }

    /// Call it instead of ``apply(to:count:)`` for a block in which the source was silent.
    func skip() {
        state.isFresh = true
    }
}
