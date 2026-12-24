import Synchronization

/// Play, pause and stop, as the audio thread sees them.
///
/// The main actor leaves commands in atomics and never waits. ``begin(_:)`` and what follows it belong to the audio
/// thread. They allocate nothing and take no lock.
final class SoundTransport: Sendable {
    /// What to play of one block.
    struct Span {
        /// Frames to play. The rest of the block stays silent.
        let frames: Int
        /// The content starts from its beginning.
        let isStart: Bool
    }

    private enum Phase {
        static let stopped = 0
        static let playing = 1
        static let paused = 2
    }

    private struct State {
        var ramp: SoundRamp
        /// The last rewind that took effect.
        var rewinds = 0
        /// The content is audible, or is fading out.
        var isActive = false
        /// The content is at its beginning, so its own attack must be kept and no fade is added.
        var isFresh = true
    }

    /// Time a change of volume takes.
    static let rampSeconds = 0.005

    var isPlaying: Bool { phase.load(ordering: .relaxed) == Phase.playing }

    private let phase = Atomic<Int>(Phase.stopped)
    private let rewinds = Atomic<Int>(0)
    private let gain = Atomic<UInt32>(Float(1).bitPattern)
    private nonisolated(unsafe) var state: State

    init(sampleRate: Double) {
        state = State(ramp: SoundRamp(length: Int(sampleRate * Self.rampSeconds)))
    }

    // MARK: - Commands

    func play() {
        phase.store(Phase.playing, ordering: .releasing)
    }

    func pause() {
        _ = phase.compareExchange(expected: Phase.playing, desired: Phase.paused, ordering: .acquiringAndReleasing)
    }

    func stop() {
        phase.store(Phase.stopped, ordering: .releasing)
        rewinds.wrappingAdd(1, ordering: .releasing)
    }

    func setGain(_ value: Float) {
        gain.store(value.bitPattern, ordering: .relaxed)
    }

    // MARK: - Audio thread

    /// Takes the latest commands. Returns what to play of a block, or nil for silence.
    func begin(_ frameCount: Int) -> Span? {
        let wantedRewinds = rewinds.load(ordering: .acquiring)
        if !state.isActive && state.rewinds != wantedRewinds {
            state.rewinds = wantedRewinds
            state.isFresh = true
        }

        let plays = isPlaying && state.rewinds == wantedRewinds
        let target = plays ? Float(bitPattern: gain.load(ordering: .relaxed)) : 0
        var isStart = false
        if !state.isActive {
            guard plays else { return nil }

            isStart = state.isFresh
            state.ramp.jump(to: isStart ? target : 0)
            state.isActive = true
            state.isFresh = false
        }
        state.ramp.move(to: target)
        if plays { return Span(frames: frameCount, isStart: isStart) }

        // Fade out, then hold the content where it is.
        let frames = min(frameCount, state.ramp.remaining)
        state.isActive = frames < state.ramp.remaining
        return frames > 0 ? Span(frames: frames, isStart: false) : nil
    }

    /// The gain of the next frame.
    func nextGain() -> Float {
        state.ramp.next()
    }

    /// The content ended by itself.
    func finish() {
        state.isActive = false
        state.isFresh = true
        _ = phase.compareExchange(expected: Phase.playing, desired: Phase.stopped, ordering: .acquiringAndReleasing)
    }
}
