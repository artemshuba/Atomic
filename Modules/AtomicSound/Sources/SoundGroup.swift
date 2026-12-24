/// Sources that one callback fills together, for a synthesizer whose voices share a clock.
///
/// Create it with ``SoundOutput/makeGroup(sampleRate:placements:render:)``. The sources keep their number. To let a new
/// sound take another place, give it a source that has been silent for a moment: the system smooths a move, and a
/// changed position is not tied to a sample.
@MainActor
public final class SoundGroup {
    /// The sources, in the order of the placements. They play, pause and stop only together.
    public let sources: [SoundSource]
    let renderer: SoundGroupRenderer
    private weak var output: SoundOutput?

    /// The group plays, or will as soon as the output runs.
    public var isPlaying: Bool { renderer.transport.isPlaying }

    init(renderer: SoundGroupRenderer, sources: [SoundSource], output: SoundOutput) {
        self.renderer = renderer
        self.sources = sources
        self.output = output
    }

    /// Starts calling the callback, or continues after ``pause()``.
    public func play() {
        renderer.transport.play()
    }

    /// Fades out within a few milliseconds and stops calling the callback.
    public func pause() {
        renderer.transport.pause()
    }

    /// Like ``pause()``, but the next ``play()`` starts without a fade.
    public func stop() {
        renderer.transport.stop()
    }

    /// Takes samples from a muted output, as one cycle of the device would. For tests.
    ///
    /// See ``SoundSource/render(frames:)`` for what the samples contain.
    ///
    /// - Returns: For each source, an array of samples per channel.
    public func render(frames: Int) -> [[[Float]]] {
        guard let output else { return [] }

        let hostTime = output.nextMutedTime()
        return sources.map { $0.render(frames: frames, hostTime: hostTime) }
    }
}
