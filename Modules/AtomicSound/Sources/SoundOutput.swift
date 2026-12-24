// atomic-feature: runtime.positioned_sound
import AtomicBase

/// Plays the sources of a scene through the system's spatial renderer.
///
/// Call ``update()`` once per frame. The device opens with the first ``start()`` of an output in ``Mode/device``, and
/// never in ``Mode/muted``.
@MainActor
public final class SoundOutput {
    /// Whether an output may open the device.
    public enum Mode: Sendable {
        /// Plays through the current output device.
        case device
        /// Runs without a device and without the system's renderer. Tests must use it.
        case muted
    }

    /// What an output is doing.
    public enum State: Equatable, Sendable {
        /// The device is closed.
        case stopped
        /// Sources play.
        case running
        /// Every source holds its place.
        case paused
        /// The device did not start, or stopped answering. ``SoundOutput/start()`` tries again.
        case failed(SoundFailure)
    }

    /// Seconds without a request for samples after which the device counts as lost.
    static let stallSeconds = 1.0
    /// The most one update adds to a stall, so that a debugger's pause is not taken for one.
    private static let longestFrameSeconds = 0.1

    /// Whether the output may open the device.
    public let mode: Mode
    /// Where the ears are.
    public let listener = SoundListener()
    /// What the output is doing.
    public private(set) var state = State.stopped
    /// Which kind of output positioned sources are rendered for.
    ///
    /// Set it by hand if the system takes the device for the wrong kind.
    public var rendering = SoundRendering.automatic
    /// The room positioned sources are heard in.
    public var reverb = SoundReverb.none
    /// Linear gain of every source.
    public var volume: Float = 1
    /// The sources of this output.
    public private(set) var sources: [SoundSource] = []
    /// The groups of this output. Their sources are in ``sources`` as well.
    public private(set) var groups: [SoundGroup] = []
    /// The occluders of this output.
    public private(set) var occluders: [SoundOccluder] = []

    private let onFailure: (SoundFailure) -> Void
    private let makeBackend: () -> any SoundBackend
    private let clock: () -> ContinuousClock.Instant
    private let heartbeat = SoundHeartbeat()
    private var backend: (any SoundBackend)?
    private var lastBeat = 0
    private var mutedTime: UInt64 = 0
    private var lastUpdate: ContinuousClock.Instant?
    private var silentSeconds = 0.0
    /// The device was reopened and has not asked for samples since.
    private var isRecovering = false

    /// - Parameter onFailure: Gets every failure once, on the main actor. Playing goes on where it can.
    public convenience init(mode: Mode = .device, onFailure: @escaping (SoundFailure) -> Void = { _ in }) {
        self.init(mode: mode, makeBackend: { PHASEBackend(onFailure: onFailure) }, onFailure: onFailure)
    }

    init(
        mode: Mode, makeBackend: @escaping () -> any SoundBackend,
        clock: @escaping () -> ContinuousClock.Instant = { ContinuousClock.now },
        onFailure: @escaping (SoundFailure) -> Void
    ) {
        self.mode = mode
        self.makeBackend = makeBackend
        self.clock = clock
        self.onFailure = onFailure
    }

    isolated deinit {
        backend?.stop()
    }

    // MARK: - Playing

    /// Opens the device, or continues after ``pause()``.
    ///
    /// - Performance: Opening takes tens of milliseconds on the main actor. Do it while the host loads.
    public func start() {
        switch state {
        case .running: return
        case .paused: resume()
        case .stopped, .failed:
            isRecovering = false
            open()
        }
    }

    /// Holds every source in place and lets the device rest.
    public func pause() {
        guard state == .running else { return }

        backend?.pause()
        state = .paused
    }

    /// Continues after ``pause()``. Does nothing in any other state.
    public func resume() {
        guard state == .paused else { return }

        do {
            try backend?.start()
            restartWatch()
            state = .running
        } catch {
            fail(error)
        }
    }

    /// Closes the device. Sources keep their place and continue after the next ``start()``.
    public func stop() {
        backend?.stop()
        backend = nil
        state = .stopped
    }

    /// Passes the poses, volumes and settings of this frame to the renderer. Call it once per frame.
    ///
    /// It also notices a device that stopped asking for samples, for example after a change of the output, and opens
    /// the current one once. If that does not help, the output fails.
    public func update() {
        follow(sources)
        backend?.update(self)
        watchDevice()
    }

    // MARK: - Sources and occluders

    /// Adds a source. It is silent until ``SoundSource/play()``.
    ///
    /// - Performance: Every source costs time on the audio thread even while it is silent. Create a fixed set and
    ///   reuse it.
    /// - Throws: ``SoundFailure`` if the sample rate or the channel count of the content does not fit.
    public func makeSource(_ content: SoundContent, placement: SoundPlacement) throws -> SoundSource {
        try Self.validate(sampleRate: content.sampleRate)
        if case .buffer(let buffer, _) = content, buffer.channels.count != placement.channelCount {
            throw SoundFailure(
                .source,
                reason: "The placement needs \(placement.channelCount) channels, not \(buffer.channels.count).")
        }

        return add(
            SingleVoice(content, channelCount: placement.channelCount, heartbeat: heartbeat), placement: placement)
    }

    /// Adds sources that one callback fills together. The group is silent until ``SoundGroup/play()``.
    ///
    /// `render` is called once per cycle of the device, with buffers of the same length for all sources. Between two
    /// calls no frame is lost or repeated while the group plays.
    ///
    /// - Important: `render` runs on the audio thread. See ``SoundContent/stream(sampleRate:render:)``.
    /// - Throws: ``SoundFailure`` if the sample rate is not valid or there are no placements.
    public func makeGroup(
        sampleRate: Double, placements: [SoundPlacement], render: @escaping @Sendable (SoundGroupBlock) -> Void
    ) throws -> SoundGroup {
        try Self.validate(sampleRate: sampleRate)
        guard !placements.isEmpty else { throw SoundFailure(.source, reason: "A group needs at least one source.") }

        let renderer = SoundGroupRenderer(
            sampleRate: sampleRate, channelCounts: placements.map(\.channelCount), render: render)
        if backend != nil { renderer.waitForAll() }
        let members = placements.enumerated().map { index, placement in
            add(
                GroupVoice(renderer, index: index, channelCount: placement.channelCount, heartbeat: heartbeat),
                placement: placement)
        }

        let group = SoundGroup(renderer: renderer, sources: members, output: self)
        groups.append(group)
        return group
    }

    /// Removes a group with all its sources.
    public func remove(_ group: SoundGroup) {
        guard let index = groups.firstIndex(where: { $0 === group }) else { return }

        groups.remove(at: index)
        for source in group.sources { remove(source) }
    }

    /// Removes a source at once. Stop it a few milliseconds earlier to avoid a click. A group's source leaves with its
    /// group.
    public func remove(_ source: SoundSource) {
        guard !groups.contains(where: { $0.sources.contains { $0 === source } }),
              let index = sources.firstIndex(where: { $0 === source }) else { return }

        sources.remove(at: index)
        backend?.remove(source)
    }

    /// Adds geometry that muffles the sources behind it. Prefer a few simple closed shapes to a render mesh.
    public func makeOccluder(_ mesh: SoundMesh, material: SoundMaterial) -> SoundOccluder {
        let occluder = SoundOccluder(mesh: mesh, material: material)
        occluders.append(occluder)
        return occluder
    }

    /// Removes an occluder.
    public func remove(_ occluder: SoundOccluder) {
        guard let index = occluders.firstIndex(where: { $0 === occluder }) else { return }

        occluders.remove(at: index)
    }

    /// The time of the next cycle that a test renders by hand.
    func nextMutedTime() -> UInt64 {
        mutedTime += 1
        return mutedTime
    }

    private func add(_ voice: any SoundVoice, placement: SoundPlacement) -> SoundSource {
        _ = SoundWarmUp.isDone
        let source = SoundSource(voice: voice, placement: placement, output: self)
        follow([source])
        sources.append(source)
        attempt(.source) { try backend?.add(source) }
        return source
    }

    /// Works out volume, loss and apparent place of sources for where everything is now.
    private func follow(_ sources: [SoundSource]) {
        let ears = listener.pose
        let finder = SoundPathFinder(obstacles: occluders.map { $0.obstacle() })
        for source in sources {
            source.updateGain(listener: ears, outputVolume: volume)
            source.updateWay(listener: ears, finder: finder)
        }
    }

    private static func validate(sampleRate: Double) throws {
        guard sampleRate.isFinite, sampleRate > 0
        else { throw SoundFailure(.source, reason: "The sample rate \(sampleRate) is not valid.") }
    }

    // MARK: - Device

    private func open() {
        restartWatch()
        guard mode == .device else {
            state = .running
            return
        }

        follow(sources)
        let backend = makeBackend()
        self.backend = backend
        for group in groups { group.renderer.waitForAll() }
        for source in sources { attempt(.source) { try backend.add(source) } }
        do {
            backend.update(self)
            try backend.start()
            state = .running
        } catch {
            fail(error)
        }
    }

    private func restartWatch() {
        lastBeat = heartbeat.count
        lastUpdate = nil
        silentSeconds = 0
    }

    private func watchDevice() {
        guard state == .running, backend != nil, !sources.isEmpty else { return restartWatch() }

        let now = clock()
        if heartbeat.count != lastBeat {
            restartWatch()
            isRecovering = false
        } else if let lastUpdate {
            silentSeconds += min((now - lastUpdate) / .seconds(1), Self.longestFrameSeconds)
        }
        lastUpdate = now
        guard silentSeconds >= Self.stallSeconds else { return }

        if isRecovering {
            fail(SoundFailure(.device, reason: "The output device stopped asking for sound."))
        } else {
            isRecovering = true
            backend?.stop()
            open()
        }
    }

    private func fail(_ error: any Error) {
        let failure = error as? SoundFailure ?? SoundFailure(.device, reason: error.localizedDescription)
        backend?.stop()
        backend = nil
        state = .failed(failure)
        onFailure(failure)
    }

    /// Reports the failure of one source. The output goes on without it.
    private func attempt(_ subject: SoundFailure.Subject, _ operation: () throws -> Void) {
        do {
            try operation()
        } catch {
            onFailure(error as? SoundFailure ?? SoundFailure(subject, reason: error.localizedDescription))
        }
    }
}
