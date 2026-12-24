import AVFAudio
import PHASE

/// Plays an output through Apple's PHASE. Creating one already talks to the audio system.
@MainActor
final class PHASEBackend: SoundBackend {
    /// What PHASE holds for one source.
    private struct Entry {
        let identifier: String
        let event: PHASESoundEvent
        /// Nil for plain stereo.
        let object: PHASESource?
    }

    /// The parameter that changes a source's share of the reverb while it plays.
    private static let reverbSendName = "reverbSend"

    private let engine = PHASEEngine(updateMode: .manual)
    private let listener: PHASEListener
    private let onFailure: (SoundFailure) -> Void
    private var isListenerAttached = false
    private var entries: [ObjectIdentifier: Entry] = [:]
    private var reverb = SoundReverb.none

    init(onFailure: @escaping (SoundFailure) -> Void) {
        self.onFailure = onFailure
        listener = PHASEListener(engine: engine)
    }

    // MARK: - Playing

    func start() throws {
        try engine.start()
        engine.update()
    }

    func pause() {
        engine.pause()
        engine.update()
    }

    func stop() {
        for entry in entries.values { entry.event.stopAndInvalidate() }
        engine.stop()
        engine.update()
    }

    func update(_ output: SoundOutput) {
        listener.worldTransform = output.listener.pose.matrix
        listener.automaticHeadTrackingFlags = output.listener.isHeadTracked ? .orientation : []
        engine.outputSpatializationMode = output.rendering.spatializationMode
        if output.reverb != reverb {
            reverb = output.reverb
            engine.defaultReverbPreset = reverb.preset
        }

        for source in output.sources {
            let entry = entries[ObjectIdentifier(source)]
            entry?.object?.worldTransform = source.apparentPose.matrix
            entry?.event.metaParameters[Self.reverbSendName]?.value = min(1, max(0, source.reverbSend))
        }
        engine.update()
    }

    // MARK: - Sources

    func add(_ source: SoundSource) throws {
        let key = ObjectIdentifier(source)
        switch source.placement {
        case .stereo:
            entries[key] = try makeEntry(source.stream)
        case .positioned:
            entries[key] = try makeEntry(source.stream, at: source.apparentPose.matrix, reverbSend: source.reverbSend)
        }
    }

    func remove(_ source: SoundSource) {
        guard let entry = entries.removeValue(forKey: ObjectIdentifier(source)) else { return }

        entry.event.stopAndInvalidate()
        if let object = entry.object { engine.rootObject.removeChild(object) }
        engine.assetRegistry.unregisterAsset(identifier: entry.identifier)
    }

    private func attachListener() throws {
        guard !isListenerAttached else { return }

        try engine.rootObject.addChild(listener)
        isListenerAttached = true
    }

    /// Starts plain stereo.
    private func makeEntry(_ stream: any SoundStream) throws -> Entry {
        try attachListener()

        let identifier = UUID().uuidString
        let mixer = PHASEChannelMixerDefinition(channelLayout: try Self.layout(kAudioChannelLayoutTag_Stereo))
        let event = try makeEvent(stream, mixer: mixer, parameters: PHASEMixerParameters(), identifier: identifier)
        return Entry(identifier: identifier, event: event, object: nil)
    }

    /// Starts a stream that is heard from a place.
    private func makeEntry(
        _ stream: any SoundStream, at transform: simd_float4x4, reverbSend: Double
    ) throws -> Entry {
        try attachListener()

        let identifier = UUID().uuidString
        let mixer = try Self.spatialMixer(identifier: identifier, reverbSend: reverbSend)
        let object = PHASESource(engine: engine)
        object.transform = transform
        try engine.rootObject.addChild(object)
        let parameters = PHASEMixerParameters()
        parameters.addSpatialMixerParameters(identifier: identifier, source: object, listener: listener)

        do {
            let event = try makeEvent(stream, mixer: mixer, parameters: parameters, identifier: identifier)
            return Entry(identifier: identifier, event: event, object: object)
        } catch {
            engine.rootObject.removeChild(object)
            throw error
        }
    }

    private func makeEvent(
        _ source: any SoundStream, mixer: PHASEMixerDefinition, parameters: PHASEMixerParameters, identifier: String
    ) throws -> PHASESoundEvent {
        let tag = source.channelCount == 1 ? kAudioChannelLayoutTag_Mono : kAudioChannelLayoutTag_Stereo
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: source.sampleRate, interleaved: false,
            channelLayout: try Self.layout(tag))
        let node = PHASEPullStreamNodeDefinition(mixerDefinition: mixer, format: format, identifier: identifier)
        node.normalize = false
        try engine.assetRegistry.registerSoundEventAsset(rootNode: node, identifier: identifier)

        let event = try PHASESoundEvent(engine: engine, assetIdentifier: identifier, mixerParameters: parameters)
        guard let stream = event.pullStreamNodes[identifier]
        else { throw SoundFailure(.source, reason: "The system did not create a stream for the source.") }

        stream.renderHandler = Self.handler(for: source)
        event.start(completion: startHandler())
        return event
    }

    /// Reports a source that the system refused to start.
    private func startHandler() -> @Sendable (PHASESoundEvent.StartHandlerReason) -> Void {
        { [weak self] reason in
            guard reason == .failure else { return }

            Task { @MainActor in
                self?.onFailure(SoundFailure(.source, reason: "The system did not start a source."))
            }
        }
    }

    /// Built outside the main actor: the audio thread calls the result.
    private nonisolated static func handler(for stream: any SoundStream) -> PHASEPullStreamRenderHandler {
        { isSilence, timestamp, frameCount, buffers in
            let isAudible = stream.render(
                frameCount: Int(frameCount), hostTime: timestamp.pointee.mHostTime,
                into: UnsafeMutableAudioBufferListPointer(buffers))
            isSilence.pointee = ObjCBool(!isAudible)
            return noErr
        }
    }

    private static func layout(_ tag: AudioChannelLayoutTag) throws -> AVAudioChannelLayout {
        guard let layout = AVAudioChannelLayout(layoutTag: tag)
        else { throw SoundFailure(.source, reason: "The system has no channel layout for the source.") }

        return layout
    }

    private static func spatialMixer(identifier: String, reverbSend: Double) throws -> PHASESpatialMixerDefinition {
        guard let pipeline = PHASESpatialPipeline(flags: [.directPathTransmission, .earlyReflections, .lateReverb])
        else { throw SoundFailure(.source, reason: "The system has no spatial pipeline.") }

        let level = PHASENumberMetaParameterDefinition(
            value: min(1, max(0, reverbSend)), minimum: 0, maximum: 1, identifier: reverbSendName)
        for category in [PHASESpatialCategory.earlyReflections, .lateReverb] {
            pipeline.entries[category]?.sendLevelMetaParameterDefinition = level
        }
        let mixer = PHASESpatialMixerDefinition(spatialPipeline: pipeline, identifier: identifier)
        // The host's curve is already in the samples.
        let distance = PHASEGeometricSpreadingDistanceModelParameters()
        distance.rolloffFactor = 0
        mixer.distanceModelParameters = distance
        return mixer
    }
}
