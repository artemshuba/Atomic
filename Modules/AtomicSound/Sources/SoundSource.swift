import AtomicBase
import CoreAudio
import simd

/// One sound in an output. Create it with ``SoundOutput/makeSource(_:placement:)``, or as a part of a ``SoundGroup``.
///
/// ``play()``, ``pause()`` and ``stop()`` of a group's source act on the whole group.
///
/// Changes of position and volume reach the audio thread with the next ``SoundOutput/update()``. ``play()``,
/// ``pause()`` and ``stop()`` do not wait for it.
@MainActor
public final class SoundSource {
    /// How the source reaches the ears.
    public let placement: SoundPlacement
    /// World position. ``node`` overrides it.
    public var position = Vector3.zero
    /// A node the source follows.
    public weak var node: Node?
    /// Linear gain. Values above 1 amplify, and the sum of all sources can clip.
    public var volume: Float = 1
    /// The share of a positioned source that enters ``SoundOutput/reverb``, from 0 to 1. Large rooms need little.
    public var reverbSend = 0.1
    /// Where the listener hears the source from, as of the last ``SoundOutput/update()``.
    ///
    /// It differs from the source's place if the sound bends around occluders. Then only its direction matters.
    public private(set) var apparentPosition = Vector3.zero
    /// An occluder is between the source and the listener.
    public private(set) var isOccluded = false
    let voice: any SoundVoice
    /// What the system plays: the voice, with the occluders' loss if it has a position.
    let stream: any SoundStream
    private let muffler: SoundMuffler?
    private weak var output: SoundOutput?

    /// The source plays, or will as soon as the output runs. A buffer that ended is not playing.
    public var isPlaying: Bool { voice.transport.isPlaying }
    /// The source as the listener hears it.
    var apparentPose: SoundPose { SoundPose(position: apparentPosition) }
    var pose: SoundPose { node.map { SoundPose($0) } ?? SoundPose(position: position) }

    init(voice: any SoundVoice, placement: SoundPlacement, output: SoundOutput) {
        self.voice = voice
        self.placement = placement
        self.output = output
        if case .positioned = placement {
            let muffled = MuffledVoice(voice)
            stream = muffled
            muffler = muffled.muffler
        } else {
            stream = voice
            muffler = nil
        }
    }

    /// Starts from the beginning, or continues after ``pause()``.
    public func play() {
        voice.transport.play()
    }

    /// Fades out within a few milliseconds and keeps the place.
    public func pause() {
        voice.transport.pause()
    }

    /// Fades out and returns a buffer to its beginning. A stream is only no longer called: its position belongs to the
    /// host.
    public func stop() {
        voice.transport.stop()
    }

    /// Takes samples from a muted output, as the device would. For tests.
    ///
    /// The result has the source's volume, distance attenuation and occluders in it. Direction and reverb belong to the
    /// system's renderer, which a muted output never creates. An output that does not run returns silence and does not
    /// advance the content.
    ///
    /// - Precondition: The output is muted, and the source is not in a group: see ``SoundGroup/render(frames:)``.
    /// - Returns: An array of samples per channel.
    public func render(frames: Int) -> [[Float]] {
        precondition(voice is SingleVoice, "Render the whole group instead of one of its sources.")

        return render(frames: frames, hostTime: output?.nextMutedTime() ?? 0)
    }

    func render(frames: Int, hostTime: UInt64) -> [[Float]] {
        precondition(output?.mode == .muted, "Only a source of a muted output can be rendered by hand.")

        var channels = [[Float]](repeating: [], count: voice.channelCount)
        guard frames > 0, output?.state == .running else {
            return channels.map { _ in [Float](repeating: 0, count: max(0, frames)) }
        }

        let buffers = AudioBufferList.allocate(maximumBuffers: voice.channelCount)
        let samples = UnsafeMutablePointer<Float>.allocate(capacity: frames * voice.channelCount)
        defer {
            samples.deallocate()
            buffers.unsafeMutablePointer.deallocate()
        }
        for channel in channels.indices {
            buffers[channel] = AudioBuffer(
                mNumberChannels: 1, mDataByteSize: UInt32(frames * MemoryLayout<Float>.stride),
                mData: samples + channel * frames)
        }

        _ = stream.render(frameCount: frames, hostTime: hostTime, into: buffers)
        for channel in channels.indices {
            channels[channel] = Array(UnsafeBufferPointer(start: samples + channel * frames, count: frames))
        }
        return channels
    }

    /// Passes the volume for a listener and an output volume to the audio thread.
    func updateGain(listener: SoundPose, outputVolume: Float) {
        var gain = volume * outputVolume
        if case .positioned(let attenuation) = placement {
            gain *= attenuation.gain(at: simd_distance(pose.position, listener.position))
        }

        voice.setGain(gain.isFinite ? max(0, gain) : 0)
    }

    /// Finds what is between the source and the listener, and passes the loss to the audio thread.
    func updateWay(listener: SoundPose, finder: SoundPathFinder) {
        guard let muffler, case .positioned(let attenuation) = placement else { return }

        let start = pose.position, end = listener.position
        var loss = SoundLoss.none
        var place = start
        if case .blocked(let through, let around) = finder.path(from: start, to: end) {
            isOccluded = true
            loss = through
            if let around {
                // The samples already carry the gain of the straight distance.
                let straight = simd_distance(start, end), straightGain = attenuation.gain(at: straight)
                let lengthGain = straightGain > 0 ? attenuation.gain(at: straight + around.length) / straightGain : 0
                let bent = SoundLoss(detour: around.length).scaled(by: lengthGain.isFinite ? lengthGain : 0)
                loss = bent + through

                let arrival = around.direction * bent.high + simd_normalize(start - end) * through.high
                if simd_length(arrival) > 0 { place = end + simd_normalize(arrival) * straight }
            }
        } else {
            isOccluded = false
        }

        apparentPosition = Vector3(place.x, place.y, place.z)
        muffler.set(loss)
    }
}
