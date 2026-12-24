import CoreAudio

/// Runs every path of the audio thread once per process, on the caller's thread.
///
/// The Swift runtime allocates when code first uses a type. After this it has nothing left to do on the audio thread.
enum SoundWarmUp {
    private static let frames = 8

    /// Read it before the audio thread gets its first voice.
    static let isDone: Bool = {
        run()
        return true
    }()

    private static func run() {
        let buffers = AudioBufferList.allocate(maximumBuffers: 1)
        let samples = UnsafeMutablePointer<Float>.allocate(capacity: frames)
        defer {
            samples.deallocate()
            buffers.unsafeMutablePointer.deallocate()
        }
        buffers[0] = AudioBuffer(
            mNumberChannels: 1, mDataByteSize: UInt32(frames * MemoryLayout<Float>.stride), mData: samples)
        samples.initialize(repeating: 0, count: frames)

        var hostTime: UInt64 = 0
        for voice in voices() {
            voice.setGain(0.5)
            let stream = MuffledVoice(voice), transport = voice.transport
            stream.muffler.set(SoundLoss(detour: 1))
            for command in [transport.play, transport.pause, transport.play, transport.stop, transport.play] {
                command()
                hostTime += 1
                _ = stream.render(frameCount: frames, hostTime: hostTime, into: buffers)
            }
        }
    }

    private static func voices() -> [any SoundVoice] {
        let heartbeat = SoundHeartbeat()
        var contents = [SoundContent.stream(sampleRate: 1) { block in block[0][0] = 0 }]
        if let buffer = try? SoundBuffer(channels: [[0, 0, 0]], sampleRate: 1) {
            contents += [.buffer(buffer, loops: true), .buffer(buffer, loops: false)]
        }
        let group = SoundGroupRenderer(sampleRate: 1, channelCounts: [1]) { block in block[0][0] = 0 }
        group.waitForAll()

        return contents.map { SingleVoice($0, channelCount: 1, heartbeat: heartbeat) }
            + [GroupVoice(group, index: 0, channelCount: 1, heartbeat: heartbeat)]
    }
}
