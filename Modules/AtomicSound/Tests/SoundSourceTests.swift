import AtomicBase
import AtomicSound
import Synchronization
import Testing

/// What reaches the ears of one source, taken from a muted output.
@MainActor
struct SoundSourceTests {
    /// 5 ms are exactly 5 frames.
    private static let sampleRate = 1000.0

    private let output = SoundOutput(mode: .muted)

    init() {
        output.start()
    }

    private func ones(
        _ count: Int, loops: Bool = false, placement: SoundPlacement = .positioned(.none)
    ) throws -> SoundSource {
        let buffer = try SoundBuffer(channels: [[Float](repeating: 1, count: count)], sampleRate: Self.sampleRate)
        return try output.makeSource(.buffer(buffer, loops: loops), placement: placement)
    }

    @Test func aSourceIsSilentUntilPlayed() throws {
        let source = try ones(8)
        #expect(source.render(frames: 4) == [[0, 0, 0, 0]])
        #expect(!source.isPlaying)
    }

    @Test func aBufferKeepsItsAttackEndsAndStartsAgain() throws {
        let buffer = try SoundBuffer(channels: [[0.1, 0.2, 0.3]], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: false), placement: .positioned(.none))
        source.play()
        #expect(source.render(frames: 2) == [[0.1, 0.2]])
        #expect(source.isPlaying)
        #expect(source.render(frames: 3) == [[0.3, 0, 0]])
        #expect(!source.isPlaying)

        source.play()
        #expect(source.render(frames: 2) == [[0.1, 0.2]])
    }

    @Test func aLoopWrapsInsideOneBlock() throws {
        let buffer = try SoundBuffer(channels: [[0.1, 0.2, 0.3]], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: true), placement: .positioned(.none))
        source.play()
        #expect(source.render(frames: 7) == [[0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1]])
        #expect(source.isPlaying)
    }

    @Test func stereoKeepsItsChannelsAndIgnoresDistance() throws {
        let buffer = try SoundBuffer(channels: [[0.1, 0.2], [-0.3, -0.4]], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: false), placement: .stereo)
        source.position = Vector3(1000, 0, 0)
        output.update()
        source.play()
        #expect(source.render(frames: 2) == [[0.1, 0.2], [-0.3, -0.4]])
    }

    @Test func aStreamIsAskedOnlyWhileItPlays() throws {
        let asked = Mutex<[Int]>([])
        let source = try output.makeSource(
            .stream(sampleRate: Self.sampleRate) { block in
                asked.withLock { $0.append(block.frameCount) }
                for frame in 0..<block.frameCount { block[0][frame] = 0.5 }
            },
            placement: .positioned(.none))
        _ = source.render(frames: 16)
        source.play()
        #expect(source.render(frames: 3) == [[0.5, 0.5, 0.5]])

        // The fade takes 5 frames, and nothing is asked after it.
        source.pause()
        let fade = source.render(frames: 8)[0]
        #expect(fade[0] < 0.5 && fade[0] > fade[3] && fade[3] > 0)
        #expect(Array(fade[4...]) == [0, 0, 0, 0])
        _ = source.render(frames: 8)
        #expect(asked.withLock { $0 } == [3, 5])
    }

    @Test func pauseKeepsThePlaceAndStopRewinds() throws {
        let ramp = (1...20).map { Float($0) }
        let buffer = try SoundBuffer(channels: [ramp], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: false), placement: .positioned(.none))
        source.play()
        _ = source.render(frames: 4)
        source.pause()
        // Frames 5 to 9 fade out.
        _ = source.render(frames: 8)
        source.play()
        // Frames 10 to 14 fade in, and 15 is whole again.
        #expect(source.render(frames: 6)[0][5] == 15)

        source.stop()
        _ = source.render(frames: 8)
        source.play()
        #expect(source.render(frames: 2) == [[1, 2]])
    }

    @Test func stopAndPlayWithinOneBlockStartsOver() throws {
        let buffer = try SoundBuffer(channels: [(1...20).map { Float($0) }], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: false), placement: .positioned(.none))
        source.play()
        _ = source.render(frames: 4)
        source.stop()
        source.play()
        _ = source.render(frames: 8)
        #expect(source.render(frames: 2) == [[1, 2]])
    }

    @Test func aChangeOfVolumeIsARamp() throws {
        let source = try ones(100)
        source.play()
        #expect(source.render(frames: 1) == [[1]])
        source.volume = 0
        output.update()
        let fall = source.render(frames: 6)[0]
        for (sample, expected) in zip(fall, [0.8, 0.6, 0.4, 0.2, 0, 0] as [Float]) {
            #expect(abs(sample - expected) < 0.0001)
        }
    }

    @Test func distanceFollowsTheHostsCurveFromTheListener() throws {
        let source = try ones(100, placement: .positioned(SoundAttenuation { 1 / (1 + $0) }))
        let ears = Node()
        ears.position = Vector3(0, 0, 4)
        output.listener.node = ears
        source.position = Vector3(3, 0, 0)
        output.update()
        source.play()
        #expect(abs(source.render(frames: 1)[0][0] - 1.0 / 6) < 0.0001)
    }

    @Test func aSourceFollowsItsNode() throws {
        let source = try ones(100, placement: .positioned(SoundAttenuation { $0 }))
        let parent = Node(), child = Node()
        parent.position = Vector3(0, 2, 0)
        child.position = Vector3(0, 1, 0)
        parent.addChild(child)
        source.node = child
        source.position = Vector3(50, 0, 0)
        output.update()
        source.play()
        #expect(abs(source.render(frames: 1)[0][0] - 3) < 0.0001)
    }

    @Test func pausedOutputHoldsEverySource() throws {
        let buffer = try SoundBuffer(channels: [[0.1, 0.2, 0.3]], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: false), placement: .positioned(.none))
        source.play()
        _ = source.render(frames: 1)
        output.pause()
        #expect(source.render(frames: 2) == [[0, 0]])
        output.resume()
        #expect(source.render(frames: 2) == [[0.2, 0.3]])
    }

    @Test func contentThatDoesNotFitIsRefused() throws {
        #expect(throws: SoundFailure.self) { try SoundBuffer(channels: [], sampleRate: 1) }
        #expect(throws: SoundFailure.self) { try SoundBuffer(channels: [[0], [0, 1]], sampleRate: 1) }
        let mono = try SoundBuffer(channels: [[0]], sampleRate: Self.sampleRate)
        #expect(throws: SoundFailure.self) { try output.makeSource(.buffer(mono, loops: false), placement: .stereo) }
        #expect(throws: SoundFailure.self) {
            try output.makeSource(.stream(sampleRate: .nan) { _ in }, placement: .stereo)
        }
        #expect(output.sources.isEmpty)
    }
}
