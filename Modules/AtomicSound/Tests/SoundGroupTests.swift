import AtomicBase
import CoreAudio
import Synchronization
import Testing
@testable import AtomicSound

/// One callback for several sources, in a muted output and with the requests of a real device replayed by hand.
@MainActor
struct SoundGroupTests {
    /// Writes a counter that all sources share, and remembers the calls.
    private final class Counter: Sendable {
        private let state = Mutex<(next: Int, blocks: [Int])>((1, []))

        var blocks: [Int] { state.withLock { $0.blocks } }

        /// The frame's number in every channel: positive for each source's first channel, negative for the second.
        func fill(_ block: SoundGroupBlock, stereoSource: Int?) {
            state.withLock { state in
                for frame in 0..<block.frameCount {
                    for source in 0..<block.sourceCount { block[source][frame] = Float(state.next + frame) }
                    if let stereoSource { block[stereoSource, 1][frame] = -Float(state.next + frame) }
                }
                state.next += block.frameCount
                state.blocks.append(block.frameCount)
            }
        }
    }

    private static let sampleRate = 1000.0

    /// Asks one source as the system does.
    private func ask(_ renderer: SoundGroupRenderer, _ source: Int, frames: Int, at time: UInt64) -> [Float] {
        let samples = UnsafeMutablePointer<Float>.allocate(capacity: frames)
        let buffers = AudioBufferList.allocate(maximumBuffers: 1)
        defer {
            samples.deallocate()
            buffers.unsafeMutablePointer.deallocate()
        }
        samples.initialize(repeating: 0, count: frames)
        buffers[0] = AudioBuffer(
            mNumberChannels: 1, mDataByteSize: UInt32(frames * MemoryLayout<Float>.stride), mData: samples)
        _ = renderer.read(source, frameCount: frames, hostTime: time, into: buffers)
        return Array(UnsafeBufferPointer(start: samples, count: frames))
    }

    private func makeRenderer(_ sources: Int, _ counter: Counter) -> SoundGroupRenderer {
        let renderer = SoundGroupRenderer(
            sampleRate: Self.sampleRate, channelCounts: [Int](repeating: 1, count: sources)
        ) { counter.fill($0, stereoSource: nil) }
        renderer.transport.play()
        return renderer
    }

    @Test func allSourcesHearTheSameFramesAndStereoKeepsBothSides() throws {
        let output = SoundOutput(mode: .muted), counter = Counter()
        let group = try output.makeGroup(
            sampleRate: Self.sampleRate, placements: [.stereo, .positioned(.none), .positioned(.none)]
        ) { counter.fill($0, stereoSource: 0) }
        output.start()
        #expect(group.render(frames: 2) == [[[0, 0], [0, 0]], [[0, 0]], [[0, 0]]])
        group.play()
        // Two frames were already prepared while the group was silent.
        _ = group.render(frames: 2)
        let first = group.render(frames: 3), second = group.render(frames: 2)
        #expect(first == [[[1, 2, 3], [-1, -2, -3]], [[1, 2, 3]], [[1, 2, 3]]])
        #expect(second == [[[4, 5], [-4, -5]], [[4, 5]], [[4, 5]]])
        #expect(counter.blocks == [2, 3, 2])
    }

    @Test func volumesAndDistancesBelongToEachSource() throws {
        let output = SoundOutput(mode: .muted)
        let group = try output.makeGroup(
            sampleRate: Self.sampleRate,
            placements: [.positioned(.none), .positioned(.none), .positioned(SoundAttenuation { 1 / $0 })]
        ) { block in
            for source in 0..<block.sourceCount { block[source].update(repeating: 1) }
        }
        for source in group.sources { source.position = Vector3(0, 0, -4) }
        group.sources[1].volume = 0.5
        output.start()
        output.update()
        group.play()
        _ = group.render(frames: 10)
        #expect(group.render(frames: 1) == [[[1]], [[0.5]], [[0.25]]])
    }

    @Test func pauseHoldsThePlaceOfTheWholeGroup() throws {
        let output = SoundOutput(mode: .muted), counter = Counter()
        let group = try output.makeGroup(
            sampleRate: Self.sampleRate, placements: [.positioned(.none), .positioned(.none)]
        ) { counter.fill($0, stereoSource: nil) }
        output.start()
        group.play()
        _ = group.render(frames: 4)
        group.sources[1].pause()
        #expect(!group.isPlaying)
        _ = group.render(frames: 20)
        let asked = counter.blocks.reduce(0, +)
        #expect(group.render(frames: 4) == [[[0, 0, 0, 0]], [[0, 0, 0, 0]]])
        #expect(counter.blocks.reduce(0, +) == asked)

        // Six frames were read ahead or faded, then the count goes on without a gap.
        group.play()
        let whole = group.render(frames: 12)
        #expect(whole[0] == whole[1])
        #expect(whole[0][0].last == Float(asked + 10))
        output.pause()
        #expect(group.render(frames: 2) == [[[0, 0]], [[0, 0]]])
        output.resume()
        #expect(group.render(frames: 1)[0][0] == [Float(asked + 11)])
    }

    /// Seen on a device: at 44.1 kHz one source wants 236 frames in a cycle in which another wants 235.
    @Test func differentBlockSizesLoseAndRepeatNothing() {
        let counter = Counter(), renderer = makeRenderer(2, counter)
        let sizes = [[6, 5], [5, 5], [5, 6], [5, 5], [6, 5], [5, 6]]
        var heard: [[Float]] = [[], []]
        for (cycle, sizes) in sizes.enumerated() {
            for source in 0..<2 {
                heard[source] += ask(renderer, source, frames: sizes[source], at: UInt64(cycle + 1))
            }
        }
        for source in heard { #expect(source == (1...source.count).map { Float($0) }) }
        // One call per cycle, whichever source comes first.
        #expect(counter.blocks.count == sizes.count)
    }

    /// Seen on a device: a stereo source is asked several cycles before the positioned ones.
    @Test func theContentWaitsForTheLastSource() {
        let counter = Counter(), renderer = makeRenderer(2, counter)
        renderer.waitForAll()
        for cycle in 1...3 { #expect(ask(renderer, 0, frames: 4, at: UInt64(cycle)) == [0, 0, 0, 0]) }
        #expect(counter.blocks.isEmpty)
        for cycle in 4...4 { for source in 0..<2 { _ = ask(renderer, source, frames: 4, at: UInt64(cycle)) } }
        // Both are there, so the count starts at the same frame for both.
        let heard = (0..<2).map { ask(renderer, $0, frames: 4, at: 5) }
        #expect(heard == [[0, 0, 1, 2], [0, 0, 1, 2]])
    }

    @Test func aSourceThatNeverComesDelaysTheOthersOnlyForHalfASecond() {
        let counter = Counter(), renderer = makeRenderer(2, counter)
        renderer.waitForAll()
        for cycle in 1...60 { _ = ask(renderer, 0, frames: 10, at: UInt64(cycle)) }
        #expect(counter.blocks.reduce(0, +) == 90)
    }

    @Test func aSourceThatDroppedOutJoinsTheOthers() {
        let counter = Counter(), renderer = makeRenderer(2, counter)
        for cycle in 1...3 { for source in 0..<2 { _ = ask(renderer, source, frames: 4, at: UInt64(cycle)) } }
        for cycle in 4...9 { _ = ask(renderer, 0, frames: 4, at: UInt64(cycle)) }
        #expect(ask(renderer, 0, frames: 2, at: 10) == ask(renderer, 1, frames: 2, at: 10))
    }

    @Test func aHugeRequestIsSilentInsteadOfWritingOutside() {
        let renderer = makeRenderer(1, Counter())
        #expect(ask(renderer, 0, frames: 40_000, at: 1).allSatisfy { $0 == 0 })
        #expect(ask(renderer, 0, frames: 16_384, at: 2).last == 16_384)
        #expect(ask(renderer, 0, frames: 2, at: 3) == [16_385, 16_386])
    }

    @Test func aGroupComesAndGoesAsAWhole() throws {
        let output = SoundOutput(mode: .muted)
        #expect(throws: SoundFailure.self) { try output.makeGroup(sampleRate: 0, placements: [.stereo]) { _ in } }
        #expect(throws: SoundFailure.self) { try output.makeGroup(sampleRate: 1, placements: []) { _ in } }
        let group = try output.makeGroup(sampleRate: 1000, placements: [.stereo, .positioned()]) { _ in }
        output.remove(group.sources[0])
        #expect(output.sources.count == 2)
        output.remove(group)
        #expect(output.sources.isEmpty && output.groups.isEmpty)
    }
}
