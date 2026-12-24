import CoreAudio
@testable import AtomicSound

/// Stands in for the system's renderer and records what the output asked of it. It opens nothing.
@MainActor
final class FakeBackend: SoundBackend {
    enum Call: Equatable {
        case start, pause, stop, addSource, removeSource
    }

    private static let blockFrames = 64

    var startError: SoundFailure?
    var addError: SoundFailure?
    private(set) var calls: [Call] = []
    private(set) var updates = 0

    func start() throws {
        calls.append(.start)
        if let startError { throw startError }
    }

    func pause() { calls.append(.pause) }
    func stop() { calls.append(.stop) }

    func add(_ source: SoundSource) throws {
        calls.append(.addSource)
        if let addError { throw addError }
    }

    func remove(_ source: SoundSource) { calls.append(.removeSource) }
    func update(_ output: SoundOutput) { updates += 1 }

    /// Asks a source for samples, as a working device does.
    func pull(_ source: SoundSource) {
        let samples = UnsafeMutablePointer<Float>.allocate(capacity: Self.blockFrames)
        let buffers = AudioBufferList.allocate(maximumBuffers: 1)
        defer {
            samples.deallocate()
            buffers.unsafeMutablePointer.deallocate()
        }
        buffers[0] = AudioBuffer(
            mNumberChannels: 1, mDataByteSize: UInt32(Self.blockFrames * MemoryLayout<Float>.stride), mData: samples)
        _ = source.voice.render(frameCount: Self.blockFrames, hostTime: 0, into: buffers)
    }
}
