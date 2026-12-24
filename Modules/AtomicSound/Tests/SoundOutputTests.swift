import AtomicBase
import Testing
@testable import AtomicSound

/// The life of an output, with a stand-in for the system's renderer.
@MainActor
struct SoundOutputTests {
    /// What one output did: the renderers it made, its failures, and the time it sees.
    private final class Log {
        var backends: [FakeBackend] = []
        var failures: [SoundFailure] = []
        var now = ContinuousClock.now
        var prepare: (FakeBackend) -> Void = { _ in }
    }

    private static let frame = Duration.milliseconds(50)
    private static let refusal = SoundFailure(.device, reason: "no device")

    private let log = Log()

    private func makeOutput(_ mode: SoundOutput.Mode = .device) -> SoundOutput {
        let log = log
        return SoundOutput(
            mode: mode,
            makeBackend: {
                let backend = FakeBackend()
                log.prepare(backend)
                log.backends.append(backend)
                return backend
            },
            clock: { log.now }, onFailure: { log.failures.append($0) })
    }

    private func stream(_ output: SoundOutput) throws -> SoundSource {
        try output.makeSource(.stream(sampleRate: 48_000) { _ in }, placement: .positioned())
    }

    /// Updates once per frame while the device is silent.
    private func wait(_ seconds: Double, _ output: SoundOutput) {
        for _ in 0...Int(seconds / 0.05) {
            log.now += Self.frame
            output.update()
        }
    }

    @Test func aMutedOutputNeverMakesARenderer() throws {
        let output = makeOutput(.muted)
        _ = try stream(output)
        _ = output.makeOccluder(.box(size: Vector3(1, 1, 1)), material: .brick)
        output.start()
        wait(3, output)
        output.pause()
        output.resume()
        output.stop()
        output.start()
        #expect(log.backends.isEmpty)
        #expect(output.state == .running)
    }

    @Test func theDeviceOpensOnlyWithStart() throws {
        let output = makeOutput()
        _ = try stream(output)
        output.update()
        #expect(log.backends.isEmpty)
        output.start()
        #expect(log.backends.count == 1)
        #expect(log.backends[0].calls == [.addSource, .start])
    }

    @Test func pauseResumeAndStopReachTheRenderer() throws {
        let output = makeOutput()
        output.start()
        output.pause()
        #expect(output.state == .paused)
        output.resume()
        #expect(output.state == .running)
        output.stop()
        #expect(output.state == .stopped)
        #expect(log.backends[0].calls == [.start, .pause, .start, .stop])
    }

    @Test func sourcesAndOccludersComeAndGoWhilePlaying() throws {
        let output = makeOutput()
        output.start()
        let source = try stream(output)
        let wall = output.makeOccluder(.box(size: Vector3(1, 1, 1)), material: .wood)
        output.remove(source)
        output.remove(source)
        output.remove(wall)
        #expect(log.backends[0].calls == [.start, .addSource, .removeSource])
        #expect(output.sources.isEmpty && output.occluders.isEmpty)
    }

    @Test func aDeviceThatDoesNotStartIsReportedAndCanBeTriedAgain() {
        log.prepare = { $0.startError = Self.refusal }
        let output = makeOutput()
        output.start()
        #expect(output.state == .failed(Self.refusal))
        wait(3, output)
        #expect(log.failures == [Self.refusal])
        #expect(log.backends.count == 1)

        log.prepare = { _ in }
        output.start()
        #expect(output.state == .running)
    }

    @Test func oneRefusedSourceDoesNotStopTheOthers() throws {
        let failure = SoundFailure(.source, reason: "no stream")
        log.prepare = { $0.addError = failure }
        let output = makeOutput()
        _ = try stream(output)
        output.start()
        #expect(output.state == .running)
        #expect(log.failures == [failure])
    }

    @Test func aLostDeviceIsOpenedOnceMoreWithTheSameSources() throws {
        let output = makeOutput()
        let source = try stream(output)
        source.play()
        output.start()
        wait(1.2, output)
        #expect(log.backends.count == 2)
        #expect(log.backends[0].calls.last == .stop)
        #expect(log.backends[1].calls == [.addSource, .start])
        #expect(source.isPlaying)

        // The new device works, so a later loss is handled again.
        log.backends[1].pull(source)
        wait(0.5, output)
        #expect(output.state == .running && log.failures.isEmpty)
        wait(1, output)
        #expect(log.backends.count == 3)
    }

    @Test func aDeviceThatStaysSilentFailsOnce() throws {
        let output = makeOutput()
        _ = try stream(output)
        output.start()
        wait(5, output)
        #expect(log.backends.count == 2)
        #expect(log.failures.map(\.subject) == [.device])
        #expect(output.state == .failed(log.failures[0]))
    }

    @Test func aWorkingAnEmptyOrAHaltedOutputIsNotLost() throws {
        let output = makeOutput()
        output.start()
        wait(3, output)
        let source = try stream(output)
        for _ in 0..<100 {
            log.now += Self.frame
            log.backends[0].pull(source)
            output.update()
        }
        // A debugger or a loading screen stops the updates for a minute.
        log.now += .seconds(60)
        output.update()
        output.pause()
        wait(3, output)
        #expect(log.backends.count == 1)
        #expect(log.failures.isEmpty)
    }
}
