import AtomicBase
import Foundation
import Testing
import simd
@testable import AtomicSound

/// What occluders do to a source's samples. Nothing here opens a device.
@MainActor
struct SoundMufflerTests {
    private static let sampleRate = 48_000.0
    /// Samples between two updates at 60 frames per second.
    private static let frame = 800

    private func strength(_ samples: ArraySlice<Float>) -> Float {
        (samples.reduce(0) { $0 + $1 * $1 } / Float(samples.count)).squareRoot()
    }

    private func tone(_ frequency: Double, count: Int) -> [Float] {
        (0..<count).map { Float(sin(2 * .pi * frequency * Double($0) / Self.sampleRate)) }
    }

    /// The gain of a tone after a loss.
    private func gain(_ frequency: Double, _ loss: SoundLoss) -> Float {
        let muffler = SoundMuffler(sampleRate: Self.sampleRate)
        muffler.set(loss)
        var samples = tone(frequency, count: 9600)
        let before = strength(samples.suffix(4800))
        muffler.apply(to: &samples, count: samples.count)
        return strength(samples.suffix(4800)) / before
    }

    /// The example: a concrete wall between the listener and a source that plays `samples` once.
    private func scene(_ samples: [Float]) throws -> (output: SoundOutput, source: SoundSource) {
        let output = SoundOutput(mode: .muted)
        let buffer = try SoundBuffer(channels: [samples], sampleRate: Self.sampleRate)
        let source = try output.makeSource(.buffer(buffer, loops: false), placement: .positioned(.none))
        output.makeOccluder(.box(size: Vector3(3, 3, 0.3)), material: .concrete).position = Vector3(0, 0, -1.5)
        output.start()
        source.play()
        return (output, source)
    }

    @Test func aLongerWayIsQuieterAndDuller() {
        // 1.3 m is the wall of the example. The curve asks for 0.16 and 0.04.
        #expect(abs(gain(250, SoundLoss(detour: 1.3)) - 0.16) < 0.01)
        #expect(abs(gain(4000, SoundLoss(detour: 1.3)) - 0.04) < 0.01)
        #expect(gain(250, SoundLoss(detour: 3)) < gain(250, SoundLoss(detour: 1.3)))
        #expect(SoundLoss(detour: 0) == .none)
    }

    @Test(arguments: SoundMaterial.allCases) func materialsTakeMoreOfTheHighNotes(material: SoundMaterial) {
        let loss = material.transmission
        #expect(loss.high < loss.low && loss.low < 1)
        #expect((loss + .none) == .none && (loss + loss).low < 1)
    }

    @Test func aFreeSourceKeepsItsSamplesExactly() throws {
        let samples = tone(1000, count: 4000)
        let (output, source) = try scene(samples)
        source.position = Vector3(3, 0, 0)
        output.update()
        #expect(source.render(frames: 4000)[0] == samples)
        #expect(!source.isOccluded && source.apparentPosition == source.position)
    }

    /// The user heard every knock twice at the edge, because the free sound and its bent copy played together.
    @Test func aKnockAtTheEdgeIsHeardOnce() throws {
        var knock = [Float](repeating: 0, count: 4000)
        knock[100] = 1
        let (output, source) = try scene(knock)
        source.position = Vector3(3.2, 0, -3)
        output.update()
        #expect(source.isOccluded)

        let heard = source.render(frames: 4000)[0]
        #expect(heard[100] == heard.max() && heard[100] > 0.5)
        #expect(heard.dropFirst(130).allSatisfy { abs($0) < 0.001 })
    }

    /// The source of the example passes both edges of the wall at full speed while it plays a tone.
    @Test func passingTheEdgesAddsNothingToATone() throws {
        let frequency = 440.0, frames = 240
        let (output, source) = try scene(tone(frequency, count: Self.frame * frames))
        var heard: [Float] = [], wasOccluded: [Bool] = []
        for frame in 0..<frames {
            // Four seconds, from the left over the wall's front to the right.
            let angle = (Double(frame) / Double(frames) - 0.5) * .pi
            source.position = Vector3(Float(sin(angle) * 3), 0, Float(-cos(angle) * 3))
            output.update()
            wasOccluded.append(source.isOccluded)
            heard += source.render(frames: Self.frame)[0]
        }
        #expect(!wasOccluded[0] && wasOccluded[frames / 2] && !wasOccluded[frames - 1])

        // A pure tone of slowly changing level obeys x[n+1] + x[n-1] = 2 cos(w) x[n]. A click does not.
        let factor = Float(2 * cos(2 * .pi * frequency / Self.sampleRate))
        let largest = (1..<heard.count - 1).map { abs(heard[$0 + 1] + heard[$0 - 1] - factor * heard[$0]) }.max() ?? 1
        #expect(largest < 0.001)
        #expect(strength(heard[(Self.frame * 119)..<(Self.frame * 121)]) < 0.15)
    }

    @Test func aSoundThatStartsBehindTheWallIsMuffledFromItsFirstSample() throws {
        let (output, source) = try scene([Float](repeating: 1, count: 4000))
        source.position = Vector3(3, 0, 0)
        source.stop()
        output.update()
        _ = source.render(frames: 100)
        source.position = Vector3(0, 0, -3)
        source.play()
        output.update()
        #expect(source.render(frames: 4000)[0].allSatisfy { $0 < 0.2 })
    }

    @Test func theLongerWayFollowsTheDistanceCurve() throws {
        let output = SoundOutput(mode: .muted)
        let ones = SoundContent.stream(sampleRate: Self.sampleRate) { $0[0].update(repeating: 1) }
        // Nothing is heard beyond 4 m. The straight way has 3 m and the way around 4.3 m.
        let source = try output.makeSource(ones, placement: .positioned(SoundAttenuation { $0 < 4 ? 1 : 0 }))
        source.position = Vector3(0, 0, -3)
        source.play()
        output.makeOccluder(.box(size: Vector3(3, 3, 0.3)), material: .concrete).position = Vector3(0, 0, -1.5)
        output.start()
        output.update()
        // Only what concrete lets through is left, and that comes straight from the source.
        let rest = source.render(frames: 9600)[0].last ?? 1
        #expect(abs(rest - SoundMaterial.concrete.transmission.gain) < 0.0005)
        #expect(simd_distance(source.apparentPose.position, source.pose.position) < 0.001)
    }

    @Test func aRemovedOrMovedWallNoLongerMuffles() throws {
        let (output, source) = try scene([1])
        source.position = Vector3(0, 0, -3)
        output.update()
        #expect(source.isOccluded)
        output.occluders[0].position = Vector3(10, 0, 0)
        output.update()
        #expect(!source.isOccluded)
        output.occluders[0].position = Vector3(0, 0, -1.5)
        output.update()
        #expect(source.isOccluded)
        output.remove(output.occluders[0])
        output.update()
        #expect(!source.isOccluded)
    }
}
