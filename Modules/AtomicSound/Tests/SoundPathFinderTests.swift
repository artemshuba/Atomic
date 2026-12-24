import AtomicBase
import Testing
import simd
@testable import AtomicSound

/// Ways around obstacles whose length is known.
struct SoundPathFinderTests {
    private static let ears = SIMD3<Float>.zero

    private func box(_ size: Vector3, at position: Vector3) -> SoundObstacle {
        SoundObstacle(.box(size: size), material: .concrete, pose: SoundPose(position: position))
    }

    /// The wall of the example, in front of the listener.
    private func wall() -> SoundPathFinder {
        SoundPathFinder(obstacles: [box(Vector3(3, 3, 0.3), at: Vector3(0, 0, -1.5))])
    }

    private func detour(_ path: SoundPath) -> SoundDetour? {
        if case .blocked(_, let around) = path { around } else { nil }
    }

    private func isClosed(_ path: SoundPath) -> Bool {
        if case .blocked(_, nil) = path { true } else { false }
    }

    /// A room of six slabs around the listener, 4 m wide inside. The front one leaves out `door` metres in its middle.
    private func room(door: Float) -> SoundPathFinder {
        let side = (4.4 - door) / 2
        return SoundPathFinder(obstacles: [
            box(Vector3(4.4, 0.2, 4.4), at: Vector3(0, 2.1, 0)), box(Vector3(4.4, 0.2, 4.4), at: Vector3(0, -2.1, 0)),
            box(Vector3(0.2, 4.4, 4.4), at: Vector3(2.1, 0, 0)), box(Vector3(0.2, 4.4, 4.4), at: Vector3(-2.1, 0, 0)),
            box(Vector3(4.4, 4.4, 0.2), at: Vector3(0, 0, 2.1)),
            box(Vector3(side, 4.4, 0.2), at: Vector3(-(door + side) / 2, 0, -2.1)),
            box(Vector3(side, 4.4, 0.2), at: Vector3((door + side) / 2, 0, -2.1))
        ])
    }

    @Test func nothingInBetweenIsFree() {
        #expect(SoundPathFinder(obstacles: []).path(from: SIMD3(0, 0, -3), to: Self.ears) == .free)
        #expect(wall().path(from: SIMD3(0, 0, -1), to: Self.ears) == .free)
        #expect(wall().path(from: SIMD3(3, 0, 0), to: Self.ears) == .free)
        #expect(wall().path(from: Self.ears, to: Self.ears) == .free)
    }

    @Test func theStringLiesOnBothEdgesOfAThickWall() throws {
        let path = wall().path(from: SIMD3(0, 0, -3), to: Self.ears)
        let expected = 2 * (Float(1.35 * 1.35 + 1.5 * 1.5)).squareRoot() + 0.3 - 3
        #expect(abs(try #require(detour(path)).length - expected) < 0.001)
    }

    @Test func theSoundArrivesFromTheNearerEdge() throws {
        let way = try #require(detour(wall().path(from: SIMD3(2.5, 0, -3), to: Self.ears)))
        #expect(way.length < 0.15)
        #expect(way.direction.x > 0.5 && abs(way.direction.y) < 0.01 && way.direction.z < 0)
        #expect(abs(simd_length(way.direction) - 1) < 0.001)
    }

    @Test func everyObstacleInTheWayTakesItsShare() {
        let finder = SoundPathFinder(obstacles: [-1, -2].map { z in
            SoundObstacle(
                .box(size: Vector3(3, 3, 0.2)), material: .wood, pose: SoundPose(position: Vector3(0, 0, Float(z))))
        })
        guard case .blocked(let through, _) = finder.path(from: SIMD3(0, 0, -3), to: Self.ears) else {
            Issue.record("Both walls are in the way.")
            return
        }

        #expect(through == SoundMaterial.wood.transmission * SoundMaterial.wood.transmission)
    }

    @Test func aClosedRoomLetsNothingInAndADoorDoes() throws {
        let outside = SIMD3<Float>(1.5, 0, -5)
        #expect(isClosed(room(door: 0).path(from: outside, to: Self.ears)))
        // Around the right post, whose corners are at 0.4 m.
        let way = try #require(detour(room(door: 0.8).path(from: outside, to: Self.ears)))
        let posts = [outside, SIMD3(0.4, 0, -2.2), SIMD3(0.4, 0, -2), Self.ears]
        let length = zip(posts, posts.dropFirst()).reduce(Float(0)) { $0 + simd_distance($1.0, $1.1) }
        #expect(abs(way.length - (length - simd_length(outside))) < 0.01)
        #expect(abs(way.direction.x / -way.direction.z) <= 0.21)
    }

    @Test func aSourceInsideAnObstacleHasNoWayOut() {
        let finder = SoundPathFinder(obstacles: [box(Vector3(1, 1, 1), at: Vector3(0, 0, -3))])
        #expect(isClosed(finder.path(from: SIMD3(0, 0, -3), to: Self.ears)))
        #expect(isClosed(finder.path(from: Self.ears, to: SIMD3(0, 0, -3))))
    }

    @Test func aSecondWallMakesTheWayLonger() throws {
        let first = box(Vector3(3, 3, 0.2), at: Vector3(0, 0, -1))
        let second = box(Vector3(3, 3, 0.2), at: Vector3(2, 0, -2))
        let source = SIMD3<Float>(0.2, 0, -3)
        let alone = try #require(detour(SoundPathFinder(obstacles: [first]).path(from: source, to: Self.ears)))
        let both = try #require(detour(SoundPathFinder(obstacles: [first, second]).path(from: source, to: Self.ears)))
        #expect(both.length > alone.length)
    }

    @Test func bothDirectionsAreEquallyLong() throws {
        for step in 0..<40 {
            let source = SIMD3<Float>(Float(step) * 0.1 - 2, Float(step % 7) * 0.2 - 0.6, -3.5)
            let there = wall().path(from: source, to: Self.ears), back = wall().path(from: Self.ears, to: source)
            guard let there = detour(there), let back = detour(back) else {
                #expect(there == .free && back == .free)
                continue
            }
            // The half-planes are not the same ones on the way back.
            #expect(abs(there.length - back.length) < 0.03)
        }
    }

    /// A source that walks past the wall must neither jump in level nor in direction.
    @Test func levelAndDirectionChangeSmoothly() {
        var last: (gain: Float, direction: SIMD3<Float>)?
        var blocked = 0
        for step in 0...1200 {
            let source = SIMD3<Float>(Float(step) * 0.01 - 6, 0.1, -3)
            let path = wall().path(from: source, to: Self.ears)
            var now = (gain: Float(1), direction: simd_normalize(source))
            if let way = detour(path) {
                blocked += 1
                now = (SoundLoss(detour: way.length).gain, way.direction)
            } else {
                #expect(path == .free, "There is always a way around a free-standing wall.")
            }
            if let last {
                #expect(abs(now.gain - last.gain) < 0.05, "at \(source.x)")
                #expect(simd_distance(now.direction, last.direction) < 0.1, "at \(source.x)")
            }
            last = now
        }
        #expect(blocked > 500)
    }
}
