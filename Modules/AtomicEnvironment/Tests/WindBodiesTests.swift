import AtomicEnvironment
import Testing
import simd

struct WindBodiesTests {
    private static let step: Float = 1 / 60

    private func run(_ bodies: inout WindBodies, seconds: Float, wind: SIMD2<Float>,
                     ground: (SIMD2<Float>) -> Float? = { _ in 0 }) {
        for _ in 0..<Int((seconds / Self.step).rounded()) {
            bodies.step(by: Self.step, wind: { _ in wind }, ground: ground)
        }
    }

    private func field(count: Int = 200, seed: UInt64 = 7) -> WindBodies {
        var bodies = WindBodies(seed: seed)
        for index in 0..<count {
            bodies.add(WindBody(at: SIMD3(Float(index % 20) * 0.3, 0, Float(index / 20) * 0.3), isGrounded: true))
        }
        return bodies
    }

    @Test func calmAirLeavesEverythingAsleep() {
        var bodies = field()
        let before = bodies.bodies.map(\.position)
        run(&bodies, seconds: 2, wind: SIMD2(0.8, 0))
        #expect(bodies.awake.isEmpty)
        #expect(bodies.bodies.map(\.position) == before)
    }

    @Test func weakWindStirsWithoutCarrying() {
        var bodies = field()
        let before = bodies.bodies.map(\.position)
        run(&bodies, seconds: 2, wind: SIMD2(1.2, 0))
        // The others have a lull just now.
        #expect(bodies.awake.count > 100)
        #expect(bodies.bodies.map(\.position) == before)
        #expect(bodies.bodies.contains { $0.orientation.act(SIMD3(0, 1, 0)).x > 0.05 })
        run(&bodies, seconds: 2, wind: .zero)
        #expect(bodies.awake.isEmpty)
        #expect(bodies.bodies.allSatisfy { $0.orientation.act(SIMD3(0, 1, 0)).y > 0.999 })
    }

    @Test func gustsCarryBodiesDownwindAndLayThemDown() {
        var bodies = field()
        let before = bodies.bodies.map(\.position)
        var highest: Float = 0
        for _ in 0..<180 {
            bodies.step(by: Self.step, wind: { _ in SIMD2(5, 0) }, ground: { _ in 0 })
            highest = max(highest, bodies.bodies.map(\.position.y).max() ?? 0)
        }
        run(&bodies, seconds: 6, wind: .zero)

        let travels = zip(bodies.bodies, before).map { $0.position - $1 }
        #expect(travels.allSatisfy { $0.x > 2 && $0.x < 16 })
        #expect(highest > 0.1 && highest < 2, "\(highest)")
        #expect(bodies.awake.isEmpty)
        #expect(bodies.bodies.allSatisfy { $0.isGrounded && $0.position.y == 0 })
    }

    /// The ground gives no push of its own, so nothing jumps up.
    @Test func bodiesLeaveTheGroundGently() {
        var bodies = field()
        var fastest: Float = 0, flying = 0
        for _ in 0..<180 {
            let before = bodies.bodies
            bodies.step(by: Self.step, wind: { _ in SIMD2(4, 0) }, ground: { _ in 0 })
            for (body, old) in zip(bodies.bodies, before) where old.isGrounded && !body.isGrounded {
                fastest = max(fastest, body.velocity.y)
                flying += 1
            }
        }
        #expect(flying > 50 && fastest <= 0.4, "\(flying), \(fastest)")
    }

    /// Neighbours in one wind drift apart, slacken and turn, each in its own time.
    @Test func slidingBodiesWander() {
        var bodies = WindBodies(seed: 3)
        let kind = WindBody.Kind(slideSpeed: 1.6, liftSpeed: .infinity)
        for _ in 0..<60 { bodies.add(WindBody(kind, at: .zero, isGrounded: true)) }
        run(&bodies, seconds: 4, wind: SIMD2(2, 0))
        let places = bodies.bodies.map(\.position), ways = places.map(\.x).sorted()
        #expect(ways[50] - ways[10] > 0.3, "\(ways)")
        #expect(places.contains { $0.z > 0.15 } && places.contains { $0.z < -0.15 })
    }

    @Test func aFootSendsABodyAsideAndItRestsAgain() {
        var bodies = field(count: 2)
        let other = bodies.bodies[1].position
        bodies.kick(0, velocity: SIMD3(.nan, 0, 0))
        #expect(bodies.awake.isEmpty)
        bodies.kick(0, velocity: SIMD3(1.5, 0.5, 0))
        run(&bodies, seconds: 3, wind: .zero)
        let place = bodies.bodies[0].position
        #expect(place.x > 0.05 && place.x < 0.6 && place.y == 0, "\(place)")
        #expect(bodies.bodies[1].position == other && bodies.awake.isEmpty)
    }

    @Test func heavySheetsSlideButStayDown() {
        var bodies = WindBodies()
        bodies.add(WindBody(WindBody.Kind(radius: 0.2, slideSpeed: 3, liftSpeed: .infinity), at: .zero,
                            isGrounded: true))
        var isLifted = false
        for _ in 0..<120 {
            bodies.step(by: Self.step, wind: { _ in SIMD2(0, 5) }, ground: { _ in 0 })
            isLifted = isLifted || !bodies.bodies[0].isGrounded
        }
        #expect(!isLifted)
        #expect(bodies.bodies[0].position.z > 0.5)
    }

    /// A curb of 15 cm at x = 7 and a wall at x = 9.
    @Test func curbsStopSlidingBodiesAndWallsStopAll() {
        func street(_ point: SIMD2<Float>) -> Float? { point.x > 9 ? nil : point.x > 7 ? 0.15 : 0 }
        var sliding = WindBodies()
        let kind = WindBody.Kind(radius: 0.05, slideSpeed: 1.5, liftSpeed: .infinity)
        for index in 0..<20 { sliding.add(WindBody(kind, at: SIMD3(6, 0, Float(index) * 0.2), isGrounded: true)) }
        run(&sliding, seconds: 4, wind: SIMD2(4, 0.5), ground: street)
        #expect(sliding.bodies.allSatisfy { $0.position.x > 6.8 && $0.position.x <= 6.951 && $0.position.y == 0 })

        var flying = field()
        var buried = 0
        for _ in 0..<600 {
            flying.step(by: Self.step, wind: { _ in SIMD2(6, 0) }, ground: street)
            buried += flying.bodies.count { body in
                guard let floor = street(SIMD2(body.position.x, body.position.z)) else { return true }
                return body.position.y < floor - 0.031
            }
        }
        #expect(buried == 0)
        #expect(flying.bodies.contains { $0.position.x > 8 })
    }

    @Test func bodiesSinkAtTheirFallSpeedAndStepOffLedges() {
        var bodies = WindBodies()
        bodies.add(WindBody(WindBody.Kind(fallSpeed: 1), at: SIMD3(0, 20, 0)))
        run(&bodies, seconds: 5, wind: .zero)
        let fallen = 20 - bodies.bodies[0].position.y
        // Gliding on the edge is faster than sinking flat, never slower.
        #expect(fallen > 4 && fallen < 15, "\(fallen)")

        var ledge = WindBodies()
        ledge.add(WindBody(WindBody.Kind(liftSpeed: .infinity), at: SIMD3(0, 1, 0), isGrounded: true))
        run(&ledge, seconds: 6, wind: SIMD2(4, 0)) { $0.x > 0.5 ? 0 : 1 }
        #expect(ledge.bodies[0].position.x > 0.5 && ledge.bodies[0].position.y == 0)
    }

    @Test func equalCallsGiveEqualMotion() {
        var first = field(), second = field(), other = field(seed: 8)
        run(&first, seconds: 3, wind: SIMD2(5, 1))
        run(&second, seconds: 3, wind: SIMD2(5, 1))
        run(&other, seconds: 3, wind: SIMD2(5, 1))
        #expect(first.bodies.map(\.position) == second.bodies.map(\.position))
        #expect(first.bodies.map(\.position) != other.bodies.map(\.position))
    }

    @Test func invalidInputChangesNothing() {
        var bodies = field(count: 5)
        let before = bodies.bodies.map(\.position)
        for seconds in [0, -1, .nan, Float.infinity] {
            bodies.step(by: seconds, wind: { _ in SIMD2(9, 0) }, ground: { _ in 0 })
        }
        #expect(bodies.bodies.map(\.position) == before)
        let kind = WindBody.Kind(fallSpeed: 0, radius: .nan, slideSpeed: -1, liftSpeed: .nan)
        #expect(kind.fallSpeed == 1.3 && kind.radius == 0.06 && kind.slideSpeed == 2 && kind.liftSpeed == 3)
    }
}
