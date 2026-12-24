import AtomicEnvironment
import Testing
import simd

struct WindFieldTests {
    @Test func localFlowAndCrestTravel() {
        var field = WindField(direction: SIMD2(0, -3), speed: 2)
        #expect(field.velocity(at: .zero) == SIMD2(0, -2))
        field.launchGust(at: SIMD2(5, 6), strength: 8, radius: 4, travelSpeed: 3)
        field.advance(by: 2)
        var steady = WindField(direction: SIMD2(0, -1), speed: 2)
        steady.advance(by: 2)
        for (z, expected): (Float, Float) in [(0, 8), (2, 4), (-2, 4), (-4, 0), (6, 0)] {
            let p = SIMD2<Float>(3, z)
            let delta = field.velocity(at: p) - steady.velocity(at: p)
            #expect(abs(delta.y + expected) < 0.00001)
            #expect(delta.x == 0)
        }
    }

    @Test func rippleTravelsWithTheWindAndWraps() {
        var field = WindField(direction: SIMD2(1, 0), speed: 3)
        let initial = field.velocity(at: SIMD2(3, 0))
        #expect(abs(initial.x - 3.96) < 0.00001)
        field.advance(by: 5)
        #expect(field.phase == 3)
        #expect(field.velocity(at: SIMD2(6, 0)) == initial)
    }

    @Test func gustinessWidensTheRipples() {
        func speeds(_ field: WindField) -> [Float] {
            (0..<48).map { simd_length(field.velocity(at: SIMD2(Float($0) * 0.25, 0))) }
        }
        let steady = speeds(WindField(speed: 2, gustiness: 0)), puffs = speeds(WindField(speed: 2, gustiness: 0.8))
        #expect(steady.allSatisfy { abs($0 - 2) < 1e-5 })
        #expect(abs((puffs.min() ?? 0) - 0.4) < 0.05 && abs((puffs.max() ?? 0) - 3.6) < 0.05)
        #expect(speeds(WindField(speed: 2)) == speeds(WindField(speed: 2, gustiness: 0.32)))
        #expect(WindField(speed: 2, gustiness: .nan).gustiness == 0 && WindField(speed: 2, gustiness: 5).gustiness == 1)
    }

    @Test func calmAndInvalidUpdates() {
        var field = WindField(direction: .zero, speed: .nan)
        field.launchGust(at: .zero, strength: 4, radius: 0, travelSpeed: 3)
        #expect(field.gust == nil)
        #expect(field.velocity(at: SIMD2(1, 4)) == .zero)
        field.launchGust(at: .zero, strength: 4, radius: 1, travelSpeed: 3)
        field.advance(by: .infinity)
        field.advance(by: -1)
        #expect(field.velocity(at: .zero) == SIMD2(4, 0))
    }

    @Test func branchLagsAndSettlesIndependentOfStepSize() {
        var branch = WindResponse()
        let target = SIMD2<Float>(1, -2)
        branch.advance(toward: target, angularFrequency: 5, seconds: 0.2)
        #expect(abs(branch.value.x - (1 - 2 / exp(Float(1)))) < 0.00001)
        #expect(branch.value.y == -2 * branch.value.x)
        var split = WindResponse()
        for _ in 0..<12 { split.advance(toward: target, angularFrequency: 5, seconds: 1 / 60) }
        #expect(simd_distance(branch.value, split.value) < 0.00001)
        branch.advance(toward: .zero, angularFrequency: 5, seconds: 4)
        #expect(simd_length(branch.value) < 0.00001)
    }
}
