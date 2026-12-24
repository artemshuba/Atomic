// atomic-feature: environment.wind_bodies
import simd

/// Leaves, paper and other light litter that the wind stirs, carries and lays down again.
///
/// Unlike particles, bodies have no lifetime. They come to rest, cost almost nothing while they lie, and move on with
/// the next gust. They do not touch each other. Equal seeds and equal calls give equal motion.
///
/// Call ``step(by:wind:ground:)`` at a fixed rate and draw ``awake`` bodies again. All others have not moved.
public struct WindBodies: Sendable {
    private static let gravity: Float = 9.81
    /// Longer steps are cut, because a body could cross a thin wall.
    private static let longestStep: Float = 1 / 30

    /// Friction between litter and ground.
    private static let friction: Float = 0.5
    /// The share of the air's grip that is left when the air passes along the flat side.
    private static let edgeGrip: Float = 0.12
    /// How strongly the air turns the flat side against the flow, and how fast it brakes a spin (1/s).
    private static let steering: Float = 0.05, spinDrag: Float = 1.6
    /// The strength of random turns in the air.
    private static let tumbling: Float = 14
    private static let fastestSpin: Float = 25
    /// Eddies as a share of the wind, along the ground and upward.
    private static let eddies = SIMD3<Float>(0.35, 0.22, 0.35)
    /// Metres above the ground at which the eddies reach half their strength.
    private static let calmLayer: Float = 0.4

    /// The share of the slide speed at which a lying body begins to tremble.
    private static let stirring: Float = 0.5
    /// The steepest tilt of a trembling body, as a slope, and the rate at which it follows (1/s).
    private static let trembling: Float = 0.55, settling: Float = 12
    /// How often a body lifts per second when the wind is twice its lift speed.
    private static let liftRate: Float = 1.5
    /// How fast a body leaves the ground (m/s). The wind does the rest.
    private static let liftStart: ClosedRange<Float> = 0.15...0.4
    /// How often a body skips per metre that it slides, and the speed from which it does (m/s).
    private static let skipRate: Float = 1.6, skipping: Float = 0.35
    /// The friction of a lying body, relative to one that slides.
    private static let sticking: Float = 1.3
    /// The swirls at the ground as shares of the wind: along it and aside.
    private static let swirls = SIMD2<Float>(0.6, 0.7)
    /// How quickly a sliding body turns on the spot.
    private static let twisting: Float = 9
    /// The fastest spin at that moment (rad/s).
    private static let liftSpin: Float = 3
    /// The ledge that a sliding body still passes, up or down (metres).
    private static let ledge: Float = 0.03
    /// The slope and the seconds of stillness from which a body rests.
    private static let level: Float = 0.9995, patience: Float = 0.25
    /// Resting bodies are asked in turns, one of this many per step.
    private static let shifts = 8

    public private(set) var bodies: [WindBody] = []
    /// The bodies that moved in the last step or may move in the next one, as indices into ``bodies``.
    public private(set) var awake: [Int] = []

    private var isAwake: [Bool] = []
    private var shift = 0
    private var random: WindRandom

    public init(seed: UInt64 = 1) { random = WindRandom(state: seed) }

    /// Adds a body and returns its index, which never changes. A grounded one starts at rest.
    @discardableResult
    public mutating func add(_ body: WindBody) -> Int {
        bodies.append(body)
        isAwake.append(false)
        replace(bodies.count - 1, with: body)
        return bodies.count - 1
    }

    /// Reuses an index for another body, for example one that has blown out of sight.
    public mutating func replace(_ index: Int, with body: WindBody) {
        bodies[index] = body
        bodies[index].phase = random.next() * 100
        if !body.isGrounded { wake(index) }
    }

    /// Sends a body off with a velocity in m/s, as a foot does. One that also goes up leaves the ground.
    /// Ignores a velocity that is not finite.
    public mutating func kick(_ index: Int, velocity: SIMD3<Float>) {
        guard simd_length_squared(velocity).isFinite else { return }

        bodies[index].velocity = velocity
        if velocity.y > 0 {
            bodies[index].isGrounded = false
            bodies[index].spin = (SIMD3(random.next(), random.next(), random.next()) * 2 - 1) * Self.liftSpin
        }
        wake(index)
    }

    /// Advances all bodies.
    /// - Parameters:
    ///   - seconds: The fixed step. At most 1/30 s is used.
    ///   - wind: Horizontal velocity at a point (X, Z), such as ``WindField/velocity(at:)``. Return zero where nobody
    ///     looks, and the bodies there settle and sleep.
    ///   - ground: The height at a point (X, Z), or `nil` where there is a wall or no ground.
    public mutating func step(by seconds: Float, wind: (SIMD2<Float>) -> SIMD2<Float>,
                              ground: (SIMD2<Float>) -> Float?) {
        guard seconds.isFinite, seconds > 0 else { return }

        let dt = min(seconds, Self.longestStep)
        wakeResting(wind)
        for index in awake {
            var body = bodies[index]
            let flow = wind(Self.horizontal(body.position))
            body.phase += dt
            if body.isGrounded {
                slide(&body, flow: flow, dt: dt, ground: ground)
            } else {
                fly(&body, flow: flow, dt: dt, ground: ground)
            }
            bodies[index] = body
            if body.stillness > Self.patience { isAwake[index] = false }
        }
        awake.removeAll { !isAwake[$0] }
    }

    private static func horizontal(_ v: SIMD3<Float>) -> SIMD2<Float> { SIMD2(v.x, v.z) }

    private static func turn(_ body: inout WindBody, by rotation: SIMD3<Float>) {
        let angle = simd_length(rotation)
        guard angle > 1e-6 else { return }

        body.orientation = simd_normalize(simd_quatf(angle: angle, axis: rotation / angle) * body.orientation)
    }

    /// Leans the flat side toward a normal by a share of the way.
    private static func lean(_ body: inout WindBody, toward target: SIMD3<Float>, share: Float) {
        let normal = body.orientation.act(SIMD3(0, 1, 0))
        var axis = simd_cross(normal, target)
        let sine = simd_length(axis), angle = atan2(sine, simd_dot(normal, target))
        // Face down, every way up is as good as another.
        axis = sine > 1e-5 ? axis / sine : body.orientation.act(SIMD3(1, 0, 0))
        turn(&body, by: axis * (angle * share))
    }

    private mutating func wake(_ index: Int) {
        bodies[index].stillness = 0
        guard !isAwake[index] else { return }

        isAwake[index] = true
        awake.append(index)
    }

    private mutating func wakeResting(_ wind: (SIMD2<Float>) -> SIMD2<Float>) {
        shift = (shift + 1) % Self.shifts
        for index in stride(from: shift, to: bodies.count, by: Self.shifts) where !isAwake[index] {
            let body = bodies[index]
            if simd_length(wind(Self.horizontal(body.position))) > body.kind.slideSpeed * Self.stirring { wake(index) }
        }
    }

    /// A thin plate in moving air. The air holds it across the flat side and lets it slip along the edge, so it glides
    /// and swings instead of dropping.
    private mutating func fly(_ body: inout WindBody, flow: SIMD2<Float>, dt: Float,
                              ground: (SIMD2<Float>) -> Float?) {
        let speed = simd_length(flow), phase = body.phase
        let height = max(0, body.position.y - (ground(Self.horizontal(body.position)) ?? body.position.y))
        let eddy = SIMD3(sin(phase * 2.9), sin(phase * 2.1 + 1.7), sin(phase * 3.7 + 4.1))
            * Self.eddies * (speed * height / (height + Self.calmLayer))
        let past = SIMD3(flow.x, 0, flow.y) + eddy - body.velocity
        let rate = simd_length(past)
        let normal = body.orientation.act(SIMD3(0, 1, 0))

        let grip = Self.gravity / (body.kind.fallSpeed * body.kind.fallSpeed) * rate * dt
        let across = normal * simd_dot(past, normal)
        body.velocity += across * (1 - exp(-grip)) + (past - across) * (1 - exp(-grip * Self.edgeGrip))
        body.velocity.y -= Self.gravity * dt

        if rate > 1e-4 {
            let along = past / rate, tightness = rate / body.kind.radius
            body.spin += simd_cross(normal, along)
                * (simd_dot(normal, along) * Self.steering * tightness * tightness * dt)
        }
        let shake = SIMD3(random.next(), random.next(), random.next()) * 2 - 1
        body.spin += shake * (Self.tumbling * min(rate, 3) * dt.squareRoot() * 0.3)
        body.spin *= exp(-Self.spinDrag * dt)
        let turning = simd_length(body.spin)
        if turning > Self.fastestSpin { body.spin *= Self.fastestSpin / turning }
        Self.turn(&body, by: body.spin * dt)

        move(&body, dt: dt, ground: ground)
        body.position.y += body.velocity.y * dt
        guard let floor = ground(Self.horizontal(body.position)), body.position.y <= floor else { return }

        body.position.y = floor
        body.velocity = SIMD3(body.velocity.x, 0, body.velocity.z) * 0.6
        body.spin = SIMD3(0, body.spin.y * 0.3, 0)
        body.isGrounded = true
    }

    private mutating func slide(_ body: inout WindBody, flow: SIMD2<Float>, dt: Float,
                                ground: (SIMD2<Float>) -> Float?) {
        let kind = body.kind, before = simd_length(Self.horizontal(body.velocity))
        let flow = Self.gustAtGround(flow, phase: body.phase), speed = simd_length(flow)
        if speed > kind.liftSpeed, random.next() < (speed / kind.liftSpeed - 1) * Self.liftRate * dt {
            lift(&body)
            return
        }
        // An edge catches on the ground, and the body skips.
        if kind.liftSpeed.isFinite, before > Self.skipping, random.next() < before * Self.skipRate * dt {
            lift(&body)
            return
        }

        // The push grows with the square of the wind and equals the friction at the slide speed. A body that lies
        // sticks a little more.
        let hold = Self.friction * Self.gravity * (before > 0 ? 1 : Self.sticking)
        var velocity = Self.horizontal(body.velocity)
        let past = flow - velocity
        velocity += past * (1 - exp(-Self.friction * Self.gravity * simd_length(past) / (kind.slideSpeed * kind.slideSpeed) * dt))
        let slip = simd_length(velocity)
        velocity *= slip > hold * dt ? 1 - hold * dt / slip : 0
        body.velocity = SIMD3(velocity.x, 0, velocity.y)
        move(&body, dt: dt, ground: ground)

        if let floor = ground(Self.horizontal(body.position)) {
            if floor < body.position.y - Self.ledge {
                body.isGrounded = false
                return
            }
            body.position.y = floor
        }

        // The wind gets under the windward rim. The body leans away from it.
        let gale = simd_clamp((speed / kind.slideSpeed - Self.stirring) / Self.stirring, 0, 1)
        let beat = 0.5 + 0.5 * sin(body.phase * 19) * sin(body.phase * 7.3 + 1)
        let away = speed > 1e-4 ? flow / speed * (Self.trembling * gale * beat) : .zero
        let target = simd_normalize(SIMD3(away.x, 1, away.y))
        Self.lean(&body, toward: target, share: 1 - exp(-Self.settling * dt))
        let twist = (random.next() * 2 - 1) * Self.twisting * simd_length(velocity) * dt.squareRoot()
        body.spin = SIMD3(0, body.spin.y * exp(-3 * dt) + twist, 0)
        Self.turn(&body, by: body.spin * min(1, simd_length(velocity) * 2) * dt)

        let isStill = gale == 0 && velocity == .zero && body.orientation.act(SIMD3(0, 1, 0)).y > Self.level
        body.stillness = isStill ? body.stillness + dt : 0
    }

    /// The air close to the ground comes in small swirls: it slackens, freshens and turns aside. Each body meets its own.
    private static func gustAtGround(_ flow: SIMD2<Float>, phase: Float) -> SIMD2<Float> {
        let along = 1 + swirls.x * sin(phase * 2.3) * sin(phase * 0.9 + 1)
        let aside = swirls.y * sin(phase * 1.7 + 2) * sin(phase * 0.7)
        return flow * along + SIMD2(-flow.y, flow.x) * aside
    }

    private mutating func lift(_ body: inout WindBody) {
        body.isGrounded = false
        body.stillness = 0
        body.velocity.y = Self.liftStart.lowerBound
            + (Self.liftStart.upperBound - Self.liftStart.lowerBound) * random.next()
        body.spin = (SIMD3(random.next(), random.next(), random.next()) * 2 - 1) * Self.liftSpin
        // Clear of the ground, or the first step would end the flight.
        body.position.y += 0.01
    }

    /// Moves sideways. A wall or a curb stops the motion toward it and leaves the motion along it.
    private func move(_ body: inout WindBody, dt: Float, ground: (SIMD2<Float>) -> Float?) {
        let start = Self.horizontal(body.position)
        let way = Self.horizontal(body.velocity) * dt
        let limit = body.position.y + Self.ledge, radius = body.kind.radius
        func isOpen(_ point: SIMD2<Float>) -> Bool { ground(point).map { $0 <= limit } ?? false }
        func isFree(_ step: SIMD2<Float>) -> Bool {
            let end = start + step
            return isOpen(end) && (step.x == 0 || isOpen(end + SIMD2(step.x > 0 ? radius : -radius, 0)))
                && (step.y == 0 || isOpen(end + SIMD2(0, step.y > 0 ? radius : -radius)))
        }

        if isFree(way) {
            body.position += SIMD3(way.x, 0, way.y)
        } else if isFree(SIMD2(way.x, 0)) {
            body.position.x += way.x
            body.velocity.z = 0
        } else if isFree(SIMD2(0, way.y)) {
            body.position.z += way.y
            body.velocity.x = 0
        } else {
            body.velocity = SIMD3(0, body.velocity.y, 0)
        }
    }
}

/// SplitMix64, from 0 to 1.
struct WindRandom: Sendable {
    var state: UInt64

    mutating func next() -> Float {
        state &+= 0x9e37_79b9_7f4a_7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return Float((z ^ (z >> 31)) >> 40) / Float(1 << 24)
    }
}
