// atomic-feature: geometry.particles

import Foundation
import simd

/// Emits and simulates short-lived camera-facing particles (fire, sparks, smoke, engine trails,
/// explosions, weapon impacts).
///
/// The emitter owns a CPU simulation: ``update(deltaTime:)`` spawns particles at ``emissionRate``,
/// integrates their motion under ``acceleration``, ages them out at ``lifetime``, and
/// ``captureParticleBatch()`` hands the live particles to the renderer's particle layer. Per-particle
/// size, color, and alpha interpolate from their start to their end value over each particle's life.
///
/// The simulation backend is an implementation detail: this first version runs on the CPU, but the
/// public surface only describes *what* to emit, so a future GPU simulation can replace the backend
/// without changing this API. Simulation is deterministic for a given ``seed``, so effects are
/// reproducible and testable.
///
/// Particles are simulated in world space — they keep their world position as the emitter moves, which
/// is what trails and bursts want. For a single static sprite, use ``BillboardComponent`` instead.
@MainActor
public final class ParticleEmitterComponent: Component, ParticleSource {
    /// The node this component is attached to; particles spawn at its world position.
    public weak var node: Node?

    /// Authored configuration retained for native scene/recipe save; nil for manually configured emitters.
    public internal(set) var assetSource: SceneParticleEmitterAsset?
    /// Freezes simulation, including pending warmup, while still rendering current particles.
    public var isSimulationPaused = false
    internal var pendingPrewarmSteps = 0

    // MARK: Emission

    /// Whether the emitter spawns new particles. Existing particles keep simulating when `false`.
    public var isEmitting: Bool
    /// Continuous spawn rate in particles per second.
    public var emissionRate: Float
    /// Hard cap on live particles; spawns are skipped while at the cap.
    public var maxParticles: Int
    /// Seed for the deterministic spawn RNG.
    public var seed: UInt64

    // MARK: Per-particle lifetime & motion

    /// Particle lifetime in seconds.
    public var lifetime: Float
    /// Fractional random reduction of ``lifetime`` per particle, in `[0, 1]`.
    public var lifetimeVariation: Float
    /// World-space axis the emission cone points along.
    public var emissionDirection: Vector3
    /// Cone half-angle in radians around ``emissionDirection``: `0` is a focused beam, `.pi` is a full
    /// sphere.
    public var emissionSpread: Float
    /// Initial speed along the sampled emission direction.
    public var initialSpeed: Float
    /// Fractional random reduction of ``initialSpeed`` per particle, in `[0, 1]`.
    public var speedVariation: Float
    /// Constant world-space acceleration applied every step (e.g. gravity or buoyancy).
    public var acceleration: Vector3

    // MARK: Per-particle appearance over life

    /// Billboard edge length in world units at birth.
    public var startSize: Float
    /// Billboard edge length in world units at death.
    public var endSize: Float
    /// Linear RGB tint at birth.
    public var startColor: Vector3
    /// Linear RGB tint at death.
    public var endColor: Vector3
    /// Opacity at birth, in `[0, 1]`.
    public var startAlpha: Float
    /// Opacity at death, in `[0, 1]`.
    public var endAlpha: Float
    /// Maximum random initial rotation per particle, in radians (`±` this value).
    public var rotationVariation: Float
    /// Constant rotation rate about the view axis, in radians per second.
    public var angularVelocity: Float

    // MARK: Rendering

    /// Texture sampled by every particle; `nil` draws the flat-colored ``shape``.
    public var texture: TextureReference?
    /// Sprite-sheet layout for `texture`.
    public var spriteSheet: ParticleSpriteSheet?
    /// When `true` and a sprite sheet is set, each particle plays the whole sheet across its lifetime.
    public var animatesSpriteOverLifetime: Bool
    /// Compositing policy. Glow effects usually want ``ParticleBlendMode/additive``.
    public var blendMode: ParticleBlendMode
    /// Built-in fill shape used when `texture` is `nil`.
    public var shape: ParticleBillboardShape
    /// Whether particles test against scene depth. Particles never write depth.
    public var isDepthTested: Bool

    private struct LiveParticle {
        var position: Vector3
        var velocity: Vector3
        var age: Float
        var lifetime: Float
        var rotation: Float
    }

    private var particles: [LiveParticle] = []
    private var emissionAccumulator: Float = 0
    private var rng: SplitMix64

    /// Creates a particle emitter. All parameters have effect-neutral defaults; set the few that
    /// shape the look you want.
    public init(
        isEmitting: Bool = true,
        emissionRate: Float = 20,
        maxParticles: Int = 256,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        lifetime: Float = 1,
        lifetimeVariation: Float = 0,
        emissionDirection: Vector3 = Vector3(0, 1, 0),
        emissionSpread: Float = 0,
        initialSpeed: Float = 1,
        speedVariation: Float = 0,
        acceleration: Vector3 = .zero,
        startSize: Float = 1,
        endSize: Float = 1,
        startColor: Vector3 = Vector3(1, 1, 1),
        endColor: Vector3 = Vector3(1, 1, 1),
        startAlpha: Float = 1,
        endAlpha: Float = 0,
        rotationVariation: Float = 0,
        angularVelocity: Float = 0,
        texture: TextureReference? = nil,
        spriteSheet: ParticleSpriteSheet? = nil,
        animatesSpriteOverLifetime: Bool = false,
        blendMode: ParticleBlendMode = .alpha,
        shape: ParticleBillboardShape = .softCircle,
        isDepthTested: Bool = true
    ) {
        self.isEmitting = isEmitting
        self.emissionRate = max(0, emissionRate)
        self.maxParticles = max(0, maxParticles)
        self.seed = seed
        self.lifetime = max(0.0001, lifetime)
        self.lifetimeVariation = max(0, min(lifetimeVariation, 1))
        self.emissionDirection = emissionDirection
        self.emissionSpread = max(0, min(emissionSpread, .pi))
        self.initialSpeed = initialSpeed
        self.speedVariation = max(0, min(speedVariation, 1))
        self.acceleration = acceleration
        self.startSize = max(0, startSize)
        self.endSize = max(0, endSize)
        self.startColor = startColor
        self.endColor = endColor
        self.startAlpha = max(0, min(startAlpha, 1))
        self.endAlpha = max(0, min(endAlpha, 1))
        self.rotationVariation = rotationVariation
        self.angularVelocity = angularVelocity
        self.texture = texture
        self.spriteSheet = spriteSheet
        self.animatesSpriteOverLifetime = animatesSpriteOverLifetime
        self.blendMode = blendMode
        self.shape = shape
        self.isDepthTested = isDepthTested
        self.rng = SplitMix64(seed: seed)
    }

    /// Number of particles currently alive.
    public var liveParticleCount: Int { particles.count }

    /// Advances the simulation: ages and integrates existing particles, then spawns new ones at
    /// ``emissionRate`` while ``isEmitting``.
    public func update(deltaTime: Float) {
        guard !isSimulationPaused, deltaTime.isFinite, deltaTime > 0 else { return }
        if pendingPrewarmSteps > 0, node != nil {
            let steps = pendingPrewarmSteps
            pendingPrewarmSteps = 0
            for _ in 0..<steps { advance(deltaTime: 1 / 60) }
        }
        advance(deltaTime: deltaTime)
    }

    private func advance(deltaTime: Float) {
        integrate(deltaTime: deltaTime)

        guard isEmitting, emissionRate > 0, let origin = node?.worldPosition else { return }
        emissionAccumulator += deltaTime * emissionRate
        var spawnCount = Int(emissionAccumulator)
        emissionAccumulator -= Float(spawnCount)
        while spawnCount > 0, particles.count < maxParticles {
            particles.append(makeParticle(at: origin))
            spawnCount -= 1
        }
    }

    /// Spawns `count` particles immediately at the node's world position — for one-shot effects like
    /// explosions and impacts. No-op while detached from a node.
    public func emitBurst(_ count: Int) {
        guard count > 0, let origin = node?.worldPosition else { return }
        for _ in 0..<min(count, max(0, maxParticles - particles.count)) {
            particles.append(makeParticle(at: origin))
        }
    }

    /// Removes all live particles and resets the deterministic RNG.
    public func reset() {
        particles.removeAll(keepingCapacity: true)
        emissionAccumulator = 0
        rng = SplitMix64(seed: seed)
    }

    /// Captures the live particles as a renderer batch, interpolating size/color/alpha over each
    /// particle's normalized age.
    public func captureParticleBatch() -> ParticleBatchSnapshot? {
        guard !particles.isEmpty else { return nil }
        let frameCount = spriteSheet?.frameCount ?? 1
        let instances: [ParticleInstance] = particles.map { particle in
            let t = max(0, min(particle.age / particle.lifetime, 1))
            let spriteFrame: Int
            if animatesSpriteOverLifetime, frameCount > 1 {
                spriteFrame = min(Int(t * Float(frameCount)), frameCount - 1)
            } else {
                spriteFrame = 0
            }
            return ParticleInstance(
                worldPosition: particle.position,
                size: lerp(startSize, endSize, t),
                color: lerp(startColor, endColor, t),
                alpha: lerp(startAlpha, endAlpha, t),
                rotationRadians: particle.rotation,
                spriteFrame: spriteFrame
            )
        }
        return ParticleBatchSnapshot(
            instances: instances,
            texture: texture,
            spriteSheet: spriteSheet,
            blendMode: blendMode,
            shape: shape,
            isDepthTested: isDepthTested
        )
    }

    private func integrate(deltaTime: Float) {
        var index = particles.count - 1
        while index >= 0 {
            particles[index].age += deltaTime
            if particles[index].age >= particles[index].lifetime {
                particles.remove(at: index)
            } else {
                particles[index].velocity = particles[index].velocity + acceleration * deltaTime
                particles[index].position = particles[index].position + particles[index].velocity * deltaTime
                particles[index].rotation += angularVelocity * deltaTime
            }
            index -= 1
        }
    }

    private func makeParticle(at origin: Vector3) -> LiveParticle {
        let life = lifetime * (1 - lifetimeVariation * rng.nextUnitFloat())
        let speed = initialSpeed * (1 - speedVariation * rng.nextUnitFloat())
        let direction = sampleConeDirection(axis: normalizedEmissionDirection(), halfAngle: emissionSpread)
        let rotation = rotationVariation * (rng.nextUnitFloat() * 2 - 1)
        return LiveParticle(
            position: origin,
            velocity: direction * speed,
            age: 0,
            lifetime: max(0.0001, life),
            rotation: rotation
        )
    }

    private func normalizedEmissionDirection() -> Vector3 {
        emissionDirection.length() > 0.0001 ? emissionDirection.normalized() : Vector3(0, 1, 0)
    }

    /// Samples a direction within a cone of half-angle `halfAngle` about `axis`.
    private func sampleConeDirection(axis: Vector3, halfAngle: Float) -> Vector3 {
        guard halfAngle > 0 else { return axis }
        let cosLimit = cos(halfAngle)
        let cosTheta = cosLimit + (1 - cosLimit) * rng.nextUnitFloat()
        let sinTheta = (max(0, 1 - cosTheta * cosTheta)).squareRoot()
        let phi = 2 * Float.pi * rng.nextUnitFloat()

        let up = abs(axis.y) < 0.999 ? Vector3(0, 1, 0) : Vector3(1, 0, 0)
        let tangent = Vector3.cross(up, axis).normalized()
        let bitangent = Vector3.cross(axis, tangent)
        return (tangent * (sinTheta * cos(phi)) + bitangent * (sinTheta * sin(phi)) + axis * cosTheta).normalized()
    }

    private func lerp(_ a: Float, _ b: Float, _ t: Float) -> Float {
        a + (b - a) * t
    }

    private func lerp(_ a: Vector3, _ b: Vector3, _ t: Float) -> Vector3 {
        a + (b - a) * t
    }
}

/// Small, fast, seedable PRNG (SplitMix64) used so particle effects are deterministic and testable.
private struct SplitMix64 {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    /// A uniform float in `[0, 1)`.
    mutating func nextUnitFloat() -> Float {
        Float(next() >> 40) * (1.0 / Float(1 << 24))
    }
}
