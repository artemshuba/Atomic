import Foundation

/// Portable particle configuration. Distances and motion are world-space; colors are linear RGB.
public struct SceneParticleEmitterAsset: Codable, Sendable, Equatable {
    /// Particles per second, in 0...4096.
    public var rate: Float = 24
    /// Maximum live particles, in 1...4096.
    public var capacity: Int = 256
    /// Deterministic simulation seed.
    public var seed: UInt64 = 0
    /// Maximum lifetime in seconds, in 0.01...30.
    public var lifetime: Float = 1
    /// Fractional lifetime reduction in 0...1.
    public var lifetimeVariation: Float = 0.25
    /// World-space emission axis, three finite components.
    public var direction: [Float] = [0, 1, 0]
    /// Emission cone half-angle in radians, in 0...pi.
    public var spread: Float = 0.2
    /// Initial speed in metres per second, in 0...100.
    public var speed: Float = 0.5
    /// Fractional speed reduction in 0...1.
    public var speedVariation: Float = 0.25
    /// World-space acceleration, three components in -100...100.
    public var acceleration: [Float] = [0, 0, 0]
    /// Billboard edge length at birth in metres, in 0...100.
    public var startSize: Float = 0.4
    /// Billboard edge length at death in metres, in 0...100.
    public var endSize: Float = 0.05
    /// Linear RGB multiplier, three components in 0...100.
    public var color: [Float] = [1, 1, 1]
    /// Opacity at birth in 0...1.
    public var startAlpha: Float = 1
    /// Opacity at death in 0...1.
    public var endAlpha: Float = 0
    /// Random initial rotation extent in radians, in 0...pi.
    public var rotationVariation: Float = 0
    /// Rotation speed in radians per second, in -100...100.
    public var angularVelocity: Float = 0
    /// Whether to use additive blending instead of alpha compositing.
    public var additive: Bool = false
    /// Fixed-step warmup in seconds, in 0...3, on first attached update.
    public var prewarm: Float = 1
    /// Optional embedded sprite sheet; otherwise draws a soft circle.
    public var sprite: SceneParticleSpriteAsset? = nil
    /// Creates the default emitter configuration.
    public init() {}

    /// Rejects non-finite, malformed or excessively large settings before allocation or simulation.
    public func validate() throws {
        func bounded(_ x: Float, _ range: ClosedRange<Float>) -> Bool { x.isFinite && range.contains(x) }
        func vector(_ v: [Float], _ range: ClosedRange<Float>) -> Bool { v.count == 3 && v.allSatisfy { bounded($0, range) } }
        guard bounded(rate, 0...4096), (1...4096).contains(capacity), bounded(lifetime, 0.01...30),
              bounded(lifetimeVariation, 0...1), vector(direction, -100...100),
              direction.contains(where: { $0 != 0 }), bounded(spread, 0...Float.pi),
              bounded(speed, 0...100), bounded(speedVariation, 0...1), vector(acceleration, -100...100),
              bounded(startSize, 0...100), bounded(endSize, 0...100), vector(color, 0...100),
              bounded(startAlpha, 0...1), bounded(endAlpha, 0...1), bounded(rotationVariation, 0...Float.pi),
              bounded(angularVelocity, -100...100), bounded(prewarm, 0...3) else {
            throw EffectAssetError.invalid
        }
        try sprite?.validate()
    }
}

/// Tightly packed, straight-alpha RGBA8 sRGB pixels. Frames run left to right, then top to bottom.
/// Base64 encoding keeps exported recipes independent of external resource paths.
public struct SceneParticleSpriteAsset: Codable, Sendable, Equatable {
    /// Atlas width in pixels, at most 512.
    public var width: Int
    /// Atlas height in pixels, at most 512.
    public var height: Int
    /// Equal-width frame columns.
    public var columns: Int
    /// Equal-height frame rows.
    public var rows: Int
    /// Exactly width × height × 4 bytes, with straight alpha.
    public var pixels: Data

    /// Creates an embedded atlas; validation happens before recipe assembly.
    public init(width: Int, height: Int, columns: Int = 1, rows: Int = 1, pixels: Data) {
        self.width = width; self.height = height; self.columns = columns; self.rows = rows; self.pixels = pixels
    }

    /// Rejects invalid dimensions, frame divisions or storage without overflowing dimension arithmetic.
    public func validate() throws {
        guard (1...512).contains(width), (1...512).contains(height),
              (1...width).contains(columns), (1...height).contains(rows),
              width % columns == 0, height % rows == 0,
              pixels.count == width * height * 4 else { throw EffectAssetError.invalid }
    }
}

enum EffectAssetError: Error { case invalid }

public extension SceneParticleEmitterAsset {
    /// Materializes a configured emitter and its immutable texture. Call once per asset instance,
    /// never per frame. Warmup is deferred until the first update after placement.
    @MainActor
    func makeEmitter() throws -> ParticleEmitterComponent {
        try validate()
        func vector(_ v: [Float]) -> Vector3 { Vector3(v[0], v[1], v[2]) }
        let texture = sprite.map {
            TextureReference.generated(TextureAsset(width: $0.width, height: $0.height, bytes: Array($0.pixels)))
        }
        let emitter = ParticleEmitterComponent(
            emissionRate: rate, maxParticles: capacity, seed: seed,
            lifetime: lifetime, lifetimeVariation: lifetimeVariation,
            emissionDirection: vector(direction), emissionSpread: spread,
            initialSpeed: speed, speedVariation: speedVariation, acceleration: vector(acceleration),
            startSize: startSize, endSize: endSize, startColor: vector(color), endColor: vector(color),
            startAlpha: startAlpha, endAlpha: endAlpha, rotationVariation: rotationVariation,
            angularVelocity: angularVelocity, texture: texture,
            spriteSheet: sprite.map { ParticleSpriteSheet(columns: $0.columns, rows: $0.rows) },
            animatesSpriteOverLifetime: sprite != nil,
            blendMode: additive ? .additive : .alpha, shape: sprite == nil ? .softCircle : .texturedQuad
        )
        emitter.assetSource = self
        emitter.pendingPrewarmSteps = Int((prewarm * 60).rounded())
        return emitter
    }
}

public extension Node {
    /// Whether this subtree contains animated asset particles or light modulation.
    /// Traverses the subtree; query after replacement, not on every frame.
    var hasAssetEffects: Bool {
        getComponent(ParticleEmitterComponent.self) != nil || getComponent(LightIntensityAnimationComponent.self) != nil
            || children.contains { $0.hasAssetEffects }
    }

    /// Freezes or resumes effects in this subtree without stopping camera updates.
    func setAssetEffectsPaused(_ paused: Bool) {
        getComponent(ParticleEmitterComponent.self)?.isSimulationPaused = paused
        getComponent(LightIntensityAnimationComponent.self)?.isPaused = paused
        children.forEach { $0.setAssetEffectsPaused(paused) }
    }
}
