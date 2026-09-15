import Foundation

/// Smooth deterministic fractional light modulation. Frequencies use radians per second.
public struct SceneLightAnimationAsset: Codable, Sendable, Equatable {
    /// Maximum fractional departure from the light's authored intensity, in 0...1.
    public var amount: Float
    /// Fundamental angular frequency, in 0...100.
    public var speed: Float
    /// Seeded phase offset in radians.
    public var phase: Float

    /// Creates a modulation descriptor. Call `validate()` before attaching programmatic settings.
    public init(amount: Float = 0.2, speed: Float = 8, phase: Float = 0) {
        self.amount = amount; self.speed = speed; self.phase = phase
    }
    /// Rejects invalid settings without changing the target light.
    public func validate() throws {
        guard amount.isFinite, (0...1).contains(amount), speed.isFinite, (0...100).contains(speed), phase.isFinite else {
            throw EffectAssetError.invalid
        }
    }
}

/// Modulates an attached light about a fixed authored intensity, never compounding previous values.
/// The owning scene advances time; detaching releases the light through a weak reference.
@MainActor
public final class LightIntensityAnimationComponent: Component {
    public weak var node: Node?
    /// Original configuration retained for scene/recipe serialization.
    public let source: SceneLightAnimationAsset
    /// Authored intensity restored by serializers, independent of the current animation phase.
    public let baseIntensity: Float
    /// Freezes time while camera navigation can continue.
    public var isPaused = false
    private var time: Double = 0
    private weak var light: LightComponent?

    /// Attaches to an existing light; rejects malformed modulation before changing the light.
    public init(light: LightComponent, source: SceneLightAnimationAsset) throws {
        try source.validate()
        self.light = light; self.source = source; self.baseIntensity = light.intensity
    }
    public func update(deltaTime: Float) {
        guard !isPaused, deltaTime.isFinite, deltaTime > 0 else { return }
        time += Double(deltaTime)
        let t = time * Double(source.speed)
        let phase = Double(source.phase)
        let wave = 0.6 * sin(t + phase) + 0.28 * sin(t * 1.73 + phase * 0.7) + 0.12 * sin(t * 3.13 + phase * 1.3)
        light?.intensity = baseIntensity * (1 + source.amount * Float(wave))
    }
}
