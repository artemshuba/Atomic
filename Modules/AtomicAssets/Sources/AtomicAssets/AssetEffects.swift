import Foundation

/// A runtime particle emitter. Generation describes settings once; the engine owns animation time.
/// Transforms position its origin; particle size, direction and acceleration remain world-space.
public struct ParticleEmitter: Asset {
    public var settings: AssetParticleSettings

    public init(rate: Float = 24, lifetime: Float = 1, seed: Int = 0) {
        settings = AssetParticleSettings()
        settings.rate = rate; settings.lifetime = lifetime
        settings.seed = UInt64(bitPattern: Int64(seed))
    }

    public var body: AssetGroup {
        do {
            try settings.validate()
            return AssetGroup(nodes: [AssetNode(particles: settings)])
        } catch { return .failure("Invalid particle settings or sprite sheet") }
    }

    public func motion(speed: Float, spread: Float = 0.2, acceleration: [Float] = [0, 0, 0]) -> Self {
        setting { $0.speed = speed; $0.spread = spread; $0.acceleration = acceleration }
    }
    public func size(from start: Float, to end: Float) -> Self {
        setting { $0.startSize = start; $0.endSize = end }
    }
    public func opacity(from start: Float, to end: Float = 0) -> Self {
        setting { $0.startAlpha = start; $0.endAlpha = end }
    }
    /// Multiplies the texture by a linear RGB tint; no texture draws a tinted soft circle.
    public func tint(red: Float, green: Float, blue: Float) -> Self {
        setting { $0.color = [red, green, blue] }
    }
    public func spriteSheet(_ sprite: AssetSpriteSheet) -> Self { setting { $0.sprite = sprite } }
    public func additive() -> Self { setting { $0.additive = true } }
    public func rotation(variation: Float, speed: Float = 0) -> Self {
        setting { $0.rotationVariation = variation; $0.angularVelocity = speed }
    }
    /// Simulates up to three seconds at 60 Hz on first update, after the subtree is placed.
    public func prewarmed(seconds: Float) -> Self { setting { $0.prewarm = seconds } }
    private func setting(_ edit: (inout AssetParticleSettings) -> Void) -> Self {
        var result = self; edit(&result.settings); return result
    }
}

/// A point light using native scene color and intensity conventions.
public struct PointLight: Asset {
    public var color: [Float]
    public var intensity: Float
    public var range: Float
    private var animation: AssetLightAnimation?

    public init(red: Float = 1, green: Float = 1, blue: Float = 1, intensity: Float = 1, range: Float = 4) {
        color = [red, green, blue]; self.intensity = intensity; self.range = range
    }
    /// Smooth deterministic intensity modulation around the authored intensity, with no random frame state.
    public func flicker(amount: Float = 0.2, speed: Float = 8, seed: Int = 0) -> Self {
        var result = self
        result.animation = AssetLightAnimation(amount: amount, speed: speed, phase: Float(seed % 10000))
        return result
    }
    public var body: AssetGroup {
        guard color.count == 3, color.allSatisfy({ $0.isFinite && $0 >= 0 }),
              intensity.isFinite, intensity >= 0, range.isFinite, range > 0,
              animation?.isValid != false else { return .failure("Invalid point light settings") }
        return AssetGroup(nodes: [AssetNode(light: AssetPointLight(color: color, intensity: intensity, range: range),
                                           lightAnimation: animation)])
    }
}

/// Native point-light payload. The light does not cast shadows by default.
public struct AssetPointLight: Codable, Sendable, Equatable {
    public var type = "point"
    public var color: [Float]
    public var intensity: Float
    public var range: Float
}

/// Fractional modulation in 0...1, speed in 0...100 radians/second, and deterministic phase.
public struct AssetLightAnimation: Codable, Sendable, Equatable {
    public var amount: Float
    public var speed: Float
    public var phase: Float
    var isValid: Bool { amount.isFinite && (0...1).contains(amount) && speed.isFinite && (0...100).contains(speed) && phase.isFinite }
}
