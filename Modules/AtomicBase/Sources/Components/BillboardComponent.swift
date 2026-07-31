import Foundation
import simd

/// Renders a single camera-facing sprite at the owning node's world position.
///
/// A billboard always turns to face the camera, so it stays readable from any angle — ideal for
/// sprite-based enemies/items (e.g. a classic sprite-shooter demo), markers, and one-off effects. With a
/// ``ParticleSpriteSheet`` and ``framesPerSecond`` greater than zero it plays a flipbook animation by
/// advancing ``spriteFrame`` over time; otherwise it shows ``spriteFrame`` statically.
///
/// For many short-lived simulated billboards (fire, sparks, smoke), use ``ParticleEmitterComponent``
/// instead. Both feed the same renderer particle layer.
@MainActor
public final class BillboardComponent: Component, ParticleSource {
    /// The node this component is attached to.
    public weak var node: Node?

    /// Texture sampled by the sprite; `nil` draws a flat-colored ``shape``.
    public var texture: TextureReference?
    /// Sprite-sheet layout for `texture`; `nil` samples the whole texture.
    public var spriteSheet: ParticleSpriteSheet?
    /// Billboard edge length in world units.
    public var size: Float
    /// Linear RGB tint multiplied into the sampled texture.
    public var color: Vector3
    /// Opacity in `[0, 1]`.
    public var alpha: Float
    /// Rotation about the view axis, in radians.
    public var rotationRadians: Float
    /// Compositing policy.
    public var blendMode: ParticleBlendMode
    /// Built-in fill shape used when `texture` is `nil`.
    public var shape: ParticleBillboardShape
    /// Whether the sprite tests against scene depth (`true`) or always draws over the scene (`false`).
    public var isDepthTested: Bool
    /// Whether the sprite is currently drawn.
    public var isVisible: Bool

    /// Current sprite-sheet frame index, advanced by flipbook playback when ``framesPerSecond`` > 0.
    public var spriteFrame: Int
    /// Flipbook playback rate in frames per second; `0` disables animation (static ``spriteFrame``).
    public var framesPerSecond: Float
    /// Whether flipbook playback loops back to frame 0 after the last frame.
    public var loops: Bool

    private var frameAccumulator: Float = 0

    /// Creates a billboard sprite component.
    public init(
        texture: TextureReference? = nil,
        spriteSheet: ParticleSpriteSheet? = nil,
        size: Float = 1,
        color: Vector3 = Vector3(1, 1, 1),
        alpha: Float = 1,
        rotationRadians: Float = 0,
        blendMode: ParticleBlendMode = .alpha,
        shape: ParticleBillboardShape = .texturedQuad,
        isDepthTested: Bool = true,
        spriteFrame: Int = 0,
        framesPerSecond: Float = 0,
        loops: Bool = true
    ) {
        self.texture = texture
        self.spriteSheet = spriteSheet
        self.size = max(0, size)
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.rotationRadians = rotationRadians
        self.blendMode = blendMode
        self.shape = shape
        self.isDepthTested = isDepthTested
        self.isVisible = true
        self.spriteFrame = max(0, spriteFrame)
        self.framesPerSecond = max(0, framesPerSecond)
        self.loops = loops
    }

    /// Advances flipbook playback when a sprite sheet and a positive frame rate are set.
    public func update(deltaTime: Float) {
        guard framesPerSecond > 0,
              let spriteSheet,
              spriteSheet.frameCount > 1,
              deltaTime > 0 else {
            return
        }
        frameAccumulator += deltaTime * framesPerSecond
        guard frameAccumulator >= 1 else { return }
        let advanced = Int(frameAccumulator)
        frameAccumulator -= Float(advanced)
        let next = spriteFrame + advanced
        if loops {
            spriteFrame = next % spriteSheet.frameCount
        } else {
            spriteFrame = min(next, spriteSheet.frameCount - 1)
        }
    }

    /// Captures the sprite as a one-instance particle batch at the node's current world position.
    public func captureParticleBatch() -> ParticleBatchSnapshot? {
        guard isVisible, alpha > 0, size > 0, let node else { return nil }
        let instance = ParticleInstance(
            worldPosition: node.worldPosition,
            size: size,
            color: color,
            alpha: alpha,
            rotationRadians: rotationRadians,
            spriteFrame: spriteFrame
        )
        return ParticleBatchSnapshot(
            instances: [instance],
            texture: texture,
            spriteSheet: spriteSheet,
            blendMode: blendMode,
            shape: shape,
            isDepthTested: isDepthTested
        )
    }
}
