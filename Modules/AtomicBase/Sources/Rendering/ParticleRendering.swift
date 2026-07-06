import Foundation
import simd

/// Compositing policy for a particle/billboard batch.
public enum ParticleBlendMode: Int, Sendable, Equatable {
    /// Standard source-alpha over compositing (smoke, decals, soft sprites).
    case alpha
    /// Additive light/glow compositing (fire, sparks, engine glow, laser bolts).
    case additive
}

/// Built-in fill shape for an untextured particle billboard.
public enum ParticleBillboardShape: Int, Sendable, Equatable {
    /// A flat textured/colored quad. Use this for sprite-sheet frames and decals.
    case texturedQuad
    /// A soft-edged circular falloff. Use this for cheap untextured glows/sparks.
    case softCircle
    /// A plain flat-colored square with no texture bind and no per-fragment falloff — the cheapest
    /// shape. Use it for the thousands of tiny, 1-texel-style particles a bursty effect spawns
    /// (dust, blood, explosion ramps): every instance is a solid tinted quad, so the pass skips the
    /// texture binding entirely and the fragment shader does no sampling or `smoothstep`.
    ///
    /// A batch using this shape ignores ``ParticleBatchSnapshot/texture`` and
    /// ``ParticleBatchSnapshot/spriteSheet`` (untextured by definition). Visually equal to a
    /// ``texturedQuad`` batch with no texture, but it is the placeholder-free fast path.
    case square
}

/// A regular grid of animation frames packed into one texture.
///
/// Frames are indexed left-to-right, top-to-bottom (`frame = row * columns + column`). A
/// ``ParticleInstance/spriteFrame`` selects which cell a billboard samples, so flipbook animation is
/// just a changing frame index over time — no per-frame texture swap.
public struct ParticleSpriteSheet: Sendable, Equatable {
    /// Number of frame columns in the atlas (at least 1).
    public var columns: Int
    /// Number of frame rows in the atlas (at least 1).
    public var rows: Int

    /// Total number of frames in the sheet.
    public var frameCount: Int { columns * rows }

    /// Creates a sprite sheet description.
    public init(columns: Int, rows: Int) {
        self.columns = max(1, columns)
        self.rows = max(1, rows)
    }
}

/// One camera-facing billboard instance in a ``ParticleBatchSnapshot``.
///
/// This is the value the renderer draws. It is intentionally backend-agnostic: a CPU simulation today
/// and a GPU simulation later both produce the same instance, so the rendering contract does not
/// change when the simulation backend changes.
public struct ParticleInstance: Sendable, Equatable {
    /// World-space center of the billboard.
    public var worldPosition: Vector3
    /// Billboard edge length in world units.
    public var size: Float
    /// Linear RGB tint multiplied into the sampled texture (or the flat color when untextured).
    public var color: Vector3
    /// Opacity in `[0, 1]`.
    public var alpha: Float
    /// Rotation about the view axis, in radians.
    public var rotationRadians: Float
    /// Sprite-sheet frame index (ignored when the batch has no sprite sheet).
    public var spriteFrame: Int

    /// Creates a particle billboard instance.
    public init(
        worldPosition: Vector3,
        size: Float,
        color: Vector3 = Vector3(1, 1, 1),
        alpha: Float = 1,
        rotationRadians: Float = 0,
        spriteFrame: Int = 0
    ) {
        self.worldPosition = worldPosition
        self.size = max(0, size)
        self.color = color
        self.alpha = max(0, min(alpha, 1))
        self.rotationRadians = rotationRadians
        self.spriteFrame = max(0, spriteFrame)
    }
}

/// A renderer-ready, `Sendable` batch of camera-facing billboards sharing one texture and render
/// state.
///
/// Particle sources (``BillboardComponent``, ``ParticleEmitterComponent``) capture their current
/// state into this value on the main actor; the renderer then draws it — potentially on a render
/// worker — without touching any live scene object. Billboards are world-sized (unlike the
/// screen-sized editor overlay ``RendererOverlayBillboardBatch``), so they shrink with distance like
/// real geometry and are drawn in the transparent stage, depth-tested against the scene but not
/// writing depth.
public struct ParticleBatchSnapshot: Sendable, Equatable {
    /// Billboard instances to draw.
    public var instances: [ParticleInstance]
    /// Optional texture sampled by every instance; `nil` draws a flat-colored ``shape``.
    public var texture: TextureReference?
    /// Sprite-sheet layout for `texture`; `nil` samples the whole texture per instance.
    public var spriteSheet: ParticleSpriteSheet?
    /// Compositing policy for the batch.
    public var blendMode: ParticleBlendMode
    /// Built-in fill shape used when `texture` is `nil`.
    public var shape: ParticleBillboardShape
    /// Whether instances test against scene depth (`true`) or always draw over the scene (`false`).
    /// Particles never write depth regardless of this flag.
    public var isDepthTested: Bool

    /// Creates a particle batch snapshot.
    public init(
        instances: [ParticleInstance],
        texture: TextureReference? = nil,
        spriteSheet: ParticleSpriteSheet? = nil,
        blendMode: ParticleBlendMode = .alpha,
        shape: ParticleBillboardShape = .texturedQuad,
        isDepthTested: Bool = true
    ) {
        self.instances = instances
        self.texture = texture
        self.spriteSheet = spriteSheet
        self.blendMode = blendMode
        self.shape = shape
        self.isDepthTested = isDepthTested
    }
}

/// A scene component that contributes camera-facing billboards to the renderer's particle layer.
///
/// Both ``BillboardComponent`` (a single sprite) and ``ParticleEmitterComponent`` (a simulated
/// system) conform to this, so the collector can capture either uniformly. Implementations capture
/// their current state into a `Sendable` ``ParticleBatchSnapshot`` on the main actor; the value is
/// what crosses to the render worker.
@MainActor
public protocol ParticleSource: Component {
    /// Captures the source's current billboards for one frame, or `nil` when it has nothing to draw.
    ///
    /// Called once per collected frame on the main actor. The returned batch must be a pure value: it
    /// must not retain live ``Node``, ``Mesh``, or other scene objects.
    func captureParticleBatch() -> ParticleBatchSnapshot?
}
