import Foundation

/// A fixed set of texture frames with a mutable *selection*, resolved when the texture is resolved
/// rather than when a render snapshot is captured.
///
/// This is the supported way to animate a material's texture. Reassigning
/// ``TextureMaterial/diffuseTexture`` each frame changes material identity: the renderer reads it as the
/// content having been replaced, which resets temporal history and repacks caches. Putting the frame
/// index on the material instead does not work either — the scene-collect cache keys on scene
/// *revisions*, and a material property write bumps none of them, so on a static scene the renderer
/// would keep presenting the frame it captured (the path tracer re-derives its snapshot from live
/// materials, the raster path reuses cached per-item stores, so the two would silently disagree).
///
/// Resolving *below* the snapshot is what makes cycling cheap and consistent, exactly as
/// ``DynamicTextureAsset`` does for changing pixels:
///
/// - ``TextureReference`` identity is stable across frame changes (it keys on ``id`` and the frame
///   count), so advancing a frame is not a material reassignment, bumps no node content revision, and
///   rebuilds no render index;
/// - the *content* key does carry the frame index, so the path tracer's material bindings and the
///   temporal-accumulation key advance with the animation;
/// - every frame stays resident — the raster texture cache holds one `MTLTexture` per frame reference and
///   the path-tracer atlas packs them all — so selecting a frame is a binding/slot change, never a
///   texture upload.
///
/// The frame set is immutable; only the selection changes. Frames may be file-backed, generated, or
/// dynamic references, and they do not have to share a size.
///
/// ```swift
/// let flame = AnimatedTextureAsset(frames: flameFrames, framesPerSecond: 5)!
/// material.diffuseTexture = .animated(flame)
/// // Each tick — no material reassignment, no revision bump:
/// flame.setPhase(seconds: elapsed)
/// ```
///
/// - Note: The clock is host-owned, matching ``MaterialAnimationTimeSource/manual``. The renderer does
///   not advance the selection: a renderer-driven clock would make every path-traced frame a fresh
///   accumulation, the same reason renderer-clocked portal backdrops resolve at phase 0.
public final class AnimatedTextureAsset: @unchecked Sendable {
    /// Stable identity. Renderer caches key texture *identity* on this, so it must not change while the
    /// asset is in use.
    public let id: UUID
    /// The animation's frames, in order. Immutable and non-empty.
    public let frames: [TextureReference]
    /// Playback rate used by ``setPhase(seconds:)``. Values `<= 0` freeze the animation on its current
    /// frame.
    public let framesPerSecond: Float

    private let lock = NSLock()
    private var storedFrameIndex: Int

    /// Creates an animated texture, or returns `nil` when `frames` is empty.
    ///
    /// - Parameters:
    ///   - id: Stable identity shared by every frame selection. Defaults to a fresh one.
    ///   - frames: The frame set, in playback order. Retained for the asset's lifetime so selecting a
    ///     frame never has to reload one.
    ///   - framesPerSecond: Rate used by ``setPhase(seconds:)``. Ignored by ``frameIndex``.
    ///   - initialFrameIndex: Starting selection, wrapped into range.
    public init?(
        id: UUID = UUID(),
        frames: [TextureReference],
        framesPerSecond: Float = 0,
        initialFrameIndex: Int = 0
    ) {
        guard !frames.isEmpty else { return nil }
        self.id = id
        self.frames = frames
        self.framesPerSecond = framesPerSecond.isFinite ? max(0, framesPerSecond) : 0
        self.storedFrameIndex = Self.wrap(initialFrameIndex, count: frames.count)
    }

    /// Number of frames. Always at least 1.
    public var frameCount: Int { frames.count }

    /// The selected frame, wrapped into range on assignment so a host can advance a free-running counter.
    ///
    /// - Note: Reading is cheap and thread-safe; the renderer reads it while resolving textures, which
    ///   can happen off the main thread.
    public var frameIndex: Int {
        get {
            lock.lock()
            defer { lock.unlock() }
            return storedFrameIndex
        }
        set {
            let wrapped = Self.wrap(newValue, count: frames.count)
            lock.lock()
            storedFrameIndex = wrapped
            lock.unlock()
        }
    }

    /// The currently selected frame's reference.
    public var currentFrame: TextureReference { frames[frameIndex] }

    /// Advances the selection by `count` frames (negative rewinds), wrapping.
    public func advance(byFrames count: Int = 1) {
        frameIndex = frameIndex + count
    }

    /// Selects the frame a clock at ``framesPerSecond`` shows `seconds` into playback, wrapping.
    ///
    /// A pure function of `seconds`, so a host owns pause, step, and determinism: holding `seconds` still
    /// renders identical frames and lets progressive accumulation converge. Non-finite input and a
    /// non-positive rate leave the selection unchanged.
    public func setPhase(seconds: Float) {
        guard seconds.isFinite, framesPerSecond > 0 else { return }
        let scaled = (seconds * framesPerSecond).rounded(.down)
        guard scaled > Float(Int.min), scaled < Float(Int.max) else { return }
        frameIndex = Int(scaled)
    }

    private static func wrap(_ index: Int, count: Int) -> Int {
        guard count > 0 else { return 0 }
        let remainder = index % count
        return remainder < 0 ? remainder + count : remainder
    }
}
