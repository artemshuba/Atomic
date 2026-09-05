import Foundation

/// A renderer-owned mesh animation: N frames of vertex data over one fixed topology, sampled by frame
/// index or normalized time **without changing the mesh's identity**.
///
/// This is the supported way to animate geometry for ray tracing. Swapping `MeshComponent.mesh` for a
/// differently-identified mesh every frame is read by the renderer as the content having been *replaced*
/// — which is the correct reading of what the host did, and the wrong outcome for what it meant: a new
/// mesh id invalidates the acceleration structure's per-mesh cache and resets every temporal history.
/// Sampling this resource instead keeps ``id`` stable, so:
///
/// - the acceleration structure rebuilds **only this object's** bottom-level structure (its content
///   version bumped) and refreshes the top level; every other object's structure is untouched;
/// - GPU resources distinguish immutable frame generations; submitted frames retain their own bytes
///   and inactive generations can be pruned after their last scene reference;
/// - topology holds across frames, so per-vertex correspondence exists and temporal histories reproject
///   across the advance instead of resetting ("Renderer-Owned Animation
///   for Ray Tracing").
///
/// Stable topology across frames is a requirement, not a convenience: it is what makes correspondence —
/// and therefore motion vectors and temporal reuse — possible at all.
///
/// ```swift
/// let walk = KeyframedMesh(frames: walkFrames, indices: sharedIndices)!
/// // Each tick: sample and assign. The mesh id never changes.
/// meshComponent.mesh = walk.mesh(atNormalizedTime: phase)
/// ```
public struct KeyframedMesh: Sendable, Equatable {
    /// Logical identity shared by every sampled frame; cache keys additionally include its generation.
    public let id: UUID
    /// Shared triangle indices; empty means non-indexed (sequential triples), as in ``Mesh``.
    public let indices: [UInt32]
    /// Per-frame vertex data. Every frame has the same vertex count.
    public let frames: [[Vertex]]

    private let runtimeGenerations: [UInt64]
    private let topologyGeneration: UInt64

    /// Asset-value equality ignores process-local cache generations.
    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.id == rhs.id && lhs.frames == rhs.frames && lhs.indices == rhs.indices
    }

    /// Creates a keyframed mesh, or returns `nil` when the frames do not share one topology.
    ///
    /// - Parameters:
    ///   - id: Identity shared by every sampled frame. Defaults to a fresh one.
    ///   - frames: At least one frame; all frames must have the same, non-zero vertex count.
    ///   - indices: Shared triangle indices, or empty for non-indexed geometry. Indices must be in range
    ///     for the shared vertex count.
    public init?(id: UUID = UUID(), frames: [[Vertex]], indices: [UInt32] = []) {
        guard let first = frames.first, !first.isEmpty else { return nil }
        guard frames.allSatisfy({ $0.count == first.count }) else { return nil }
        if !indices.isEmpty {
            guard indices.count % 3 == 0, indices.allSatisfy({ Int($0) < first.count }) else { return nil }
        } else {
            guard first.count % 3 == 0 else { return nil }
        }
        self.id = id
        self.frames = frames
        self.indices = indices
        self.topologyGeneration = Mesh.nextContentGeneration()
        self.runtimeGenerations = frames.map { _ in Mesh.nextContentGeneration() }
    }

    /// Number of keyframes. Always at least 1.
    public var frameCount: Int { frames.count }

    /// Vertices per frame.
    public var vertexCount: Int { frames[0].count }

    /// The mesh at `index`, wrapping out-of-range indices so a host can advance a counter freely.
    ///
    /// - Important: The returned mesh carries ``id``, so assigning it to a ``MeshComponent`` is an
    ///   in-place geometry generation, not a content replacement.
    public func mesh(atFrame index: Int) -> Mesh {
        let wrapped = ((index % frameCount) + frameCount) % frameCount
        // The immutable resource owns these identities. Replaying a frame reuses its generation;
        // independently constructed resources cannot alias even when their authored IDs match.
        return Mesh(
            id: id,
            vertices: frames[wrapped],
            indices: indices,
            runtimeGeneration: runtimeGenerations[wrapped],
            topologyGeneration: topologyGeneration
        )
    }

    /// The mesh at normalized time `time` (`0` = first frame, `1` wraps back to the first), snapped to the
    /// nearest keyframe — there is no vertex interpolation, so every sampled frame is exactly authored
    /// data.
    ///
    /// Non-finite times resolve to frame 0 rather than trapping; negative times wrap like a looping clock.
    public func mesh(atNormalizedTime time: Float) -> Mesh {
        guard time.isFinite else { return mesh(atFrame: 0) }
        let scaled = time * Float(frameCount)
        let floored = scaled.rounded(.down)
        guard floored > Float(Int.min), floored < Float(Int.max) else { return mesh(atFrame: 0) }
        return mesh(atFrame: Int(floored))
    }

    /// The frame index a clock at `secondsPerLoop`-independent `framesPerSecond` shows at `time` seconds.
    /// A convenience so hosts do not each reinvent the wrap; `framesPerSecond <= 0` freezes on frame 0.
    public func frameIndex(atTime time: Float, framesPerSecond: Float) -> Int {
        guard time.isFinite, framesPerSecond > 0 else { return 0 }
        let scaled = (time * framesPerSecond).rounded(.down)
        guard scaled > Float(Int.min), scaled < Float(Int.max) else { return 0 }
        let index = Int(scaled)
        return ((index % frameCount) + frameCount) % frameCount
    }
}
