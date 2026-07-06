import Foundation

/// Per-object previous-frame motion tracking shared by the temporal reprojection lanes:
/// the path tracer's motion-vector AOV and the raster velocity target.
/// Both lanes need the same answer to the same question — "where was
/// this surface point last frame?" — so the policy lives once, here.
///
/// Tracking is keyed by the stable ``RendererObjectID`` (never reused), with the mesh content
/// version alongside so deforming meshes are distinguished from rigid movers:
///
/// - **New object** (first appearance, or after ``reset()``): no delta — the object reprojects
///   onto itself (identity), i.e. pure camera motion, bit-identical to the static path.
/// - **Rigid mover** (same mesh content version, transform changed): delta =
///   `prevWorld * inverse(curWorld)`, the affine transform mapping a current-frame world point
///   back to where that same surface point sat last frame.
/// - **Deforming mesh** (mesh content version changed): no delta — a topology/vertex change has
///   no meaningful per-vertex correspondence to reproject, so the standard practice is
///   camera-only motion, letting history invalidation/rejection discard the stale samples.
/// - **Static object** (transform unchanged): no delta (identity), so a static scene pays no
///   per-item matrix inverse.
///
/// - Important: Not thread-safe. Each consumer owns its own tracker and must call
///   ``advanceAndComputeDeltas(itemCount:item:)`` exactly once per rendered frame from a single
///   thread (the render worker for the raster lane; the PT encode path for the AOV lane).
struct ObjectMotionTracker {
    /// Previous-frame state for one tracked object.
    private struct TrackedObjectMotion {
        var worldMatrix: Matrix4x4
        var meshContentVersion: UInt64
    }

    /// One frame's motion inputs for one render item.
    struct Item {
        var objectID: RendererObjectID
        var worldMatrix: Matrix4x4
        var meshContentVersion: UInt64

        init(objectID: RendererObjectID, worldMatrix: Matrix4x4, meshContentVersion: UInt64) {
            self.objectID = objectID
            self.worldMatrix = worldMatrix
            self.meshContentVersion = meshContentVersion
        }
    }

    private var previousObjectTransforms: [RendererObjectID: TrackedObjectMotion] = [:]

    /// Computes each item's per-object motion delta (`prevWorld * inverse(curWorld)`) from the
    /// tracked previous-frame transforms, then advances the tracking to this frame's transforms.
    ///
    /// The result is keyed by item index; an index absent from the result has the identity delta
    /// (new object, unchanged transform, or deformer — see the type docs for the policy). Objects
    /// not present this frame are dropped from tracking (their IDs are never reused, so a
    /// re-added object correctly restarts as "new").
    ///
    /// - Parameters:
    ///   - itemCount: Number of items this frame.
    ///   - item: Accessor for the motion inputs of the item at an index in `0..<itemCount`.
    /// - Returns: Sparse per-index motion deltas; missing index ⇒ identity.
    mutating func advanceAndComputeDeltas(
        itemCount: Int,
        item: (Int) -> Item
    ) -> [Int: Matrix4x4] {
        var deltas: [Int: Matrix4x4] = [:]
        var nextTransforms: [RendererObjectID: TrackedObjectMotion] = [:]
        nextTransforms.reserveCapacity(itemCount)
        for index in 0..<itemCount {
            let entry = item(index)
            let current = entry.worldMatrix
            if let previous = previousObjectTransforms[entry.objectID],
               previous.meshContentVersion == entry.meshContentVersion,
               previous.worldMatrix.m != current.m {
                // Rigid mover: map a current world point back to its previous world position.
                deltas[index] = previous.worldMatrix * current.inverse
            }
            // else: new object, unchanged transform, or deformer → identity (omitted → identity default).
            nextTransforms[entry.objectID] = TrackedObjectMotion(
                worldMatrix: current,
                meshContentVersion: entry.meshContentVersion
            )
        }
        previousObjectTransforms = nextTransforms
        return deltas
    }

    /// Drops all tracked previous-frame transforms; every object restarts as "new" (identity
    /// delta, camera-only motion) on the next frame. Call on content discontinuities that
    /// invalidate temporal history (renderer reset, scene swap).
    mutating func reset() {
        previousObjectTransforms = [:]
    }
}
