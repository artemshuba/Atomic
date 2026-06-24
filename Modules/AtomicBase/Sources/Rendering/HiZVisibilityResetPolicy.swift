import Foundation
import simd

/// Conservative gate for previous-frame Hi-Z visibility reuse.
/// Previous-frame "occluded" ids may be reused to skip
/// draws **only** when the view and scene are unchanged enough that last frame's classification still
/// holds; otherwise the consumer must reset (draw everything this frame and re-measure).
///
/// This is a **pure decision** — it never skips a draw. The renderer owns the actual draw filtering
/// and feeds this gate the per-frame signature; a `false` result means "do not cull this frame",
/// which is the safe direction (a stale reuse could hide a now-visible object).
public struct HiZVisibilityResetPolicy {
    /// A per-frame fingerprint of everything that can invalidate previous-frame visibility.
    public struct Signature: Equatable {
        /// Camera position used for the visibility pass.
        public var cameraPosition: Vector3
        /// Normalized camera forward (look direction); normalized on init.
        public var cameraForward: Vector3
        /// Projection matrix used for the visibility pass.
        public var projection: simd_float4x4
        /// Viewport width in pixels.
        public var viewportWidth: Int
        /// Viewport height in pixels.
        public var viewportHeight: Int
        /// Scene structure / visibility / material revision (`Node.contentRevision`).
        public var contentRevision: UInt64
        /// Aggregate of indexed occluder/occludee world-transform versions — changes when an occluder
        /// or occludee moves (transforms do not bump `contentRevision`, so they are tracked here).
        public var transformVersion: UInt64

        /// Creates a visibility reuse signature.
        public init(cameraPosition: Vector3, cameraForward: Vector3, projection: simd_float4x4,
                    viewportWidth: Int, viewportHeight: Int,
                    contentRevision: UInt64, transformVersion: UInt64) {
            self.cameraPosition = cameraPosition
            self.cameraForward = cameraForward.normalized()
            self.projection = projection
            self.viewportWidth = viewportWidth
            self.viewportHeight = viewportHeight
            self.contentRevision = contentRevision
            self.transformVersion = transformVersion
        }
    }

    /// Max camera translation (world units) still treated as "still".
    public var positionEpsilon: Float
    /// Min `cos(angle)` between current and previous forward vectors still treated as "still".
    public var forwardCosineThreshold: Float

    /// Creates a Hi-Z visibility reset policy.
    public init(positionEpsilon: Float = 1e-3, forwardCosineThreshold: Float = 0.99995) {
        self.positionEpsilon = positionEpsilon
        self.forwardCosineThreshold = forwardCosineThreshold
    }

    /// `true` ⇒ previous-frame visibility may be reused (the consumer may cull this frame).
    /// `false` ⇒ reset: the view/scene moved enough that a reused "occluded" could hide a now-visible
    /// object, so the consumer must draw everything this frame.
    public func mayReuse(previous: Signature, current: Signature) -> Bool {
        guard previous.viewportWidth == current.viewportWidth,
              previous.viewportHeight == current.viewportHeight,
              previous.contentRevision == current.contentRevision,
              previous.transformVersion == current.transformVersion,
              previous.projection == current.projection else { return false }
        if (current.cameraPosition - previous.cameraPosition).length() > positionEpsilon { return false }
        if Vector3.dot(current.cameraForward, previous.cameraForward) < forwardCosineThreshold { return false }
        return true
    }
}
