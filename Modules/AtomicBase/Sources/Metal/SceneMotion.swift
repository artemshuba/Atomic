import Foundation

/// Whether something in a live scene is moving, from one frame to the next: an object being dragged, a wall easing
/// away. It counts as moving for a moment after its last step, as the camera does (``CameraMotion``).
struct SceneMotion {
    private var revision: UInt64?
    private var restTime: CFTimeInterval = -.infinity

    /// Takes in the transform revision of a frame's scene at `now`; true while the scene moves.
    mutating func isMoving(to newRevision: UInt64, at now: CFTimeInterval) -> Bool {
        if let revision, revision != newRevision {
            restTime = now + CameraMotion.restDelay
        }
        revision = newRevision
        return now < restTime
    }
}
