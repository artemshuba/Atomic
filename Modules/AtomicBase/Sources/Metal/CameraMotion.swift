import Foundation

/// Whether the live camera is moving, from one frame's view to the next. It counts as moving for a moment after its
/// last step: between two events of a slow drag some frames see none. A view of another size counts as a step: it is
/// being resized, or has just come on show.
struct CameraMotion {
    /// How long after its last step the camera is still taken to move.
    static let restDelay: CFTimeInterval = 0.15

    /// How long after a new size, which a host often animates.
    static let resizeDelay: CFTimeInterval = 0.5

    private var viewProjection: Matrix4x4?
    private var size: CGSize?
    /// When the last step's moment is over.
    private var restTime: CFTimeInterval = -.infinity

    /// Takes in the view of a frame of `newSize` pixels drawn at `now`, without its jitter; true while the camera moves.
    mutating func isMoving(to newViewProjection: Matrix4x4, size newSize: CGSize, at now: CFTimeInterval) -> Bool {
        if let size, size != newSize {
            restTime = now + Self.resizeDelay
        } else if let viewProjection, viewProjection.simdMatrix != newViewProjection.simdMatrix {
            restTime = max(restTime, now + Self.restDelay)
        }

        viewProjection = newViewProjection
        size = newSize
        return now < restTime
    }
}
