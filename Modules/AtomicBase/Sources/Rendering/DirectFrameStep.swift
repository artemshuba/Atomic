import Foundation

/// What a ``DirectFrameSource`` answers: the frame to draw, and whether another should follow it.
public struct DirectFrameStep: Sendable {
    /// The frame.
    public var frame: DirectRenderFrame
    /// Whether something still moves: the view then asks again for the next refresh by itself. When
    /// `false` it rests after this frame, until the next request.
    public var isAnimating: Bool

    /// Creates a step.
    public init(frame: DirectRenderFrame, isAnimating: Bool = false) {
        self.frame = frame
        self.isAnimating = isAnimating
    }
}

/// Makes the frames of a direct view, from values, on the view's own render thread.
///
/// It is called once per frame the view can draw, never concurrently for one view, and must not wait
/// for the main thread: a frame then does not depend on how busy the interface is. Returning `nil`
/// draws nothing and lets the view rest until the next request.
public typealias DirectFrameSource = @Sendable (DirectFrameTick) -> DirectFrameStep?
