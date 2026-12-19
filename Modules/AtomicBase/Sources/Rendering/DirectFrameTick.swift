import Foundation

/// The moment a ``DirectFrameSource`` makes a frame for.
public struct DirectFrameTick: Sendable, Equatable {
    /// Frames the view asked its source for before this one.
    public let index: UInt64
    /// When the display is due to show the frame, in host-clock seconds (`CACurrentMediaTime`).
    public let presentationTime: TimeInterval
    /// Seconds of motion since the frame asked for before, by presentation time. It is zero for the
    /// first frame and the first after the view rested, was suspended or resumed, and never exceeds
    /// ``maximumElapsedTime``, so motion does not jump over a pause.
    public let elapsedTime: TimeInterval
    /// The drawable's width in pixels.
    public let width: Int
    /// The drawable's height in pixels.
    public let height: Int

    /// The longest step ``elapsedTime`` reports, in seconds.
    public static let maximumElapsedTime: TimeInterval = 0.1

    /// Creates a tick.
    public init(index: UInt64, presentationTime: TimeInterval, elapsedTime: TimeInterval, width: Int, height: Int) {
        self.index = index
        self.presentationTime = presentationTime
        self.elapsedTime = elapsedTime
        self.width = width
        self.height = height
    }
}
