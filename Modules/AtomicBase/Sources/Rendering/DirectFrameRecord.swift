import Foundation

/// A submitted frame of a direct view.
public struct DirectFrameRecord: Sendable, Equatable {
    /// Counts the view's submitted frames from 1.
    public let frameID: UInt64
    /// The index of the ``DirectFrameTick`` the frame was made for.
    public let tickIndex: UInt64
    /// The view's configuration the frame was drawn for; it grows with every resize, suspension and resumption.
    public let surfaceGeneration: UInt64
    /// The set of pipelines the frame was drawn with; it grows when the view replaces them.
    public let passGeneration: UInt64
    /// The drawable's width in pixels.
    public let width: Int
    /// The drawable's height in pixels.
    public let height: Int
    /// When the display was due to show the frame, in host-clock seconds.
    public let targetPresentationTime: TimeInterval
}
