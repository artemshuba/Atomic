import Foundation

/// Presentation evidence for one Metal drawable, independent of GPU-completion callbacks.
/// Only native drawable-backed rendering emits these samples; offscreen rendering does not.
public struct RenderPresentationSample: Sendable, Equatable {
    /// Renderer frame index, matching ``RendererStats/frameIndex`` for the submitted frame.
    public let frameIndex: UInt64
    /// Metal's drawable identifier. It identifies a drawable, not an application scene object.
    public let drawableID: UInt64
    /// Host-clock seconds when Metal reports the drawable was displayed. Nil means the timestamp
    /// was zero/nonfinite (unpresented, dropped or unavailable), never a successful zero-time frame.
    /// A missing callback also remains missing evidence; clients must impose their own timeout.
    public let presentedTimeSeconds: TimeInterval?

    init(frameIndex: UInt64, drawableID: UInt64, rawPresentedTime: TimeInterval) {
        self.frameIndex = frameIndex
        self.drawableID = drawableID
        self.presentedTimeSeconds = rawPresentedTime.isFinite && rawPresentedTime > 0 ? rawPresentedTime : nil
    }
}
