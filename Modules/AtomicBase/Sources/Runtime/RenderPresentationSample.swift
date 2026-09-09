import Foundation

/// The observation made inside Metal's presented callback, independently of GPU completion.
public enum RenderPresentationStatus: String, Sendable {
    /// Metal supplied a finite, positive host timestamp for a displayed drawable.
    case presented
    /// Metal returned zero: the drawable was not presented or was skipped. No display time is known.
    /// Count this outcome separately; a later displayed drawable bounds the resulting visible hold.
    case notPresented
    /// Metal supplied an invalid (negative or nonfinite) timestamp. This is unavailable evidence.
    case unavailable
}

/// Presentation evidence for one Metal drawable, independent of GPU-completion callbacks.
/// Only native drawable-backed rendering emits these samples; offscreen rendering does not.
public struct RenderPresentationSample: Sendable, Equatable {
    /// Renderer frame index, matching ``RendererStats/frameIndex`` for the submitted frame.
    public let frameIndex: UInt64
    /// Metal's drawable identifier. It identifies a drawable, not an application scene object.
    public let drawableID: UInt64
    /// Distinguishes a reported nonpresentation from invalid timestamp evidence.
    /// A missing callback produces no sample and cannot be inferred from this property.
    public let status: RenderPresentationStatus
    /// Host-clock seconds when Metal reports the drawable was displayed. Nil means the timestamp
    /// was zero, negative or nonfinite (see ``status``), never a successful zero-time frame.
    /// A missing callback also remains missing evidence; clients must impose their own timeout.
    public let presentedTimeSeconds: TimeInterval?

    init(frameIndex: UInt64, drawableID: UInt64, rawPresentedTime: TimeInterval) {
        self.frameIndex = frameIndex
        self.drawableID = drawableID
        self.status = rawPresentedTime == 0 ? .notPresented
            : rawPresentedTime.isFinite && rawPresentedTime > 0 ? .presented : .unavailable
        self.presentedTimeSeconds = rawPresentedTime.isFinite && rawPresentedTime > 0 ? rawPresentedTime : nil
    }
}
