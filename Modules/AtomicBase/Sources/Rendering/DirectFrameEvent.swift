import Foundation

/// What happened to the frames of a direct view.
///
/// Submission, GPU completion and display are separate observations: a frame can complete and never be
/// shown, and nothing in the view waits for a handler. Events arrive on the render thread or on one of
/// Metal's, never on the main one, and those of different frames may arrive in any order.
public enum DirectFrameEvent: Sendable {
    /// The frame was encoded and handed to the GPU.
    case submitted(DirectFrameRecord)
    /// The GPU is done with the frame, and its slot is free again; `failure` says what went wrong.
    case completed(frameID: UInt64, failure: RenderFailure?)
    /// Metal reported whether and when the display showed the frame. The sample's `frameIndex` is the
    /// frame's ID.
    case presentation(RenderPresentationSample)
    /// A frame was due and not submitted. The request stays and the view tries again.
    case postponed(DirectFramePostponement)
    /// The frame could not be drawn as given, and the view rests until the next request; or the pipelines
    /// asked for could not be built (stage `direct view pipelines`), and the view goes on with those it has.
    /// Without any it draws nothing until others are asked for.
    case failed(RenderFailure)
}
