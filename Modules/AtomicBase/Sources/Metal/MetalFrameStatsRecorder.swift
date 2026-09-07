import Foundation

/// Owns the per-frame `RendererStats` lifecycle: seeding a frame's stats row from the previously
/// published one, tracking the publish/skip/async transitions a frame can take, and publishing the
/// finalized row back as the renderer's live `stats`.
///
/// It replaces the hand-rolled `publishesFrameStats` / `finishesAsynchronously` + `defer` dance that
/// `MetalRenderer.renderFrame` carried inline. A frame calls ``begin()`` to get its seed stats, then
/// drives one ``FrameRecording`` through the frame: a normal frame finalizes+publishes on
/// ``FrameRecording/finish(finalize:)`` (from the caller's `defer`), a coalesced frame calls
/// ``FrameRecording/skipPublish()`` so it neither finalizes nor overwrites the last real row, and an
/// asynchronously-submitted frame calls ``FrameRecording/deferToAsyncCompletion()`` so the worker's
/// completion publishes instead of the synchronous `defer`.
///
/// - Important: `@MainActor`; the published `stats` is only mutated on the main actor. The recorder
///   is behavior-preserving state — it does not compute frame timings; the caller passes a finalize
///   closure that fills the numeric fields (GPU time, aggregates, cache-effectiveness deltas) and the
///   recorder publishes its result.
@MainActor
final class MetalFrameStatsRecorder {
    /// The last published stats row. Seeds the next frame and is the value hosts read.
    private(set) var stats = RendererStats()
    var observer: (@MainActor (RendererStats) -> Void)?

    /// A single frame's stats lifecycle. Exactly one terminal transition is expected per frame:
    /// `finish` (synchronous publish), `skipPublish` (coalesced), or `deferToAsyncCompletion`
    /// followed later by the completion's `finishFromAsyncCompletion`.
    @MainActor
    final class FrameRecording {
        private unowned let recorder: MetalFrameStatsRecorder
        /// Snapshot of the row published before this frame; finalize computations diff against it.
        let previousStats: RendererStats
        /// Whether the synchronous `finish` should finalize+publish. Cleared by `skipPublish`
        /// (coalesced frame: keep the last real row) and by `deferToAsyncCompletion` (the worker
        /// completion publishes instead).
        private(set) var publishesOnFinish = true
        /// Whether the frame was handed off for asynchronous worker submission. The caller uses this
        /// to skip the synchronous host completion (the worker completion runs it instead).
        private(set) var finishedAsynchronously = false

        init(recorder: MetalFrameStatsRecorder, previousStats: RendererStats) {
            self.recorder = recorder
            self.previousStats = previousStats
        }

        /// Coalesced frame: do not finalize or overwrite the last published row. Publishing a
        /// synthetic "not ready" row here would make diagnostics flicker and churn SwiftUI overlays.
        func skipPublish() {
            publishesOnFinish = false
        }

        /// The frame was handed to the worker; its completion will finalize+publish. The synchronous
        /// `finish` must then do nothing, and the synchronous host completion is suppressed.
        func deferToAsyncCompletion() {
            publishesOnFinish = false
            finishedAsynchronously = true
        }

        /// Synchronous terminal transition (from the caller's `defer`): finalize+publish unless a
        /// prior `skipPublish`/`deferToAsyncCompletion` opted out. `finalize` fills the numeric fields
        /// in place; the recorder publishes the result as the live `stats`.
        func finish(_ frameStats: inout RendererStats, finalize: (inout RendererStats, RendererStats) -> Void) {
            guard publishesOnFinish else { return }
            finalize(&frameStats, previousStats)
            recorder.publish(frameStats)
        }

        /// Finalize+publish unconditionally — the worker-completion path, which always publishes the
        /// async frame's result (the synchronous `finish` was suppressed via `deferToAsyncCompletion`).
        func finishFromAsyncCompletion(_ frameStats: inout RendererStats, finalize: (inout RendererStats, RendererStats) -> Void) {
            finalize(&frameStats, previousStats)
            recorder.publish(frameStats)
        }
    }

    /// Seed a new frame's stats row from the last published one (advance the frame index, carry the
    /// last frame-rate forward), returning both the row and a lifecycle token for the frame.
    func begin() -> (stats: RendererStats, recording: FrameRecording) {
        let previous = stats
        let frameStats = RendererStats(
            frameIndex: previous.frameIndex + 1,
            framesPerSecond: previous.framesPerSecond
        )
        return (frameStats, FrameRecording(recorder: self, previousStats: previous))
    }

    /// Publish `frameStats` as the live stats row (main-actor only). Used by the render paths that
    /// publish a mid-frame row directly (e.g. the synchronous path-tracer preview) before the
    /// caller's `defer` finalizes.
    func publish(_ frameStats: RendererStats) {
        stats = frameStats
        observer?(frameStats)
    }
}
