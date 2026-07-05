import XCTest
@testable import AtomicBase

/// Unit coverage for `MetalFrameStatsRecorder` — the begin/skip/finalize/publish state machine
/// lifted out of `MetalRenderer.renderFrame`. Each test asserts one of the
/// transitions the inline `publishesFrameStats` / `finishesAsynchronously` + `defer` dance encoded.
@MainActor
final class MetalFrameStatsRecorderTests: XCTestCase {
    /// A finalize closure that stamps a sentinel so a test can tell finalize+publish actually ran,
    /// and records how many times it was invoked.
    private func makeFinalize(
        callCount: @escaping () -> Void = {}
    ) -> (inout RendererStats, RendererStats) -> Void {
        return { frameStats, _ in
            callCount()
            frameStats.cpuFrameTimeSeconds = 0.5
            frameStats.frameStatus = .rendered
        }
    }

    func testBeginSeedsFrameIndexAndFrameRateFromPreviousPublishedRow() {
        let recorder = MetalFrameStatsRecorder()
        // Publish a baseline row so the next begin advances from it.
        recorder.publish(RendererStats(frameIndex: 41, framesPerSecond: 59))

        let (frameStats, recording) = recorder.begin()
        XCTAssertEqual(frameStats.frameIndex, 42)
        XCTAssertEqual(frameStats.framesPerSecond, 59)
        XCTAssertEqual(recording.previousStats.frameIndex, 41)
        XCTAssertEqual(recording.previousStats.framesPerSecond, 59)
        // begin() must not itself publish — the live row is unchanged until finish.
        XCTAssertEqual(recorder.stats.frameIndex, 41)
    }

    func testFinishFinalizesAndPublishesOnTheNormalPath() {
        let recorder = MetalFrameStatsRecorder()
        var finalizeCalls = 0
        var (frameStats, recording) = recorder.begin()
        frameStats.didRenderFrame = true

        recording.finish(&frameStats, finalize: makeFinalize { finalizeCalls += 1 })

        XCTAssertEqual(finalizeCalls, 1)
        XCTAssertEqual(recorder.stats.frameStatus, .rendered)
        XCTAssertEqual(recorder.stats.cpuFrameTimeSeconds, 0.5, accuracy: 1e-9)
    }

    func testSkipPublishNeitherFinalizesNorOverwritesTheLastRow() {
        let recorder = MetalFrameStatsRecorder()
        // A prior real frame is the row a coalesced frame must preserve.
        recorder.publish(RendererStats(frameIndex: 7, frameStatus: .rendered, framesPerSecond: 60))

        var finalizeCalls = 0
        var (frameStats, recording) = recorder.begin()
        recording.skipPublish()
        recording.finish(&frameStats, finalize: makeFinalize { finalizeCalls += 1 })

        XCTAssertEqual(finalizeCalls, 0, "a coalesced frame must not finalize")
        // The last real row is untouched — no synthetic "not ready" flicker.
        XCTAssertEqual(recorder.stats.frameIndex, 7)
        XCTAssertEqual(recorder.stats.frameStatus, .rendered)
        XCTAssertFalse(recording.finishedAsynchronously)
    }

    func testDeferToAsyncCompletionSuppressesSynchronousFinishAndSignalsAsync() {
        let recorder = MetalFrameStatsRecorder()
        recorder.publish(RendererStats(frameIndex: 3, frameStatus: .rendered))

        var finalizeCalls = 0
        var (frameStats, recording) = recorder.begin()
        recording.deferToAsyncCompletion()

        XCTAssertTrue(recording.finishedAsynchronously,
                      "the caller uses this to skip the synchronous host completion")

        // The synchronous defer's finish must do nothing after deferring to the worker.
        recording.finish(&frameStats, finalize: makeFinalize { finalizeCalls += 1 })
        XCTAssertEqual(finalizeCalls, 0)
        XCTAssertEqual(recorder.stats.frameIndex, 3, "sync finish must not publish the async frame")

        // The worker completion then finalizes+publishes unconditionally.
        recording.finishFromAsyncCompletion(&frameStats, finalize: makeFinalize { finalizeCalls += 1 })
        XCTAssertEqual(finalizeCalls, 1)
        XCTAssertEqual(recorder.stats.frameStatus, .rendered)
    }

    func testAsyncCompletionFinalizesEvenThoughSynchronousFinishWasSuppressed() {
        let recorder = MetalFrameStatsRecorder()
        var (frameStats, recording) = recorder.begin()
        recording.deferToAsyncCompletion()
        // Only the completion runs — it must still publish regardless of the opt-out flag.
        recording.finishFromAsyncCompletion(&frameStats, finalize: makeFinalize())
        XCTAssertEqual(recorder.stats.frameStatus, .rendered)
    }

    func testConsecutiveFramesAdvanceTheIndexMonotonically() {
        let recorder = MetalFrameStatsRecorder()
        for expectedIndex in 1...3 {
            var (frameStats, recording) = recorder.begin()
            XCTAssertEqual(frameStats.frameIndex, UInt64(expectedIndex))
            recording.finish(&frameStats, finalize: makeFinalize())
            XCTAssertEqual(recorder.stats.frameIndex, UInt64(expectedIndex))
        }
    }

    func testCoalescedFrameDoesNotAdvanceThePublishedIndex() {
        let recorder = MetalFrameStatsRecorder()
        // Frame 1 publishes.
        var (first, firstRecording) = recorder.begin()
        firstRecording.finish(&first, finalize: makeFinalize())
        XCTAssertEqual(recorder.stats.frameIndex, 1)

        // Frame 2 is coalesced: begin() still advances the *candidate* index, but skipPublish keeps
        // the published row at 1, so the next real frame seeds from 1 again (no gap in the live row).
        var (second, secondRecording) = recorder.begin()
        secondRecording.skipPublish()
        secondRecording.finish(&second, finalize: makeFinalize())
        XCTAssertEqual(recorder.stats.frameIndex, 1)

        var (third, thirdRecording) = recorder.begin()
        XCTAssertEqual(third.frameIndex, 2, "a real frame after a coalesced one seeds from the last published row")
        thirdRecording.finish(&third, finalize: makeFinalize())
        XCTAssertEqual(recorder.stats.frameIndex, 2)
    }
}
