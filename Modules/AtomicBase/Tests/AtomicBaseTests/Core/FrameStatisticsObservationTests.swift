import XCTest
@testable import AtomicBase

@MainActor
final class FrameStatisticsObservationTests: XCTestCase {
    private final class Sink: Sendable {}

    func testTeardownReleasesObserversAndRejectsLaterInstallation() throws {
        let renderer = try MetalRenderer()
        weak var presentationSink: Sink?
        weak var statisticsSink: Sink?
        do {
            let first = Sink(), second = Sink()
            presentationSink = first
            statisticsSink = second
            renderer.presentationHandler = { [first] _ in withExtendedLifetime(first) {} }
            renderer.statisticsHandler = { [second] _ in withExtendedLifetime(second) {} }
        }
        XCTAssertNotNil(presentationSink)
        XCTAssertNotNil(statisticsSink)
        renderer.teardown()
        XCTAssertNil(presentationSink)
        XCTAssertNil(statisticsSink)
        renderer.presentationHandler = { _ in }
        renderer.statisticsHandler = { _ in }
        XCTAssertNil(renderer.presentationHandler)
        XCTAssertNil(renderer.statisticsHandler)
    }

    func testObserverPreservesEveryPublishedRowBeforeLaterPolling() {
        let recorder = MetalFrameStatsRecorder()
        var rows: [RendererStats] = []
        recorder.observer = { rows.append($0) }
        var first = RendererStats(frameIndex: 1)
        first.meshUploadCount = 2
        recorder.publish(first)
        var second = RendererStats(frameIndex: 2)
        second.meshUploadCount = 0
        recorder.publish(second)
        XCTAssertEqual(rows.map(\.frameIndex), [1, 2])
        XCTAssertEqual(rows.map(\.meshUploadCount), [2, 0])
        XCTAssertEqual(recorder.stats.frameIndex, 2)
        recorder.observer = nil
        recorder.publish(RendererStats(frameIndex: 3))
        XCTAssertEqual(rows.count, 2)
    }

    func testCoalescedRecordingDoesNotEmitSyntheticStatistics() {
        let recorder = MetalFrameStatsRecorder()
        var rows: [UInt64] = []
        recorder.observer = { rows.append($0.frameIndex) }
        var (stats, recording) = recorder.begin()
        recording.skipPublish()
        recording.finish(&stats) { _, _ in XCTFail("coalesced frames must not finalize") }
        XCTAssertEqual(rows, [])
    }
}
