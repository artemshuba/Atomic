import XCTest
@testable import AtomicWorkload

@MainActor
final class CaptureFollowUpTests: XCTestCase {
    func testIncompleteNativeCaptureSkipsExpensiveWorkButAlwaysTearsDown() async {
        for reason in ["no-screen", "native-window-unavailable", "native-frame-stall",
                       "native-presentation-stall", "capture-timeout", "request-limit",
                       "setup-failed: unavailable device", "unknown-future-failure"] {
            var events: [String] = []
            await CaptureFollowUp.run(nativeTermination: reason) {
                events.append("100 lifecycle cycles")
            } teardown: {
                events.append("teardown")
            }
            XCTAssertEqual(events, ["teardown"], reason)
        }
    }

    func testCompleteNativeCaptureFinishesCompanionsBeforeTeardown() async {
        var events: [String] = []
        await CaptureFollowUp.run(nativeTermination: "capture-complete") {
            events.append("companions")
            await Task.yield()
            events.append("companions-finished")
        } teardown: {
            events.append("teardown")
        }
        XCTAssertEqual(events, ["companions", "companions-finished", "teardown"])
    }

    func testCompanionErrorStillTearsDownAndPropagates() async {
        enum Failure: Error { case injected }
        var cleanedUp = false
        do {
            try await CaptureFollowUp.run(nativeTermination: "capture-complete") {
                throw Failure.injected
            } teardown: {
                cleanedUp = true
            }
            XCTFail("Expected companion failure")
        } catch {
            XCTAssertTrue(error is Failure)
        }
        XCTAssertTrue(cleanedUp)
    }
}
