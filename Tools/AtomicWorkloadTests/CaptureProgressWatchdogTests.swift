import XCTest
@testable import AtomicWorkload

final class CaptureProgressWatchdogTests: XCTestCase {
    func testOcclusionStopsDespiteContinuingDrawsAndCompletions() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        XCTAssertNil(watchdog.failure(now: 100, windowVisible: true, latestDrawTime: 100, validPresentationCount: 1))
        XCTAssertNil(watchdog.failure(now: 101, windowVisible: false, latestDrawTime: 101, validPresentationCount: 1))
        XCTAssertNil(watchdog.failure(now: 102, windowVisible: false, latestDrawTime: 102, validPresentationCount: 1))
        XCTAssertEqual(watchdog.failure(now: 103, windowVisible: false, latestDrawTime: 103, validPresentationCount: 1),
                       "native-window-unavailable")
    }

    func testInitiallyUnavailableWindowHasBoundedStartupGrace() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        XCTAssertNil(watchdog.failure(now: 101, windowVisible: false, latestDrawTime: nil, validPresentationCount: 0))
        XCTAssertEqual(watchdog.failure(now: 103, windowVisible: false, latestDrawTime: nil, validPresentationCount: 0),
                       "native-window-unavailable")
    }

    func testBriefOcclusionDoesNotAccumulateAcrossVisibleIntervals() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        for (time, visible) in [(101.0, false), (102, true), (103, false), (104, true), (105, false), (106, false)] {
            XCTAssertNil(watchdog.failure(now: time, windowVisible: visible, latestDrawTime: time, validPresentationCount: 5))
        }
        XCTAssertEqual(watchdog.failure(now: 107, windowVisible: false, latestDrawTime: 107, validPresentationCount: 5),
                       "native-window-unavailable")
    }

    func testDrawRequestsCannotMaskMissingPresentations() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        for time in 101...114 {
            XCTAssertNil(watchdog.failure(now: Double(time), windowVisible: true, latestDrawTime: Double(time), validPresentationCount: 0))
        }
        XCTAssertEqual(watchdog.failure(now: 115, windowVisible: true, latestDrawTime: 115, validPresentationCount: 0),
                       "native-presentation-stall")
    }

    func testRealPresentationProgressRenewsItsOwnDeadline() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        XCTAssertNil(watchdog.failure(now: 114, windowVisible: true, latestDrawTime: 114, validPresentationCount: 1))
        XCTAssertNil(watchdog.failure(now: 128, windowVisible: true, latestDrawTime: 128, validPresentationCount: 1))
        XCTAssertEqual(watchdog.failure(now: 129, windowVisible: true, latestDrawTime: 129, validPresentationCount: 1),
                       "native-presentation-stall")
    }

    func testNoDrawProgressKeepsItsDistinctFailureReason() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        XCTAssertEqual(watchdog.failure(now: 116, windowVisible: true, latestDrawTime: nil, validPresentationCount: 0),
                       "native-frame-stall")
    }

    func testVisiblePresentingWindowCanRunForTheWholeCapture() {
        var watchdog = CaptureProgressWatchdog(startedAt: 100)
        for second in 1...300 {
            let now = 100 + Double(second)
            XCTAssertNil(watchdog.failure(now: now, windowVisible: true, latestDrawTime: now,
                                          validPresentationCount: second * 120))
        }
    }
}
