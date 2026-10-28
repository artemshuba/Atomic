import XCTest
@testable import AtomicWorkload

final class CaptureAdmissionTests: XCTestCase {
    func testCoalescedRequestsDoNotShortenMeasuredPopulation() {
        var admission = CaptureAdmission(warmupTarget: 2, measuredTarget: 3)
        for rendered in [true, false, true, true, false, true] {
            let tick = admission.admit()!
            admission.complete(tick: tick, rendered: rendered)
        }
        XCTAssertEqual(admission.measuredBeginTick, 3)
        XCTAssertEqual(admission.measuredCompleted, 2)
        XCTAssertFalse(admission.isComplete, "six requests still contain only two measured rendered frames")
        let final = admission.admit()!
        admission.complete(tick: final, rendered: true)
        XCTAssertEqual(admission.measuredCompleted, 3)
        XCTAssertNil(admission.admit())
    }

    func testLateWarmupCompletionDoesNotCountAsMeasured() {
        var admission = CaptureAdmission(warmupTarget: 1, measuredTarget: 1)
        let first = admission.admit()!
        let pendingWarmup = admission.admit()!
        admission.complete(tick: first, rendered: true)
        XCTAssertEqual(admission.measuredBeginTick, 2)
        admission.complete(tick: pendingWarmup, rendered: true)
        XCTAssertEqual(admission.measuredCompleted, 0)
        let measured = admission.admit()!
        admission.complete(tick: measured, rendered: true)
        XCTAssertTrue(admission.isComplete)
    }

    func testNoProgressCannotGrowCaptureWithoutBound() {
        var admission = CaptureAdmission(warmupTarget: 1, measuredTarget: 1)
        for _ in 0..<admission.tickLimit { XCTAssertNotNil(admission.admit()) }
        XCTAssertNil(admission.admit())
        XCTAssertFalse(admission.isComplete)
    }
}
