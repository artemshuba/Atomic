import Darwin
import XCTest

final class PerfGateMetricsTests: XCTestCase {
    func testFailedFootprintCaptureCannotBecomeZeroOrApparentImprovement() {
        XCTAssertThrowsError(try PerfGateMetrics.validatedFootprint(result: KERN_FAILURE, bytes: 4096)) {
            XCTAssertEqual($0 as? PerfGateMetrics.CaptureError, .footprintUnavailable(KERN_FAILURE))
        }
        XCTAssertThrowsError(try PerfGateMetrics.validatedFootprint(result: KERN_SUCCESS, bytes: 0))
        XCTAssertThrowsError(try PerfGateMetrics.validatedFootprint(result: KERN_SUCCESS, bytes: UInt64.max))
    }

    func testSuccessfulFootprintPreservesActualBytes() throws {
        XCTAssertEqual(try PerfGateMetrics.validatedFootprint(result: KERN_SUCCESS, bytes: 4096), 4096)
    }
}
