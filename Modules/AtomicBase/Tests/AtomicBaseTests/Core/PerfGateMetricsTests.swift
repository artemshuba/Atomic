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

    func testMissingOrInvalidTimingCannotBecomeZero() {
        let invalidSamples: [[Double]] = [[], [0], [-1], [.nan], [.infinity]]
        for samples in invalidSamples {
            XCTAssertThrowsError(try PerfGateMetrics.validateTimingSamples(samples, name: "gpuMs"))
        }
        XCTAssertNoThrow(try PerfGateMetrics.validateTimingSamples([0.1, 2], name: "gpuMs"))
    }

    func testSuccessfulFootprintPreservesActualBytes() throws {
        XCTAssertEqual(try PerfGateMetrics.validatedFootprint(result: KERN_SUCCESS, bytes: 4096), 4096)
    }
}
