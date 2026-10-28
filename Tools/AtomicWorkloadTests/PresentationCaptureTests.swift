import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

final class PresentationCaptureTests: XCTestCase {
    func testEncodedCaptureDistinguishesSkippedFromUnavailableTimestamps() throws {
        let capture = PresentationCapture(limit: 3)
        for (tick, time) in [0.0, .nan, 123.0].enumerated() {
            capture.append(RenderPresentationSample(frameIndex: UInt64(tick), drawableID: UInt64(tick),
                                                     rawPresentedTime: time), tick: tick)
        }
        let data = try capture.state.withLock { try JSONEncoder().encode($0.rows) }
        let rows = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        XCTAssertEqual(rows.map { $0["status"] as? String }, ["notPresented", "unavailable", "presented"])
    }

    func testUnpresentedCallbacksAreRetainedWithoutRenewingPresentationProgress() {
        let capture = PresentationCapture(limit: 5)
        for (tick, time) in [0.0, .nan, .infinity, -1, 123].enumerated() {
            capture.append(RenderPresentationSample(frameIndex: UInt64(tick), drawableID: UInt64(tick),
                                                     rawPresentedTime: time), tick: tick)
        }
        capture.state.withLock {
            XCTAssertEqual($0.rows.count, 5)
            XCTAssertEqual($0.rows.prefix(4).compactMap(\.time), [])
            XCTAssertEqual($0.rows.last?.time, 123)
            XCTAssertEqual($0.validTimestampCount, 1)
            XCTAssertEqual($0.overflow, 0)
        }
        capture.append(RenderPresentationSample(frameIndex: 5, drawableID: 5, rawPresentedTime: 124), tick: 5)
        capture.state.withLock {
            XCTAssertEqual($0.rows.count, 5)
            XCTAssertEqual($0.validTimestampCount, 1, "discarded observations cannot renew the watchdog")
            XCTAssertEqual($0.overflow, 1)
        }
    }
}
