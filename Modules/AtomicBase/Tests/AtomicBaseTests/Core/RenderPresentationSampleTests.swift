import XCTest
@testable import AtomicBase

final class RenderPresentationSampleTests: XCTestCase {
    func testMissingAndInvalidTimestampsCannotBecomeSuccessfulZeroLengthFrames() {
        for value in [0.0, -1.0, Double.nan, Double.infinity, -Double.infinity] {
            let sample = RenderPresentationSample(frameIndex: 42, drawableID: 7, rawPresentedTime: value)
            XCTAssertNil(sample.presentedTimeSeconds)
            XCTAssertEqual(sample.status, value == 0 ? .notPresented : .unavailable)
            XCTAssertEqual(sample.frameIndex, 42)
            XCTAssertEqual(sample.drawableID, 7)
        }
    }

    func testValidHostTimestampKeepsFrameCorrelationAndPrecision() {
        let time = 1_234_567.123456
        let sample = RenderPresentationSample(frameIndex: UInt64.max, drawableID: 99, rawPresentedTime: time)
        XCTAssertEqual(sample.presentedTimeSeconds, time)
        XCTAssertEqual(sample.status, .presented)
        XCTAssertEqual(sample.frameIndex, UInt64.max)
        XCTAssertEqual(sample.drawableID, 99)
    }
}
