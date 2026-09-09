import XCTest
@testable import AtomicBase

final class MetalPresentationCadenceTests: XCTestCase {
    func testExactLowerDivisorPreservesRequestedDisplayHold() throws {
        XCTAssertEqual(try XCTUnwrap(MetalFramePacer.minimumPresentationDuration(
            preferredFPS: 60, maximumFPS: 120, displaySyncEnabled: true)), 1.0 / 60, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(MetalFramePacer.minimumPresentationDuration(
            preferredFPS: 24, maximumFPS: 120, displaySyncEnabled: true)), 1.0 / 24, accuracy: 1e-12)
    }

    func testFullRateAndUnknownOrNondivisorRatesRemainImmediate() {
        for (preferred, maximum) in [(120, 120), (60, 60), (90, 120), (60, 0), (0, 120), (-1, 120), (240, 120)] {
            XCTAssertNil(MetalFramePacer.minimumPresentationDuration(
                preferredFPS: preferred, maximumFPS: maximum, displaySyncEnabled: true))
        }
    }

    func testUnsynchronizedLayerDoesNotAcquireADisplayHold() {
        XCTAssertNil(MetalFramePacer.minimumPresentationDuration(
            preferredFPS: 60, maximumFPS: 120, displaySyncEnabled: false))
    }
}
