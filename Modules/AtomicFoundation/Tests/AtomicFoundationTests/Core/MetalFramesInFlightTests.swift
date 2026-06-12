import XCTest
@testable import AtomicFoundation

final class MetalFramesInFlightTests: XCTestCase {
    func testBeginFrameRotatesSlots() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 3)

        XCTAssertEqual(framesInFlight.beginFrame(), 0)
        XCTAssertEqual(framesInFlight.beginFrame(), 1)
        XCTAssertEqual(framesInFlight.beginFrame(), 2)
    }

    func testSlotsWrapAfterCompletedFrames() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 3)

        XCTAssertEqual(framesInFlight.beginFrame(), 0)
        XCTAssertEqual(framesInFlight.beginFrame(), 1)
        framesInFlight.signalFrameCompleted()
        framesInFlight.signalFrameCompleted()

        XCTAssertEqual(framesInFlight.beginFrame(), 2)
        XCTAssertEqual(framesInFlight.beginFrame(), 0)
    }

    func testSingleFrameInFlightReusesSlotAfterCompletion() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 1)

        XCTAssertEqual(framesInFlight.beginFrame(), 0)
        framesInFlight.signalFrameCompleted()
        XCTAssertEqual(framesInFlight.beginFrame(), 0)
    }

    func testBeginFrameWaitsForCompletionSignal() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 2)
        _ = framesInFlight.beginFrame()
        _ = framesInFlight.beginFrame()

        let unblocked = expectation(description: "third beginFrame proceeds after a frame completes")
        DispatchQueue.global().async {
            _ = framesInFlight.beginFrame()
            unblocked.fulfill()
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) {
            framesInFlight.signalFrameCompleted()
        }

        wait(for: [unblocked], timeout: 2.0)
    }
}
