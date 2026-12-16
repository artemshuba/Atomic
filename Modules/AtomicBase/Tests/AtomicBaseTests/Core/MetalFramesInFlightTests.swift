import XCTest
@testable import AtomicBase

final class MetalFramesInFlightTests: XCTestCase {
    func testNonblockingAdmissionCannotBorrowAnOutstandingSlot() {
        let slots = MetalFramesInFlight(maxFramesInFlight: 2)
        XCTAssertEqual(slots.tryBeginFrame(), 0)
        XCTAssertEqual(slots.tryBeginFrame(), 1)
        XCTAssertNil(slots.tryBeginFrame())
        slots.signalFrameCompleted(slot: 1)
        XCTAssertEqual(slots.tryBeginFrame(), 1)
        XCTAssertNil(slots.tryBeginFrame())
        slots.signalFrameCompleted(slot: 0)
        slots.signalFrameCompleted(slot: 1)
    }

    func testBeginFrameRotatesSlots() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 3)

        XCTAssertEqual(framesInFlight.beginFrame(), 0)
        XCTAssertEqual(framesInFlight.beginFrame(), 1)
        XCTAssertEqual(framesInFlight.beginFrame(), 2)
    }

    func testSlotsWrapAfterCompletedFrames() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 3)

        let slot0 = framesInFlight.beginFrame()
        let slot1 = framesInFlight.beginFrame()
        XCTAssertEqual(slot0, 0)
        XCTAssertEqual(slot1, 1)
        framesInFlight.signalFrameCompleted(slot: slot0)
        framesInFlight.signalFrameCompleted(slot: slot1)

        XCTAssertEqual(framesInFlight.beginFrame(), 2)
        XCTAssertEqual(framesInFlight.beginFrame(), 0)
    }

    func testSingleFrameInFlightReusesSlotAfterCompletion() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 1)

        let slot = framesInFlight.beginFrame()
        XCTAssertEqual(slot, 0)
        framesInFlight.signalFrameCompleted(slot: slot)
        XCTAssertEqual(framesInFlight.beginFrame(), 0)
    }

    func testBeginFrameWaitsForCompletionSignal() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 2)
        let firstSlot = framesInFlight.beginFrame()
        _ = framesInFlight.beginFrame()

        let unblocked = expectation(description: "third beginFrame proceeds after a frame completes")
        DispatchQueue.global().async {
            _ = framesInFlight.beginFrame()
            unblocked.fulfill()
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) {
            framesInFlight.signalFrameCompleted(slot: firstSlot)
        }

        wait(for: [unblocked], timeout: 2.0)
    }

    func testOutOfOrderReleaseReturnsOnlyTheActuallyFreedSlot() {
        let framesInFlight = MetalFramesInFlight(maxFramesInFlight: 3)
        let slot0 = framesInFlight.beginFrame()
        let slot1 = framesInFlight.beginFrame()
        let slot2 = framesInFlight.beginFrame()
        XCTAssertEqual([slot0, slot1, slot2], [0, 1, 2])

        // Slot 0 and 2 still model committed GPU work. Abandoning/completing slot 1 must never make the
        // old round-robin cursor hand out in-flight slot 0.
        framesInFlight.signalFrameCompleted(slot: slot1)
        let reused = framesInFlight.beginFrame()
        XCTAssertEqual(reused, slot1)

        framesInFlight.signalFrameCompleted(slot: reused)
        framesInFlight.signalFrameCompleted(slot: slot0)
        framesInFlight.signalFrameCompleted(slot: slot2)
    }

    func testAHandlerForAFreeSlotRunsAtOnceOrWithTheNextCompletion() {
        let frames = MetalFramesInFlight(maxFramesInFlight: 1)
        let ran = NSLock()
        nonisolated(unsafe) var count = 0
        let handler: @Sendable () -> Void = { ran.withLock { count += 1 } }

        XCTAssertTrue(frames.hasFreeSlot)
        frames.whenSlotIsFree(handler)
        XCTAssertEqual(count, 1)

        let slot = frames.beginFrame()
        XCTAssertFalse(frames.hasFreeSlot)
        frames.whenSlotIsFree(handler)
        XCTAssertEqual(count, 1)
        frames.signalFrameCompleted(slot: slot)
        XCTAssertEqual(count, 2)
        XCTAssertTrue(frames.hasFreeSlot)

        frames.signalFrameCompleted(slot: frames.beginFrame())
        XCTAssertEqual(count, 2, "a handler runs once")
    }
}
