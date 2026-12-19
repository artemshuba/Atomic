import Synchronization
import XCTest
@testable import AtomicBase

/// The sharing of frames in flight among direct views (Photon P1b): bounds, turns and exactly-once release.
final class DirectFrameAdmissionTests: XCTestCase {
    /// A clock the test moves.
    private final class Clock: Sendable {
        let time = Mutex<TimeInterval>(0)

        func advance(by seconds: TimeInterval) {
            time.withLock { $0 += seconds }
        }
    }

    private let clock = Clock()

    private func makeAdmission(viewLimit: Int = 2, capacity: Int) -> DirectFrameAdmission {
        DirectFrameAdmission(viewLimit: viewLimit, capacity: capacity) { [clock] in clock.time.withLock { $0 } }
    }

    func testAViewHoldsItsOwnDistinctSlotsUpToItsLimit() throws {
        let admission = makeAdmission(capacity: 4)
        let (a, b) = (UUID(), UUID())

        let first = try XCTUnwrap(admission.tryBegin(view: a))
        let second = try XCTUnwrap(admission.tryBegin(view: a))
        XCTAssertEqual([first.slot, second.slot], [0, 1])
        XCTAssertNil(admission.tryBegin(view: a), "the view's limit")
        let other = try XCTUnwrap(admission.tryBegin(view: b), "a view at its limit holds up no other")
        XCTAssertEqual(other.slot, 0, "each view has slots of its own")

        first.abandon()
        XCTAssertEqual(try XCTUnwrap(admission.tryBegin(view: a)).slot, 0, "the freed slot is the one reused")
    }

    func testEveryLeaseIsReleasedOnceWhateverIsNotifiedTwice() throws {
        let admission = makeAdmission(capacity: 2)
        let view = UUID()

        let completed = try XCTUnwrap(admission.tryBegin(view: view))
        XCTAssertFalse(completed.complete(), "nothing was submitted")
        XCTAssertTrue(completed.submit())
        XCTAssertFalse(completed.abandon(), "a submitted frame belongs to the GPU")
        XCTAssertEqual(admission.leaseCount, 1)
        XCTAssertTrue(completed.complete())
        XCTAssertFalse(completed.complete())
        XCTAssertEqual(admission.leaseCount, 0)

        let abandoned = try XCTUnwrap(admission.tryBegin(view: view))
        XCTAssertTrue(abandoned.abandon())
        XCTAssertFalse(abandoned.abandon())
        XCTAssertFalse(abandoned.submit())
        XCTAssertEqual(admission.leaseCount, 0)

        autoreleasepool { _ = admission.tryBegin(view: view) }
        XCTAssertEqual(admission.leaseCount, 0, "a lease dropped unsubmitted gives its slot back")
    }

    func testViewsTurnedAwayTakeTurnsAheadOfAFasterOne() throws {
        let admission = makeAdmission(capacity: 2)
        let (fast, slow, third) = (UUID(), UUID(), UUID())
        var held = [try XCTUnwrap(admission.tryBegin(view: fast)), try XCTUnwrap(admission.tryBegin(view: fast))]
        XCTAssertNil(admission.tryBegin(view: slow))
        XCTAssertNil(admission.tryBegin(view: third))

        held.removeFirst().abandon()
        XCTAssertNil(admission.tryBegin(view: fast), "the freed slot is another's turn")
        XCTAssertNil(admission.tryBegin(view: third), "in the order they were turned away")
        let slowLease = try XCTUnwrap(admission.tryBegin(view: slow))

        held.removeFirst().abandon()
        XCTAssertNotNil(admission.tryBegin(view: third))
        slowLease.abandon()
        XCTAssertNotNil(admission.tryBegin(view: fast), "and the fast view has its own turn after them")
    }

    func testAWaiterThatLeftOrStoppedAskingHoldsNobodyUp() throws {
        let admission = makeAdmission(capacity: 1)
        let (a, hidden, b) = (UUID(), UUID(), UUID())

        let first = try XCTUnwrap(admission.tryBegin(view: a))
        XCTAssertNil(admission.tryBegin(view: hidden))
        admission.cancelTurn(of: hidden)
        first.abandon()
        let second = try XCTUnwrap(admission.tryBegin(view: b), "a cancelled turn is gone at once")

        XCTAssertNil(admission.tryBegin(view: hidden))
        second.abandon()
        XCTAssertNil(admission.tryBegin(view: a))
        clock.advance(by: DirectFrameAdmission.turnLifetime * 1.5)
        XCTAssertNotNil(admission.tryBegin(view: a), "a view that stopped asking loses its turn")
    }
}
