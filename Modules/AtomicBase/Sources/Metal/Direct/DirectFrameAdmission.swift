import Foundation
import QuartzCore

/// Shares the device's frames in flight among the direct views of one renderer, without ever waiting.
///
/// A view asks once per refresh. It may hold ``viewLimit`` leases, all views together ``capacity``. When
/// frames are short, a view that was turned away goes before one that was not, so a fast view cannot
/// starve a slow one. A turn is kept only while its view keeps asking: one that stopped (hidden, its
/// display asleep) holds nobody up after ``turnLifetime``.
final class DirectFrameAdmission: @unchecked Sendable {
    /// Leases one view may hold at once.
    let viewLimit: Int
    /// Leases all views together may hold at once.
    let capacity: Int

    /// Seconds a view that was turned away keeps its turn without asking again: a dozen refreshes at 120 Hz.
    static let turnLifetime: TimeInterval = 0.1

    /// A view turned away, and when it last asked.
    private struct Waiter {
        let view: UUID
        var askedAt: TimeInterval
    }

    private let lock = NSLock()
    private let now: @Sendable () -> TimeInterval
    /// Slots leased, by view.
    private var leasedSlots: [UUID: Set<Int>] = [:]
    /// Views turned away, longest waiting first.
    private var waiters: [Waiter] = []

    init(viewLimit: Int = 2, capacity: Int = 4,
         now: @escaping @Sendable () -> TimeInterval = { CACurrentMediaTime() }) {
        precondition(viewLimit > 0 && capacity > 0)
        self.viewLimit = viewLimit
        self.capacity = capacity
        self.now = now
    }

    /// Leases outstanding for all views.
    var leaseCount: Int {
        lock.withLock { leasedSlots.values.reduce(0) { $0 + $1.count } }
    }

    /// Leases outstanding for `view`.
    func leaseCount(of view: UUID) -> Int {
        lock.withLock { leasedSlots[view]?.count ?? 0 }
    }

    /// A lease on one of `view`'s slots, or nil at once when none is to be had now; the view then has its turn kept.
    func tryBegin(view: UUID) -> DirectFrameLease? {
        let slot: Int? = lock.withLock {
            let time = now()
            let ownSlots = leasedSlots[view] ?? []
            waiters.removeAll { time - $0.askedAt > Self.turnLifetime && $0.view != view }

            // A view at its own limit waits for its own frames: it takes no turn from the others.
            guard ownSlots.count < viewLimit else {
                waiters.removeAll { $0.view == view }
                return nil
            }

            let free = capacity - leasedSlots.values.reduce(0) { $0 + $1.count }
            let turn = waiters.firstIndex { $0.view == view }
            guard free > turn ?? waiters.count else {
                if let turn {
                    waiters[turn].askedAt = time
                } else {
                    waiters.append(Waiter(view: view, askedAt: time))
                }
                return nil
            }

            if let turn { waiters.remove(at: turn) }
            let slot = (0..<viewLimit).first { !ownSlots.contains($0) }
            if let slot { leasedSlots[view, default: []].insert(slot) }
            return slot
        }
        return slot.map { DirectFrameLease(slot: $0, view: view, admission: self) }
    }

    /// Gives up `view`'s turn. Its outstanding leases stay with their frames.
    func cancelTurn(of view: UUID) {
        lock.withLock { waiters.removeAll { $0.view == view } }
    }

    /// Takes back a slot; only its ``DirectFrameLease`` calls this, once.
    func release(slot: Int, of view: UUID) {
        lock.withLock {
            let wasLeased = leasedSlots[view]?.remove(slot) != nil
            assert(wasLeased, "slot \(slot) of a direct view was released twice")
            if leasedSlots[view]?.isEmpty == true { leasedSlots[view] = nil }
        }
    }
}
