import Foundation

/// Coordinates CPU-written per-frame GPU resources across frames in flight.
///
/// The CPU must not rewrite a per-frame buffer while the GPU may still read it for an
/// earlier in-flight frame. `beginFrame()` blocks until a frame slot is free and returns
/// the slot index to use for per-frame resources. Exactly one `signalFrameCompleted(slot:)`
/// must follow every `beginFrame()`: from the command buffer completion handler after
/// commit, or directly if the frame is abandoned before commit.
final class MetalFramesInFlight: @unchecked Sendable {
    let maxFramesInFlight: Int

    private let semaphore: DispatchSemaphore
    private let slotLock = NSLock()
    private var freeSlots: [Int]
    private var leasedSlots: Set<Int> = []
    /// Runs once the next slot is free.
    private var freeSlotHandler: (@Sendable () -> Void)?

    init(maxFramesInFlight: Int = 3) {
        precondition(maxFramesInFlight > 0)
        self.maxFramesInFlight = maxFramesInFlight
        self.semaphore = DispatchSemaphore(value: maxFramesInFlight)
        self.freeSlots = Array(0..<maxFramesInFlight)
    }

    deinit {
        // DispatchSemaphore traps on deallocation below its initial value; rebalance
        // for frames that never signaled (for example a renderer torn down mid-flight).
        for _ in 0..<leasedSlots.count {
            semaphore.signal()
        }
    }

    func beginFrame() -> Int {
        semaphore.wait()
        return leaseAvailableSlot()
    }

    /// Nonblocking admission for interactive surfaces. A rejected request owns no lease and
    /// must retry later; accepted slots have the same exactly-once release rule as beginFrame().
    func tryBeginFrame() -> Int? {
        guard semaphore.wait(timeout: .now()) == .success else { return nil }
        return leaseAvailableSlot()
    }

    /// Whether ``beginFrame()`` would return at once. Only a caller that begins every frame may rely on it staying so.
    var hasFreeSlot: Bool {
        slotLock.withLock { !freeSlots.isEmpty }
    }

    /// Runs `handler` once a slot is free: at once if one is, else when the next frame completes, on the thread that
    /// completes it. A later call replaces a handler still waiting.
    func whenSlotIsFree(_ handler: @escaping @Sendable () -> Void) {
        let isFree = slotLock.withLock {
            if freeSlots.isEmpty { freeSlotHandler = handler }
            return !freeSlots.isEmpty
        }
        if isFree { handler() }
    }

    private func leaseAvailableSlot() -> Int {
        slotLock.lock()
        defer { slotLock.unlock() }

        precondition(!freeSlots.isEmpty, "semaphore admitted a frame without a free resource slot")
        let slot = freeSlots.removeFirst()
        precondition(leasedSlots.insert(slot).inserted, "frame slot was leased twice")
        return slot
    }

    func signalFrameCompleted(slot: Int) {
        slotLock.lock()
        let wasLeased = leasedSlots.remove(slot) != nil
        if wasLeased {
            freeSlots.append(slot)
        }
        let handler = freeSlotHandler
        freeSlotHandler = nil
        slotLock.unlock()
        precondition(wasLeased, "frame slot \(slot) was completed or abandoned twice")
        semaphore.signal()
        handler?()
    }
}
