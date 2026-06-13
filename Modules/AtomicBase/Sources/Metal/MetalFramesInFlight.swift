import Foundation

/// Coordinates CPU-written per-frame GPU resources across frames in flight.
///
/// The CPU must not rewrite a per-frame buffer while the GPU may still read it for an
/// earlier in-flight frame. `beginFrame()` blocks until a frame slot is free and returns
/// the slot index to use for per-frame resources. Exactly one `signalFrameCompleted()`
/// must follow every `beginFrame()`: from the command buffer completion handler after
/// commit, or directly if the frame is abandoned before commit.
final class MetalFramesInFlight: @unchecked Sendable {
    let maxFramesInFlight: Int

    private let semaphore: DispatchSemaphore
    private let slotLock = NSLock()
    private var nextSlot = 0
    private var outstandingFrames = 0

    init(maxFramesInFlight: Int = 3) {
        precondition(maxFramesInFlight > 0)
        self.maxFramesInFlight = maxFramesInFlight
        self.semaphore = DispatchSemaphore(value: maxFramesInFlight)
    }

    deinit {
        // DispatchSemaphore traps on deallocation below its initial value; rebalance
        // for frames that never signaled (for example a renderer torn down mid-flight).
        for _ in 0..<outstandingFrames {
            semaphore.signal()
        }
    }

    func beginFrame() -> Int {
        semaphore.wait()
        slotLock.lock()
        defer { slotLock.unlock() }

        outstandingFrames += 1
        let slot = nextSlot
        nextSlot = (nextSlot + 1) % maxFramesInFlight
        return slot
    }

    func signalFrameCompleted() {
        slotLock.lock()
        outstandingFrames -= 1
        slotLock.unlock()
        semaphore.signal()
    }
}
