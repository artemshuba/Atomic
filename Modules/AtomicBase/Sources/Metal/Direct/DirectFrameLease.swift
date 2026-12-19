import Foundation
import Synchronization

/// One frame's hold on a slot of its view's per-frame storage, given back exactly once: by ``abandon()``
/// before anything was committed, by ``complete()`` once the GPU is done after ``submit()``, or when a
/// lease never submitted goes away. A second notification does nothing.
final class DirectFrameLease: Sendable {
    /// The slot of the view's per-frame buffers this frame may write.
    let slot: Int

    private enum State {
        case admitted
        case submitted
        case released
    }

    private let view: UUID
    private let admission: DirectFrameAdmission
    /// Held in place, not behind a pointer: the completion handler takes it before it reads anything else.
    private let state = Mutex(State.admitted)

    init(slot: Int, view: UUID, admission: DirectFrameAdmission) {
        self.slot = slot
        self.view = view
        self.admission = admission
    }

    deinit {
        if state.withLock({ $0 }) == .admitted { admission.release(slot: slot, of: view) }
    }

    /// Hands the slot to the GPU: from here only ``complete()`` gives it back.
    @discardableResult
    func submit() -> Bool {
        move(from: .admitted, to: .submitted)
    }

    /// Gives the slot back for a frame of which nothing was committed.
    @discardableResult
    func abandon() -> Bool {
        guard move(from: .admitted, to: .released) else { return false }

        admission.release(slot: slot, of: view)
        return true
    }

    /// Gives the slot back once the GPU is done with the frame.
    @discardableResult
    func complete() -> Bool {
        guard move(from: .submitted, to: .released) else { return false }

        admission.release(slot: slot, of: view)
        return true
    }

    private func move(from old: State, to new: State) -> Bool {
        state.withLock { state in
            guard state == old else { return false }

            state = new
            return true
        }
    }
}
