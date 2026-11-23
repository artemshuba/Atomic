/// Admits raster stills one at a time, in the order they ask.
///
/// A still lets the main actor go while its commands run, and every still writes the same per-frame buffer
/// slot: the next one may not encode before the GPU is done with it.
@MainActor
final class MetalStillQueue {
    private var isBusy = false
    /// Stills waiting for their turn, first come first.
    private var waiting: [CheckedContinuation<Void, Never>] = []

    /// Returns when it is the caller's turn: at once, without suspending, when no still is under way. The
    /// caller owes a ``leave()``.
    func enter() async {
        guard isBusy else {
            isBusy = true
            return
        }

        await withCheckedContinuation { waiting.append($0) }
    }

    /// Ends the caller's turn.
    func leave() {
        guard !waiting.isEmpty else {
            isBusy = false
            return
        }

        // The turn passes on: the queue stays busy, so nothing gets in ahead of the one resumed.
        waiting.removeFirst().resume()
    }
}
