import Foundation

/// A lightweight, type-safe multicast for synchronous events: register observers with
/// ``addObserver(_:)`` and fire them all with ``send(_:)``. Each registration returns an
/// ``EventSubscription`` that removes its observer when cancelled or deallocated, so there are no
/// dangling closures.
///
/// Internal engine utility — not part of the public API. Use it for one-to-many engine hooks that
/// may have several consumers (e.g. a per-frame "did render" signal).
///
/// - Important: Thread-safe — subscribe, unsubscribe, and `send` may be called from any thread.
///   Observers run synchronously on the thread that calls ``send(_:)``, so they (and anything they
///   capture) must be safe for that thread. Capture a consumer **weakly** in its observer if you do
///   not want the source to keep it alive until the subscription is released.
final class EventSource<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var observers: [UUID: (Value) -> Void] = [:]

    init() {}

    /// Registers `observer`. The returned subscription removes it again when cancelled or when it is
    /// deallocated; hold onto it for as long as the observer should stay active.
    @discardableResult
    func addObserver(_ observer: @escaping (Value) -> Void) -> EventSubscription {
        let id = UUID()
        lock.lock()
        observers[id] = observer
        lock.unlock()

        return EventSubscription { [weak self] in
            guard let self else { return }
            self.lock.lock()
            self.observers[id] = nil
            self.lock.unlock()
        }
    }

    /// Fires every current observer. Observers are snapshotted first, so an observer that subscribes
    /// or cancels during dispatch does not mutate the set mid-iteration; such changes take effect on
    /// the next `send`.
    func send(_ value: Value) {
        lock.lock()
        let current = Array(observers.values)
        lock.unlock()

        for observer in current {
            observer(value)
        }
    }

    /// Drops every registered observer. Outstanding ``EventSubscription`` handles become no-ops on
    /// cancel. Used on host teardown to break any observer closures that captured a consumer strongly.
    func removeAllObservers() {
        lock.lock()
        observers.removeAll()
        lock.unlock()
    }

    /// Number of live observers. Intended for tests and diagnostics.
    var observerCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return observers.count
    }
}

extension EventSource where Value == Void {
    /// Convenience for `Void`-valued events.
    func send() {
        send(())
    }
}

/// A cancellable handle for an observer registered through a host subscription API (e.g.
/// ``SceneRuntime/addRenderObserver(_:)``). Removes the observer on ``cancel()`` or when
/// deallocated, so hold onto it for as long as the observer should stay active. Thread-safe and
/// idempotent.
///
/// This is the only public part of the otherwise-internal `EventSource` machinery.
public final class EventSubscription: @unchecked Sendable {
    private let lock = NSLock()
    private var onCancel: (() -> Void)?

    init(_ onCancel: @escaping () -> Void) {
        self.onCancel = onCancel
    }

    /// Removes the observer. Idempotent; subsequent calls do nothing.
    public func cancel() {
        lock.lock()
        let callback = onCancel
        onCancel = nil
        lock.unlock()
        callback?()
    }

    deinit {
        // `deinit` has exclusive access, so no lock is needed here.
        onCancel?()
    }
}
