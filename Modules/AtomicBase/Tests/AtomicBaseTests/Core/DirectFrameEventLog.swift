import Foundation
import Synchronization
@testable import AtomicBase

/// Collects a direct view's events from whatever thread they come on.
final class DirectFrameEventLog: Sendable {
    /// An event, when it came and whether that was on the main thread.
    struct Entry: Sendable {
        let event: DirectFrameEvent
        let time: TimeInterval
        let isOnMainThread: Bool
    }

    private let storage = Mutex<[Entry]>([])

    var entries: [Entry] { storage.withLock { $0 } }

    var submitted: [DirectFrameRecord] {
        entries.compactMap { if case .submitted(let record) = $0.event { record } else { nil } }
    }

    var completed: [(frameID: UInt64, failure: RenderFailure?)] {
        entries.compactMap { if case .completed(let id, let failure) = $0.event { (id, failure) } else { nil } }
    }

    var presentations: [RenderPresentationSample] {
        entries.compactMap { if case .presentation(let sample) = $0.event { sample } else { nil } }
    }

    var postponements: [DirectFramePostponement] {
        entries.compactMap { if case .postponed(let reason) = $0.event { reason } else { nil } }
    }

    var failures: [RenderFailure] {
        entries.compactMap { if case .failed(let failure) = $0.event { failure } else { nil } }
    }

    func record(_ event: DirectFrameEvent) {
        let entry = Entry(event: event, time: ProcessInfo.processInfo.systemUptime, isOnMainThread: Thread.isMainThread)
        storage.withLock { $0.append(entry) }
    }
}
