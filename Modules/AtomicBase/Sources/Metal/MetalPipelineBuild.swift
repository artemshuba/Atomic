import Foundation
import Synchronization

/// Builds pipelines: steps run side by side on as many threads as take part, started in their order, then
/// one last step runs on the thread that finished them.
///
/// Whoever waits helps: a synchronous caller takes steps itself instead of only blocking for them.
final class MetalPipelineBuild: Sendable {
    typealias Step = @Sendable () throws -> Void

    private struct State {
        var nextStep = 0
        var finishedSteps = 0
        var isFinished = false
        var error: (any Error)?
        var waiters: [CheckedContinuation<Void, Never>] = []
    }

    private let steps: [Step]
    private let lastStep: Step
    private let state = Mutex(State())
    /// Left once, when the last step finishes.
    private let finished = DispatchGroup()

    /// - Parameter lastStep: runs alone once all of `steps` have: for what reads their results.
    init(steps: [Step], lastStep: @escaping Step) {
        self.steps = steps
        self.lastStep = lastStep
        finished.enter()
    }

    var isFinished: Bool {
        state.withLock { $0.isFinished }
    }

    /// The first error a step threw.
    var error: (any Error)? {
        state.withLock { $0.error }
    }

    /// Starts building on background threads and returns at once.
    func start(qos: DispatchQoS.QoSClass) {
        let threads = max(2, ProcessInfo.processInfo.activeProcessorCount - 2)
        let queue = DispatchQueue.global(qos: qos)
        for _ in 0..<min(threads, steps.count) {
            queue.async { self.takeSteps() }
        }
    }

    /// Builds what is left on this thread and returns when every step, wherever it runs, is done.
    func finishNow() {
        takeSteps()
        finished.wait()
    }

    /// Returns when every step is done, without blocking a thread.
    func wait() async {
        await withCheckedContinuation { continuation in
            let isFinished = state.withLock { state in
                if state.isFinished { return true }
                state.waiters.append(continuation)
                return false
            }
            if isFinished {
                continuation.resume()
            }
        }
    }

    private func takeSteps() {
        while let step = state.withLock({ state -> Int? in
            guard state.nextStep < steps.count else { return nil }
            defer { state.nextStep += 1 }
            return state.nextStep
        }) {
            let error: (any Error)?
            do {
                try steps[step]()
                error = nil
            } catch let failure {
                error = failure
            }

            let isLast = state.withLock { state in
                state.finishedSteps += 1
                state.error = state.error ?? error
                return state.finishedSteps == steps.count
            }
            // One thread gets past this: the one that finished the last of the steps.
            guard isLast else { continue }
            finish()
        }
    }

    private func finish() {
        var lastError: (any Error)?
        if error == nil {
            do {
                try lastStep()
            } catch {
                lastError = error
            }
        }

        let waiters = state.withLock { state in
            state.error = state.error ?? lastError
            state.isFinished = true
            defer { state.waiters = [] }
            return state.waiters
        }
        finished.leave()
        for waiter in waiters {
            waiter.resume()
        }
    }
}
