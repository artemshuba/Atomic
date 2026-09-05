import Foundation
import Metal
import QuartzCore

/// Immutable per-submission policy. Tests inject a failure after a real command completes safely;
/// production always inspects Metal's terminal status and error before accepting its output.
struct MetalCommandCompletionPolicy: Sendable {
    var failureOverride: (@Sendable (_ stage: String) -> RenderFailure?)?

    func failure(for command: MTLCommandBuffer, stage: String) -> RenderFailure? {
        if let failure = Self.failure(status: command.status, error: command.error, stage: stage) {
            return failure
        }
        return failureOverride?(stage)
    }

    static func failure(status: MTLCommandBufferStatus, error: Error?, stage: String) -> RenderFailure? {
        guard status == .completed, error == nil else {
            let cause = error as NSError?
            return RenderFailure(stage: stage,
                message: cause?.localizedDescription ?? "Metal command did not complete successfully (status \(status.rawValue)).",
                domain: cause?.domain, code: cause?.code)
        }
        return nil
    }
}

/// Joins all command results without retaining their Metal resources after completion. Registration
/// finishes before any command commits; CPU completion registers the main-actor notification only
/// after it stops writing frame state. The lock protects callback results, not renderer/pass objects.
final class MetalCommandCompletionGroup: @unchecked Sendable {
    private let group = DispatchGroup()
    private let lock = NSLock()
    private var failures: [Int: RenderFailure] = [:]
    private var remaining: Int
    private var encodedFrame = false
    private var gpuSeconds: Double = 0
    private var completedAt: CFTimeInterval = 0

    init(commands: [(MTLCommandBuffer, String)], policy: MetalCommandCompletionPolicy,
         gpuFrameTime: MetalGPUFrameTimeStore? = nil) {
        remaining = commands.count
        // Publish initialized state through the same lock the foreign Metal callback acquires.
        // Failed/skipped frames never call markEncodedFrame, so that method cannot be the only
        // publication fence. Capture the lock itself to avoid reading self before acquiring it.
        let completionLock = lock
        completionLock.lock()
        defer { completionLock.unlock() }
        for (index, entry) in commands.enumerated() {
            let (command, stage) = entry
            group.enter()
            command.addCompletedHandler { [self, completionLock] completed in
                let failure = policy.failure(for: completed, stage: stage)
                let timestamp = CACurrentMediaTime()
                completionLock.lock()
                if let failure { failures[index] = failure }
                gpuSeconds += max(0, completed.gpuEndTime - completed.gpuStartTime)
                completedAt = max(completedAt, timestamp)
                remaining -= 1
                if remaining == 0, encodedFrame, failures.isEmpty {
                    // A frame-local sum cannot leak a successful PT image span into the next frame
                    // when its chrome command fails. Skipped/failed frames do not advance cadence.
                    gpuFrameTime?.record(seconds: gpuSeconds, completedAt: completedAt)
                }
                completionLock.unlock()
                group.leave()
            }
        }
    }

    /// Called after successful encoding and before committing any command in the frame.
    func markEncodedFrame() {
        lock.lock()
        encodedFrame = true
        lock.unlock()
    }

    func notify(_ completion: @MainActor @escaping @Sendable (RenderFailure?) -> Void) {
        group.notify(queue: .main) { [self] in
            lock.lock()
            let failure = failures.keys.min().flatMap { failures[$0] }
            lock.unlock()
            // DispatchGroup.notify targets the main queue explicitly.
            MainActor.assumeIsolated { completion(failure) }
        }
    }
}
