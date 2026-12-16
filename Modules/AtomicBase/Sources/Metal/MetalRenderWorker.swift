// atomic-feature: renderer.off_main_rendering

import Foundation

/// Queue-backed handoff point for moving Metal frame encoding off the main actor.
///
/// The worker never talks to `MTKView`, SwiftUI/AppKit, live scene nodes, or mutable materials.
/// Callers acquire drawables, build immutable snapshots, and preload live GPU resources before
/// entering this queue; command encoding can then run from snapshot state on the worker.
final class MetalRenderWorker: @unchecked Sendable {
    struct FrameInput: Sendable {
        let snapshot: RenderFrameSnapshot
        let frameSlot: Int
        let buildsHiZPyramid: Bool
        let usesHiZVisibilityCulling: Bool

        init(
            snapshot: RenderFrameSnapshot,
            frameSlot: Int,
            buildsHiZPyramid: Bool,
            usesHiZVisibilityCulling: Bool
        ) {
            self.snapshot = snapshot
            self.frameSlot = max(0, frameSlot)
            self.buildsHiZPyramid = buildsHiZPyramid
            self.usesHiZVisibilityCulling = usesHiZVisibilityCulling
        }
    }

    struct FrameRecord: Sendable {
        let input: FrameInput
        let workerFrameIndex: UInt64
        let preparedOnWorkerQueue: Bool
    }

    struct FrameCapabilities: Sendable {
        let postProcessReady: Bool
        let hasRasterTransparentMainItems: Bool
        let hasWeightedOITPipeline: Bool
        let usesMSAA: Bool

        init(
            postProcessReady: Bool,
            hasRasterTransparentMainItems: Bool,
            hasWeightedOITPipeline: Bool,
            usesMSAA: Bool
        ) {
            self.postProcessReady = postProcessReady
            self.hasRasterTransparentMainItems = hasRasterTransparentMainItems
            self.hasWeightedOITPipeline = hasWeightedOITPipeline
            self.usesMSAA = usesMSAA
        }
    }

    struct FramePlan: Sendable {
        let frame: FrameRecord
        let usesMSAA: Bool
        let sceneColorActive: Bool
        let wantsRefractionSplit: Bool
        let wantsWeightedOIT: Bool
        let runsHiZPyramid: Bool
        let runsHiZVisibility: Bool
        let needsHiZDepthSource: Bool
        let preparedOnWorkerQueue: Bool
    }

    let maxFramesInFlight: Int

    private let serialQueue: DispatchQueue
    private let queueSpecificKey = DispatchSpecificKey<Bool>()
    private let asyncStateLock = NSLock()
    private var nextFrameIndex: UInt64 = 0
    private var asyncFrameInFlight = false
    /// The admitted asynchronous job, kept so the main thread can finish it early
    /// (``finishInFlightFrameNow()``).
    private var inFlightJob: AsyncWorkerJob?

    private final class WorkerJob<T>: @unchecked Sendable {
        private let body: () -> T
        private let semaphore = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var result: T?

        init(_ body: @escaping () -> T) {
            self.body = body
        }

        func perform() {
            let value = body()
            lock.lock()
            result = value
            lock.unlock()
            semaphore.signal()
        }

        func wait() -> T {
            semaphore.wait()
            lock.lock()
            defer { lock.unlock() }
            // perform() publishes under this lock before signaling the semaphore. A generic
            // Optional result is stored as .some(nil), so nil remains a valid returned payload.
            guard let result else { preconditionFailure("Worker signaled before publishing its result") }
            return result
        }
    }

    private final class AsyncWorkerJob: @unchecked Sendable {
        private let body: () -> Void
        private let completion: () -> Void
        private let didFinishOnMain: () -> Void

        init(
            body: @escaping () -> Void,
            completion: @escaping () -> Void,
            didFinishOnMain: @escaping () -> Void
        ) {
            self.body = body
            self.completion = completion
            self.didFinishOnMain = didFinishOnMain
        }

        /// Whether the main-thread completion already ran. Read and written on the main thread only.
        private var mainCompletionRan = false

        func perform() {
            body()
            DispatchQueue.main.async { [self] in
                MainActor.assumeIsolated { runMainCompletionIfPending() }
            }
        }

        /// Runs the main-thread completion unless it already ran: from the main-queue hop after the
        /// body, or earlier from ``MetalRenderWorker/finishInFlightFrameNow()`` once the body is done.
        @MainActor
        func runMainCompletionIfPending() {
            guard !mainCompletionRan else { return }
            mainCompletionRan = true
            defer { didFinishOnMain() }
            completion()
        }
    }

    /// Runs on the main thread after an asynchronous frame's completion, with the worker free for the next one.
    @MainActor var idleHandler: (() -> Void)?

    init(maxFramesInFlight: Int, label: String = "Atomic.MetalRenderWorker") {
        self.maxFramesInFlight = max(1, maxFramesInFlight)
        self.serialQueue = DispatchQueue(label: label, qos: .userInteractive)
        serialQueue.setSpecific(key: queueSpecificKey, value: true)
    }

    /// Records a frame handoff on the worker queue without scheduling encoding yet.
    ///
    /// Keeping this synchronous lets the current live renderer preserve command-buffer ordering while
    /// tests and source guards verify that the worker boundary is snapshot-only. The mutable frame
    /// counter is already worker-owned; graph/pass encoding moves to the same queue in a later step.
    func beginFrame(_ input: FrameInput) -> FrameRecord {
        runOnWorkerQueue { [self] in
            let frameIndex = self.nextFrameIndex
            self.nextFrameIndex &+= 1
            return FrameRecord(
                input: input,
                workerFrameIndex: frameIndex,
                preparedOnWorkerQueue: self.isOnWorkerQueue
            )
        }
    }

    private var isOnWorkerQueue: Bool {
        DispatchQueue.getSpecific(key: queueSpecificKey) == true
    }

    var hasAsyncFrameInFlight: Bool {
        asyncStateLock.lock()
        defer { asyncStateLock.unlock() }
        return asyncFrameInFlight
    }

    /// Waits until every encoding job already submitted to the serial worker queue has finished.
    ///
    /// Runtime renderer reconfiguration uses this as a short CPU-side barrier before replacing
    /// pipelines or attachment state that an asynchronous frame may still be reading. It does not
    /// wait for GPU completion: once command encoding returns, Metal retains the resources referenced
    /// by the command buffer. Calling it while already on the worker queue is a no-op through
    /// ``runOnWorkerQueue`` and therefore cannot self-deadlock.
    func waitUntilIdleEncoding() {
        runOnWorkerQueue {}
    }

    private func runOnWorkerQueue<T>(_ body: @escaping () -> T) -> T {
        if isOnWorkerQueue {
            return body()
        }
        let job = WorkerJob(body)
        serialQueue.async {
            job.perform()
        }
        return job.wait()
    }

    /// Freezes per-frame raster orchestration decisions behind the worker boundary.
    ///
    /// The caller still owns concrete Metal resources and pass objects. This plan intentionally stores
    /// only booleans and immutable frame input, so it can later be produced on the worker before graph
    /// encoding without touching public renderer state.
    func makeFramePlan(for frame: FrameRecord, capabilities: FrameCapabilities) -> FramePlan {
        runOnWorkerQueue { [self] in
            let sceneColorActive = capabilities.postProcessReady
            let wantsRefractionSplit = capabilities.postProcessReady && capabilities.hasRasterTransparentMainItems
            let wantsWeightedOIT = wantsRefractionSplit && capabilities.hasWeightedOITPipeline
            let runsHiZPyramid = frame.input.buildsHiZPyramid || frame.input.usesHiZVisibilityCulling
            let runsHiZVisibility = frame.input.usesHiZVisibilityCulling

            return FramePlan(
                frame: frame,
                usesMSAA: capabilities.usesMSAA,
                sceneColorActive: sceneColorActive,
                wantsRefractionSplit: wantsRefractionSplit,
                wantsWeightedOIT: wantsWeightedOIT,
                runsHiZPyramid: runsHiZPyramid,
                runsHiZVisibility: runsHiZVisibility,
                needsHiZDepthSource: runsHiZPyramid,
                preparedOnWorkerQueue: self.isOnWorkerQueue
            )
        }
    }

    /// Executes snapshot-backed Metal command encoding on the worker queue.
    ///
    /// This remains synchronous while the renderer migrates: it preserves command-buffer lifetime,
    /// drawable presentation order, and the existing public `Renderer.render` contract, but removes the
    /// actual pass/graph encoding work from the caller thread once all live resource preparation has
    /// completed.
    func encodeFrame<T>(for plan: FramePlan, _ body: @escaping () -> T) -> T {
        runOnWorkerQueue(body)
    }

    /// Schedules snapshot-backed encoding asynchronously when the worker is idle.
    ///
    /// Future render-loop integration uses this to keep at most one encoded-but-not-yet-finished frame
    /// in flight through this worker. If the previous worker frame is still encoding, the caller should
    /// skip/coalesce the new request instead of starting a second pass over the same renderer-owned
    /// caches and pass objects.
    @discardableResult
    func submitFrameIfIdle(
        for plan: FramePlan,
        _ body: @escaping () -> Void,
        completion: @escaping () -> Void
    ) -> Bool {
        asyncStateLock.lock()
        guard !asyncFrameInFlight else {
            asyncStateLock.unlock()
            return false
        }
        asyncFrameInFlight = true
        asyncStateLock.unlock()

        let job = AsyncWorkerJob(
            body: body,
            completion: completion,
            didFinishOnMain: { [self] in
                asyncStateLock.lock()
                asyncFrameInFlight = false
                inFlightJob = nil
                asyncStateLock.unlock()
                MainActor.assumeIsolated { idleHandler?() }
            }
        )
        asyncStateLock.lock()
        inFlightJob = job
        asyncStateLock.unlock()
        serialQueue.async {
            job.perform()
        }
        return true
    }

    /// Waits for the admitted asynchronous frame's encoding to finish, then runs its main-thread
    /// completion now instead of on a later main-queue turn, so the caller can admit its next frame
    /// at once. The main-queue hop scheduled by the job then does nothing. Completions therefore still
    /// run on the main thread, once, in submission order, before the next frame is prepared.
    @MainActor
    func finishInFlightFrameNow() {
        waitUntilIdleEncoding()
        asyncStateLock.lock()
        let job = inFlightJob
        asyncStateLock.unlock()
        job?.runMainCompletionIfPending()
    }
}
