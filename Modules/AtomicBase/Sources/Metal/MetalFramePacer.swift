import Foundation
import Metal
import QuartzCore

/// Owns realtime-frame pacing: the frames-in-flight throttle, drawable-acquisition timing, and the
/// worker-vs-main submission policy for the live raster path.
///
/// Before this type, `MetalRenderer.renderFrame` inlined all three concerns: it acquired a
/// frames-in-flight slot, immediately requested the drawable, then encoded and (since F10b)
/// presented/committed on the worker. The pacer centralizes that contract so `renderFrame` reduces to
/// *collect → snapshot → plan → build → pacer.submit*:
///
///   1. ``beginSlot()`` waits for a free frames-in-flight slot **first** — before any drawable request
///      — so the CPU never holds a scarce CoreAnimation drawable while also blocked on the throttle.
///   2. The caller collects, snapshots, prepares resources, plans, and *builds* the frame graph. No
///      drawable is needed for any of that.
///   3. The drawable is acquired **last**, immediately before the drawable-writing passes execute,
///      minimizing hold time (Apple's late-acquisition guidance). See ``usesLateDrawableAcquisition``.
///   4. ``submit(_:)`` runs the encode; `present` + `commit` happen on the **worker** thread for async
///      frames (presentation latency must not depend on how busy the main run loop is). Only stats
///      finalize + the frame-rendered observer notification hop back to the main actor.
///
/// - Note: The synchronous/offscreen `encodeFrame` route (`renderImage`) does not go through the
///   pacer — it has no live drawable and no frames-in-flight throttle.
@MainActor
final class MetalFramePacer {
    /// Selects when the live drawable is acquired.
    ///
    /// - `true` (default): **late acquisition** — the drawable is requested only after the frame's
    ///   snapshot, resource preparation, plan, and graph build have all succeeded, so the scarce
    ///   drawable is held for the shortest possible window. This is the default.
    /// - `false`: **eager acquisition** — the drawable is requested up front (immediately after the
    ///   frames-in-flight slot), the pre-step-3 ordering. Kept for one release as a fallback so the
    ///   behavioral change can be bisected/disabled if a host hits a regression.
    ///
    /// - Important: This flag governs *when*, not *where*. ``usesWorkerDrawableAcquisition`` governs
    ///   *where* (main actor vs. render worker). Worker-side acquisition is only reachable with late
    ///   acquisition on (the drawable must not be acquired on main before the worker body runs).
    var usesLateDrawableAcquisition: Bool

    /// Selects **where** the live drawable is acquired for async frames.
    ///
    /// - `true` (default): the drawable is acquired on the **render worker** via the layer's
    ///   `CAMetalLayer.nextDrawable()`, immediately before the drawable-writing passes execute — so it is
    ///   born on the worker and never crosses a thread boundary. Requires
    ///   ``usesLateDrawableAcquisition`` (the drawable is not touched on main).
    /// - `false`: the drawable is acquired on the **main actor** via the attached `MTKView` before the
    ///   worker body runs (the pre-item-7 behavior), then presented on the worker. Kept for one release as
    ///   a fallback so the where-change can be bisected/disabled if a host hits a regression.
    ///
    /// This only affects the async live raster path. The synchronous live path and the offscreen path
    /// always acquire on the caller thread (there is no worker frame to acquire inside).
    var usesWorkerDrawableAcquisition: Bool

    private let framesInFlight: MetalFramesInFlight

    /// Slots the throttle keeps in flight; mirrors the renderer's `maxFramesInFlight`.
    var maxFramesInFlight: Int { framesInFlight.maxFramesInFlight }

    init(
        maxFramesInFlight: Int,
        usesLateDrawableAcquisition: Bool = true,
        usesWorkerDrawableAcquisition: Bool = true
    ) {
        self.framesInFlight = MetalFramesInFlight(maxFramesInFlight: maxFramesInFlight)
        self.usesLateDrawableAcquisition = usesLateDrawableAcquisition
        self.usesWorkerDrawableAcquisition = usesWorkerDrawableAcquisition
    }

    /// Exact lower-divisor rates need a display hold to avoid alternating refresh counts. Unknown
    /// or non-divisor rates retain immediate presentation rather than guessing MetalKit's rounding.
    nonisolated static func minimumPresentationDuration(preferredFPS: Int, maximumFPS: Int,
                                                        displaySyncEnabled: Bool) -> TimeInterval? {
        guard displaySyncEnabled, preferredFPS > 0, maximumFPS > preferredFPS,
              maximumFPS % preferredFPS == 0 else { return nil }
        return 1 / Double(preferredFPS)
    }

    // MARK: Frames-in-flight slot

    /// Waits for a free frames-in-flight slot and returns its index. Every `beginSlot()` must be paired
    /// with exactly one release: either ``abandonSlot(_:)`` (frame dropped before a committed command
    /// buffer) or the completion handler installed by
    /// ``installSlotCompletionHandler(on:frameSlot:)``.
    func beginSlot() -> Int {
        framesInFlight.beginFrame()
    }

    /// Whether ``beginSlot()`` would return at once.
    var hasFreeSlot: Bool { framesInFlight.hasFreeSlot }

    /// Runs `handler` on the main thread, in a later turn, once a slot is free.
    func whenSlotIsFree(_ handler: @MainActor @escaping @Sendable () -> Void) {
        framesInFlight.whenSlotIsFree {
            DispatchQueue.main.async { MainActor.assumeIsolated(handler) }
        }
    }

    /// Releases a slot for a frame abandoned before any command buffer was committed.
    func abandonSlot(_ frameSlot: Int) {
        framesInFlight.signalFrameCompleted(slot: frameSlot)
    }

    /// Installs the command-buffer completion handler that releases the frame's slot.
    /// Frame timing belongs to the group that validates all of its GPU commands. Every committed
    /// live-frame command buffer must carry this handler so the slot is returned. Optional readback
    /// runs before slot release; scalar publication runs after release. Callbacks must remain short.
    func installSlotCompletionHandler(
        on commandBuffer: MTLCommandBuffer,
        frameSlot: Int,
        beforeSlotRelease: (@Sendable (MTLCommandBuffer) -> Void)? = nil,
        afterSlotRelease: (@Sendable () -> Void)? = nil
    ) {
        let framesInFlight = self.framesInFlight
        commandBuffer.addCompletedHandler { command in
            // Read leased buffers before the next frame can rewrite them; publish only scalar
            // observations after returning the slot. Do not rely on inter-handler ordering.
            beforeSlotRelease?(command)
            framesInFlight.signalFrameCompleted(slot: frameSlot)
            afterSlotRelease?()
        }
    }

    // MARK: Submission policy

    /// Everything the pacer needs to submit one live raster frame, with the renderer-specific steps
    /// supplied as closures so the policy (worker-vs-main, present/commit-on-worker, drawable
    /// acquisition) lives here.
    struct SubmitRequest {
        /// The frame's command buffer (already carrying the slot-completion handler).
        let commandBuffer: MTLCommandBuffer
        /// The drawable acquired on the **main actor** before submission, or `nil` when the drawable is
        /// acquired on the worker (``acquireDrawableOnWorker``).
        ///
        /// - Important: A `CAMetalDrawable` is **not** `Sendable` on this SDK; it must never cross a
        ///   thread boundary. When this is non-`nil` the drawable was acquired on main and is presented
        ///   on the worker (legal — `present`/`commit` are thread-safe), but the drawable object itself
        ///   is only *read* on the worker (its texture was already bound on main). When it is `nil` the
        ///   drawable is both acquired and used entirely inside the worker body, so it never leaves the
        ///   worker thread.
        let drawable: (any CAMetalDrawable)?
        /// Acquires the drawable **on the worker** via `CAMetalLayer.nextDrawable()`, immediately before
        /// the drawable-writing passes, and binds its texture into the frame's render-pass descriptor +
        /// context. Returns the acquired drawable to `present`, or `nil` if `nextDrawable()` returned nil
        /// (the pool was exhausted / the layer had no drawable within its timeout) or a drawable of another
        /// size than the frame's (the view was resized meanwhile). `nil` closure ⇒
        /// main-actor acquisition (``drawable`` is set). Runs strictly on the worker; the drawable it
        /// creates is used and presented in the same closure and never escapes the worker thread.
        let acquireDrawableOnWorker: (() -> (any CAMetalDrawable)?)?
        /// Shared frame stats box the graph nodes accumulate into (read for `frameStatus`).
        let statsBox: MetalFrameStatsBox
        /// Shared frame context (read for `pipelineFailure`).
        let context: MetalFrameContext
        /// The worker plan for the async submit path.
        let framePlan: MetalRenderWorker.FramePlan
        /// Submit asynchronously on the worker when true; synchronously (encode on worker, present on
        /// the caller thread) when false.
        let async: Bool
        /// The frame renders into a renderer-owned offscreen texture instead of a view drawable (the
        /// accumulated-still path): there is no drawable to acquire and nothing to present, so the
        /// synchronous path commits the rendered frame directly. Only meaningful with `async == false`.
        var rendersOffscreenTarget = false
        /// Optional immutable diagnostics captured before the worker is admitted.
        var presentationObservation: MetalPresentationObservation? = nil
        /// Watches whether frames reach the display in time, where the renderer adapts its resolution.
        var resolutionMeter: RasterResolutionMeter? = nil
        /// Seconds between the display's refreshes.
        var displayInterval: CFTimeInterval = 0
        /// Captured on main; the worker never reads mutable view/screen settings.
        var minimumPresentationDuration: TimeInterval? = nil
        /// Uploads pending mesh buffers (worker thread, before graph execution).
        let uploadBuffers: () -> Void
        /// Executes the compiled graph.
        let runGraph: () -> Void
        /// Prunes renderer caches for a successful frame (main-actor bookkeeping).
        let prune: () -> Void
        /// Finalizes + publishes stats for an async frame (called on the main-actor completion hop).
        let finalizeAsyncStats: () -> Void
        /// Marks successful encoding before commit so the GPU result group may record frame timing.
        let markEncodedFrame: () -> Void
        /// Host CPU-completion callback; the renderer joins GPU completion before notifying its host.
        let completion: @MainActor () -> Void
    }

    /// The result of a submit attempt.
    enum SubmitOutcome {
        /// Frame encoded synchronously; the caller finalizes stats via its `defer`.
        case submittedSynchronously
        /// Frame handed to the worker; the async completion publishes stats. The caller must
        /// `deferToAsyncCompletion()` on its stats token.
        case submittedAsynchronously
        /// The worker was busy and coalesced the frame; the caller reports `.skippedRendererNotReady`.
        case coalesced
    }

    /// Submits a fully-built live frame, applying the worker-vs-main policy.
    ///
    /// - Async path: `renderWorker.submitFrameIfIdle` uploads buffers, acquires the drawable on the
    ///   worker (when ``SubmitRequest/acquireDrawableOnWorker`` is set), runs the graph, and `present`s +
    ///   `commit`s **on the worker** (presentation latency is independent of main-thread busyness); the
    ///   main-actor completion prunes + finalizes stats + calls `completion`. If the worker is busy the
    ///   frame is coalesced. If worker-side `nextDrawable()` returns nil the frame is skipped: the empty
    ///   command buffer is committed (releasing the slot via its completion handler) and the status is
    ///   stamped `.skippedDrawableUnavailable`, exactly as the main path handles a nil drawable.
    /// - Sync path: the worker encodes the graph synchronously, then this method prunes, stamps
    ///   `.rendered`, and `present`s + `commit`s from the caller thread (the drawable is always
    ///   main-acquired for the sync path).
    ///
    /// In every path the command buffer is committed exactly once, releasing the frame slot via its
    /// completion handler.
    func submit(_ request: SubmitRequest, renderWorker: MetalRenderWorker) -> SubmitOutcome {
        let cmd = request.commandBuffer
        let context = request.context
        let statsBox = request.statsBox

        if request.async {
            let didSchedule = renderWorker.submitFrameIfIdle(
                for: request.framePlan,
                {
                    // Acquire the drawable on the worker: `nextDrawable()` may
                    // block and can return nil (pool exhausted). On nil, skip exactly like the main path —
                    // commit the empty buffer (its completion handler releases the slot) and stamp the
                    // status; no drawable ever crosses a thread. When acquired on main, `request.drawable`
                    // is already set and the graph's drawable texture was bound on main.
                    let presentable: (any CAMetalDrawable)?
                    if let acquireOnWorker = request.acquireDrawableOnWorker {
                        let drawableWaitStart = CACurrentMediaTime()
                        let workerDrawable = acquireOnWorker()
                        statsBox.stats.cpuWorkerDrawableWaitTimeSeconds += max(
                            0,
                            CACurrentMediaTime() - drawableWaitStart
                        )
                        guard let workerDrawable else {
                            statsBox.stats.frameStatus = .skippedDrawableUnavailable
                            cmd.commit()
                            return
                        }
                        presentable = workerDrawable
                    } else {
                        presentable = request.drawable
                    }
                    let workerEncodeStart = CACurrentMediaTime()
                    request.uploadBuffers()
                    if context.pipelineFailure == nil { request.runGraph() }
                    if context.pipelineFailure == nil, let presentable {
                        statsBox.stats.usedRenderGraph = true
                        statsBox.stats.didRenderFrame = true
                        statsBox.stats.frameStatus = .rendered
                        request.markEncodedFrame()
                        request.presentationObservation?.observe(presentable)
                        request.resolutionMeter?.observe(presentable, displayInterval: request.displayInterval)
                        if let duration = request.minimumPresentationDuration {
                            cmd.present(presentable, afterMinimumDuration: duration)
                        } else {
                            cmd.present(presentable)
                        }
                        cmd.commit()
                    } else {
                        cmd.commit()
                    }
                    statsBox.stats.cpuWorkerEncodeTimeSeconds += max(
                        0,
                        CACurrentMediaTime() - workerEncodeStart
                    )
                },
                completion: {
                    let mainCompletionStart = CACurrentMediaTime()
                    if let pipelineFailure = context.pipelineFailure {
                        statsBox.stats.frameStatus = pipelineFailure
                    } else if statsBox.stats.frameStatus == .skippedDrawableUnavailable {
                        // Worker-side acquisition failed; nothing to prune (no frame rendered).
                    } else {
                        request.prune()
                    }
                    statsBox.stats.cpuMainCompletionTimeSeconds += max(
                        0,
                        CACurrentMediaTime() - mainCompletionStart
                    )
                    request.finalizeAsyncStats()
                    request.completion()
                }
            )
            guard didSchedule else {
                cmd.commit()
                return .coalesced
            }
            return .submittedAsynchronously
        }

        renderWorker.encodeFrame(for: request.framePlan) {
            let workerEncodeStart = CACurrentMediaTime()
            request.uploadBuffers()
            if context.pipelineFailure == nil { request.runGraph() }
            statsBox.stats.cpuWorkerEncodeTimeSeconds += max(
                0,
                CACurrentMediaTime() - workerEncodeStart
            )
        }
        let mainCompletionStart = CACurrentMediaTime()
        defer {
            statsBox.stats.cpuMainCompletionTimeSeconds += max(
                0,
                CACurrentMediaTime() - mainCompletionStart
            )
        }
        if let pipelineFailure = context.pipelineFailure {
            statsBox.stats.frameStatus = pipelineFailure
            cmd.commit()
            return .submittedSynchronously
        }
        if request.rendersOffscreenTarget {
            // Offscreen-target frame (accumulated still): the graph already wrote the renderer-bound
            // offscreen texture; commit without presenting.
            request.prune()
            statsBox.stats.usedRenderGraph = true
            statsBox.stats.didRenderFrame = true
            statsBox.stats.frameStatus = .rendered
            request.markEncodedFrame()
            cmd.commit()
            return .submittedSynchronously
        }
        guard let drawable = request.drawable else {
            // The sync path always acquires the drawable on main; a nil here is a programmer error, but
            // fail safe by committing the buffer (releasing the slot) rather than presenting nothing.
            statsBox.stats.frameStatus = .skippedDrawableUnavailable
            cmd.commit()
            return .submittedSynchronously
        }
        request.prune()
        statsBox.stats.usedRenderGraph = true
        statsBox.stats.didRenderFrame = true
        statsBox.stats.frameStatus = .rendered
        request.markEncodedFrame()
        request.presentationObservation?.observe(drawable)
        if let duration = request.minimumPresentationDuration {
            cmd.present(drawable, afterMinimumDuration: duration)
        } else {
            cmd.present(drawable)
        }
        cmd.commit()
        return .submittedSynchronously
    }
}
