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
    /// - Important: Both settings acquire the drawable on the **main actor** via the attached
    ///   `MTKView`. Acquiring it on the *worker* via the layer's `nextDrawable()` additionally requires
    ///   the renderer to own its MSAA colour + depth attachments instead of
    ///   `MTKView.currentRenderPassDescriptor` (which bundles the drawable with those view-owned
    ///   attachments); that step is deferred — see the design notes R-plan step 3.
    var usesLateDrawableAcquisition: Bool

    private let framesInFlight: MetalFramesInFlight

    /// Slots the throttle keeps in flight; mirrors the renderer's `maxFramesInFlight`.
    var maxFramesInFlight: Int { framesInFlight.maxFramesInFlight }

    init(maxFramesInFlight: Int, usesLateDrawableAcquisition: Bool = true) {
        self.framesInFlight = MetalFramesInFlight(maxFramesInFlight: maxFramesInFlight)
        self.usesLateDrawableAcquisition = usesLateDrawableAcquisition
    }

    // MARK: Frames-in-flight slot

    /// Waits for a free frames-in-flight slot and returns its index. Every `beginSlot()` must be paired
    /// with exactly one release: either ``abandonSlot()`` (frame dropped before a committed command
    /// buffer) or the completion handler installed by ``installSlotCompletionHandler(on:gpuFrameTime:)``.
    func beginSlot() -> Int {
        framesInFlight.beginFrame()
    }

    /// Releases a slot for a frame abandoned before any command buffer was committed.
    func abandonSlot() {
        framesInFlight.signalFrameCompleted()
    }

    /// Installs the command-buffer completion handler that records GPU frame time and releases the
    /// frame's slot. Every committed live-frame command buffer must carry this so the slot is returned.
    func installSlotCompletionHandler(on commandBuffer: MTLCommandBuffer, gpuFrameTime: MetalGPUFrameTimeStore) {
        let framesInFlight = self.framesInFlight
        commandBuffer.addCompletedHandler { completedBuffer in
            gpuFrameTime.record(seconds: completedBuffer.gpuEndTime - completedBuffer.gpuStartTime)
            framesInFlight.signalFrameCompleted()
        }
    }

    // MARK: Submission policy

    /// Everything the pacer needs to submit one live raster frame, with the renderer-specific steps
    /// supplied as closures so the policy (worker-vs-main, present/commit-on-worker) lives here.
    struct SubmitRequest {
        /// The frame's command buffer (already carrying the slot-completion handler).
        let commandBuffer: MTLCommandBuffer
        /// The presentable drawable to `present` after a successful encode.
        let drawable: any CAMetalDrawable
        /// Shared frame stats box the graph nodes accumulate into (read for `frameStatus`).
        let statsBox: MetalFrameStatsBox
        /// Shared frame context (read for `pipelineFailure`).
        let context: MetalFrameContext
        /// The worker plan for the async submit path.
        let framePlan: MetalRenderWorker.FramePlan
        /// Submit asynchronously on the worker when true; synchronously (encode on worker, present on
        /// the caller thread) when false.
        let async: Bool
        /// Uploads pending mesh buffers (worker thread, before graph execution).
        let uploadBuffers: () -> Void
        /// Executes the compiled graph.
        let runGraph: () -> Void
        /// Prunes renderer caches for a successful frame (main-actor bookkeeping).
        let prune: () -> Void
        /// Finalizes + publishes stats for an async frame (called on the main-actor completion hop).
        let finalizeAsyncStats: () -> Void
        /// Host completion callback.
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
    /// - Async path: `renderWorker.submitFrameIfIdle` uploads buffers, runs the graph, and `present`s +
    ///   `commit`s **on the worker** (presentation latency is independent of main-thread busyness); the
    ///   main-actor completion prunes + finalizes stats + calls `completion`. If the worker is busy the
    ///   frame is coalesced.
    /// - Sync path: the worker encodes the graph synchronously, then this method prunes, stamps
    ///   `.rendered`, and `present`s + `commit`s from the caller thread.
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
                    request.uploadBuffers()
                    request.runGraph()
                    if context.pipelineFailure == nil {
                        statsBox.stats.usedRenderGraph = true
                        statsBox.stats.didRenderFrame = true
                        statsBox.stats.frameStatus = .rendered
                        cmd.present(request.drawable)
                        cmd.commit()
                    } else {
                        cmd.commit()
                    }
                },
                completion: {
                    if let pipelineFailure = context.pipelineFailure {
                        statsBox.stats.frameStatus = pipelineFailure
                    } else {
                        request.prune()
                    }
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
            request.uploadBuffers()
            request.runGraph()
        }
        if let pipelineFailure = context.pipelineFailure {
            statsBox.stats.frameStatus = pipelineFailure
            cmd.commit()
            return .submittedSynchronously
        }
        request.prune()
        statsBox.stats.usedRenderGraph = true
        statsBox.stats.didRenderFrame = true
        statsBox.stats.frameStatus = .rendered
        cmd.present(request.drawable)
        cmd.commit()
        return .submittedSynchronously
    }
}
