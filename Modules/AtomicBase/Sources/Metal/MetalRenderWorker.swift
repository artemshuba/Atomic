import Foundation

/// Queue-backed handoff point for moving Metal frame encoding off the main actor.
///
/// The first step is intentionally behavior-preserving: `MetalRenderer` still encodes commands on
/// the caller, but each raster frame is represented by a `FrameInput` made only from immutable
/// snapshots and per-frame options. Future steps can move graph/pass execution behind this boundary
/// without teaching the worker about `MTKView`, SwiftUI/AppKit, live scene nodes, or mutable
/// materials.
final class MetalRenderWorker: @unchecked Sendable {
    struct FrameInput: Sendable {
        let snapshot: RenderFrameSnapshot
        let frameSlot: Int
        let usesRenderGraph: Bool
        let buildsHiZPyramid: Bool
        let usesHiZVisibilityCulling: Bool

        init(
            snapshot: RenderFrameSnapshot,
            frameSlot: Int,
            usesRenderGraph: Bool,
            buildsHiZPyramid: Bool,
            usesHiZVisibilityCulling: Bool
        ) {
            self.snapshot = snapshot
            self.frameSlot = max(0, frameSlot)
            self.usesRenderGraph = usesRenderGraph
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
        let usesRenderGraph: Bool
        let usesMSAA: Bool
        let sceneColorActive: Bool
        let wantsRefractionSplit: Bool
        let wantsWeightedOIT: Bool
        let allocatesClassicSceneColorTarget: Bool
        let allocatesClassicRefractionSourceTarget: Bool
        let allocatesClassicWeightedOITTargets: Bool
        let runsHiZPyramid: Bool
        let runsHiZVisibility: Bool
        let needsHiZDepthSource: Bool
        let preparedOnWorkerQueue: Bool
    }

    let maxFramesInFlight: Int

    private let serialQueue: DispatchQueue
    private let queueSpecificKey = DispatchSpecificKey<Bool>()
    private var nextFrameIndex: UInt64 = 0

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
        runOnWorkerQueue {
            let frameIndex = nextFrameIndex
            nextFrameIndex &+= 1
            return FrameRecord(
                input: input,
                workerFrameIndex: frameIndex,
                preparedOnWorkerQueue: isOnWorkerQueue
            )
        }
    }

    private var isOnWorkerQueue: Bool {
        DispatchQueue.getSpecific(key: queueSpecificKey) == true
    }

    private func runOnWorkerQueue<T>(_ body: () throws -> T) rethrows -> T {
        if isOnWorkerQueue {
            return try body()
        }
        return try serialQueue.sync(execute: body)
    }

    /// Freezes per-frame raster orchestration decisions behind the worker boundary.
    ///
    /// The caller still owns concrete Metal resources and pass objects. This plan intentionally stores
    /// only booleans and immutable frame input, so it can later be produced on the worker before graph
    /// encoding without touching public renderer state.
    func makeFramePlan(for frame: FrameRecord, capabilities: FrameCapabilities) -> FramePlan {
        runOnWorkerQueue {
            let usesRenderGraph = frame.input.usesRenderGraph
            let sceneColorActive = capabilities.postProcessReady
            let wantsRefractionSplit = capabilities.postProcessReady && capabilities.hasRasterTransparentMainItems
            let wantsWeightedOIT = wantsRefractionSplit && capabilities.hasWeightedOITPipeline
            let runsHiZPyramid = (frame.input.buildsHiZPyramid || frame.input.usesHiZVisibilityCulling)
                && usesRenderGraph
            let runsHiZVisibility = frame.input.usesHiZVisibilityCulling && usesRenderGraph

            return FramePlan(
                frame: frame,
                usesRenderGraph: usesRenderGraph,
                usesMSAA: capabilities.usesMSAA,
                sceneColorActive: sceneColorActive,
                wantsRefractionSplit: wantsRefractionSplit,
                wantsWeightedOIT: wantsWeightedOIT,
                allocatesClassicSceneColorTarget: capabilities.postProcessReady && !usesRenderGraph,
                allocatesClassicRefractionSourceTarget: capabilities.hasRasterTransparentMainItems && !usesRenderGraph,
                allocatesClassicWeightedOITTargets: capabilities.hasRasterTransparentMainItems && !usesRenderGraph,
                runsHiZPyramid: runsHiZPyramid,
                runsHiZVisibility: runsHiZVisibility,
                needsHiZDepthSource: runsHiZPyramid,
                preparedOnWorkerQueue: isOnWorkerQueue
            )
        }
    }
}
