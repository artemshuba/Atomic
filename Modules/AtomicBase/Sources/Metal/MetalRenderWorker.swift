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
        let usesHiZVisibilityCulling: Bool

        init(
            snapshot: RenderFrameSnapshot,
            frameSlot: Int,
            usesRenderGraph: Bool,
            usesHiZVisibilityCulling: Bool
        ) {
            self.snapshot = snapshot
            self.frameSlot = max(0, frameSlot)
            self.usesRenderGraph = usesRenderGraph
            self.usesHiZVisibilityCulling = usesHiZVisibilityCulling
        }
    }

    struct FrameRecord: Sendable {
        let input: FrameInput
        let workerFrameIndex: UInt64
    }

    let maxFramesInFlight: Int

    private let serialQueue: DispatchQueue
    private let lock = NSLock()
    private var nextFrameIndex: UInt64 = 0

    init(maxFramesInFlight: Int, label: String = "Atomic.MetalRenderWorker") {
        self.maxFramesInFlight = max(1, maxFramesInFlight)
        self.serialQueue = DispatchQueue(label: label, qos: .userInteractive)
    }

    /// Records a frame handoff without scheduling encoding yet.
    ///
    /// Keeping this synchronous lets the current live renderer preserve command-buffer ordering while
    /// tests and source guards verify that the worker boundary is snapshot-only. The queue becomes the
    /// execution target when graph encoding moves off-main.
    func beginFrame(_ input: FrameInput) -> FrameRecord {
        lock.lock()
        defer { lock.unlock() }

        let frameIndex = nextFrameIndex
        nextFrameIndex &+= 1
        return FrameRecord(input: input, workerFrameIndex: frameIndex)
    }
}
