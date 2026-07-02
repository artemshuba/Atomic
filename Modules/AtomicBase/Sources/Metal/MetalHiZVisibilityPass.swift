import Foundation
import Metal

/// Per-candidate GPU bitfield matching `GPUVisibilityCandidate` in HiZVisibility.metal (10 × 4 bytes).
struct GPUVisibilityCandidate {
    var renderItemIndex: UInt32 = 0
    var objectIDLow: UInt32 = 0
    var objectIDHigh: UInt32 = 0
    var minX: Float = 0
    var minY: Float = 0
    var maxX: Float = 0
    var maxY: Float = 0
    var nearestDepth: Float = 0
    var depthBias: Float = 0
    /// bit 0: keep/unknown — the CPU could not conservatively classify it; the kernel keeps it.
    var flags: UInt32 = 0

    static let keepFlag: UInt32 = 1
}

/// Per-candidate GPU result matching `GPUVisibilityResult` in HiZVisibility.metal (5 × 4 bytes).
struct GPUVisibilityResult: Equatable {
    var renderItemIndex: UInt32 = 0
    var state: UInt32 = 0
    var mipLevel: UInt32 = 0
    var maxDepth: Float = 0
    var margin: Float = 0

    static let stateUnknown: UInt32 = 0
    static let stateVisible: UInt32 = 1
    static let stateOccluded: UInt32 = 2
}

private struct GPUVisibilityUniforms {
    var mip0Width: UInt32
    var mip0Height: UInt32
    var mipCount: UInt32
    var candidateCount: UInt32
}

/// Classifies each frustum-visible render item against the Hi-Z pyramid (visible / occluded /
/// unknown) on the GPU. This pass is the producer: it never
/// skips a draw directly. Per-slot buffers (one set per frame in flight) avoid CPU/GPU races, and the
/// aggregate counters are read back one cycle late for the overlay, so there is no frame-path stall.
final class MetalHiZVisibilityPass: @unchecked Sendable {
    private let device: MTLDevice
    private let frameSlotCount: Int
    private var pipeline: MTLComputePipelineState?

    private var candidateBuffers: [MTLBuffer?]
    private var resultBuffers: [MTLBuffer?]
    private var counterBuffers: [MTLBuffer?]
    private let counterByteCount = 3 * MemoryLayout<UInt32>.stride

    /// Most recently completed aggregate counts (1-frame-late), for the editor overlay.
    private(set) var lastCounts: (visible: UInt32, occluded: UInt32, unknown: UInt32) = (0, 0, 0)

    init(device: MTLDevice, frameSlotCount: Int) {
        self.device = device
        self.frameSlotCount = max(1, frameSlotCount)
        self.candidateBuffers = Array(repeating: nil, count: self.frameSlotCount)
        self.resultBuffers = Array(repeating: nil, count: self.frameSlotCount)
        self.counterBuffers = Array(repeating: nil, count: self.frameSlotCount)
    }

    @MainActor
    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: library, function: "hiz_visibility")
    }

    @MainActor
    static func objectID(for node: Node) -> UInt64 {
        // Never-reused serial (not the node's address): occlusion verdicts carry across frames
        // keyed by this ID, and a reused address would hand a new node a stale verdict.
        node.visibilityID
    }

    static func objectID(for item: RasterRenderItemSnapshot) -> UInt64 {
        item.visibilityObjectID
    }

    // MARK: - Candidate fill (CPU, pure)

    /// Projects each render item's world AABB into the pyramid's mip-0 pixel space, flagging as
    /// keep/unknown the ones we cannot conservatively classify (no bounds, near-plane crossing,
    /// off-screen, or a non-depth-writing material/layer). Output is 1:1 with `renderItems` by index.
    @MainActor
    static func makeCandidates(renderItems: [RenderItem],
                               projector: ScreenSpaceProjector,
                               width: Int, height: Int) -> [GPUVisibilityCandidate] {
        var candidates: [GPUVisibilityCandidate] = []
        fillCandidates(renderItems: renderItems, projector: projector, width: width, height: height, into: &candidates)
        return candidates
    }

    /// Reusable-buffer variant for the live renderer path. Keeps the same 1:1 candidate contract as
    /// ``makeCandidates(renderItems:projector:width:height:)`` without allocating a fresh array every
    /// frame.
    @MainActor
    static func fillCandidates(renderItems: [RenderItem],
                               projector: ScreenSpaceProjector,
                               width: Int, height: Int,
                               into candidates: inout [GPUVisibilityCandidate]) {
        let widthF = Float(width), heightF = Float(height)
        candidates.removeAll(keepingCapacity: true)
        candidates.reserveCapacity(renderItems.count)
        for (index, item) in renderItems.enumerated() {
            var candidate = GPUVisibilityCandidate()
            candidate.renderItemIndex = UInt32(index)
            // Stable per-node id (this session): previous-frame results map onto the next frame's
            // render items by object id, not by index (the render-item array is rebuilt each frame).
            let objectID = objectID(for: item.node)
            candidate.objectIDLow = UInt32(truncatingIfNeeded: objectID)
            candidate.objectIDHigh = UInt32(truncatingIfNeeded: objectID >> 32)
            candidate.flags = GPUVisibilityCandidate.keepFlag
            if let bounds = item.worldBounds,
               !isNonDepthWriting(item),
               let rect = projector.projectBounds(bounds),
               rect.minX >= 0, rect.minY >= 0, rect.maxX <= widthF, rect.maxY <= heightF,
               rect.nearestDepth >= 0, rect.nearestDepth <= 1 {
                candidate.minX = rect.minX
                candidate.minY = rect.minY
                candidate.maxX = rect.maxX
                candidate.maxY = rect.maxY
                candidate.nearestDepth = rect.nearestDepth
                candidate.flags = 0
            }
            candidates.append(candidate)
        }
    }

    /// Snapshot-backed candidate fill for future off-main render workers. Output is 1:1 with
    /// `snapshot.visibleItems` by index and does not read live scene graph or material objects.
    static func makeCandidates(snapshot: RenderFrameSnapshot,
                               projector: ScreenSpaceProjector,
                               width: Int, height: Int) -> [GPUVisibilityCandidate] {
        var candidates: [GPUVisibilityCandidate] = []
        fillCandidates(snapshot: snapshot, projector: projector, width: width, height: height, into: &candidates)
        return candidates
    }

    /// Reusable-buffer variant for snapshot-backed live rendering.
    static func fillCandidates(snapshot: RenderFrameSnapshot,
                               projector: ScreenSpaceProjector,
                               width: Int, height: Int,
                               into candidates: inout [GPUVisibilityCandidate]) {
        let widthF = Float(width), heightF = Float(height)
        candidates.removeAll(keepingCapacity: true)
        candidates.reserveCapacity(snapshot.visibleItems.count)
        for (index, item) in snapshot.visibleItems.enumerated() {
            var candidate = GPUVisibilityCandidate()
            candidate.renderItemIndex = UInt32(index)
            let objectID = objectID(for: item)
            candidate.objectIDLow = UInt32(truncatingIfNeeded: objectID)
            candidate.objectIDHigh = UInt32(truncatingIfNeeded: objectID >> 32)
            candidate.flags = GPUVisibilityCandidate.keepFlag
            if let bounds = item.worldBounds,
               !isNonDepthWriting(item),
               let rect = projector.projectBounds(bounds),
               rect.minX >= 0, rect.minY >= 0, rect.maxX <= widthF, rect.maxY <= heightF,
               rect.nearestDepth >= 0, rect.nearestDepth <= 1 {
                candidate.minX = rect.minX
                candidate.minY = rect.minY
                candidate.maxX = rect.maxX
                candidate.maxY = rect.maxY
                candidate.nearestDepth = rect.nearestDepth
                candidate.flags = 0
            }
            candidates.append(candidate)
        }
    }

    /// Conservative default policy hook: a surface we don't trust to have
    /// written the opaque depth a candidate would rely on. Transparent/transmissive, portal/backdrop,
    /// and background surfaces are kept rather than classified.
    @MainActor
    private static func isNonDepthWriting(_ item: RenderItem) -> Bool {
        if item.renderLayer == .background || item.renderLayer == .foreground { return true }
        if item.material is PortalBackdropMaterial { return true }
        if let material = item.material, material.rasterTransmission > 0.001 { return true }
        return false
    }

    private static func isNonDepthWriting(_ item: RasterRenderItemSnapshot) -> Bool {
        if item.renderLayer == .background || item.renderLayer == .foreground { return true }
        if case .portalBackdrop = item.material { return true }
        if item.material.rasterTransmission > 0.001 { return true }
        return false
    }

    // MARK: - Classification (GPU)

    func classify(candidates: [GPUVisibilityCandidate],
                  pyramid: MTLTexture,
                  mip0Width: Int, mip0Height: Int, mipCount: Int,
                  frameSlot: Int,
                  commandBuffer: MTLCommandBuffer) {
        let slot = ((frameSlot % frameSlotCount) + frameSlotCount) % frameSlotCount

        // This slot last ran `frameSlotCount` frames ago and has completed (frame-in-flight semaphore),
        // so its counters are a safe, race-free 1-cycle-late read for the overlay.
        readCounters(slot: slot)
        guard let pipeline, !candidates.isEmpty else {
            lastCounts = (0, 0, 0)
            return
        }

        guard let candidateBuffer = ensureBuffer(&candidateBuffers, slot: slot,
                                                 length: MemoryLayout<GPUVisibilityCandidate>.stride * candidates.count),
              let resultBuffer = ensureBuffer(&resultBuffers, slot: slot,
                                              length: MemoryLayout<GPUVisibilityResult>.stride * candidates.count),
              let counterBuffer = ensureBuffer(&counterBuffers, slot: slot, length: counterByteCount)
        else { return }

        candidates.withUnsafeBytes { raw in
            candidateBuffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }

        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.fill(buffer: counterBuffer, range: 0 ..< counterByteCount, value: 0)
            blit.endEncoding()
        }

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.label = "HiZ Visibility"
        var uniforms = GPUVisibilityUniforms(
            mip0Width: UInt32(mip0Width), mip0Height: UInt32(mip0Height),
            mipCount: UInt32(mipCount), candidateCount: UInt32(candidates.count))
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(pyramid, index: 0)
        encoder.setBuffer(candidateBuffer, offset: 0, index: 0)
        encoder.setBuffer(resultBuffer, offset: 0, index: 1)
        encoder.setBuffer(counterBuffer, offset: 0, index: 2)
        encoder.setBytes(&uniforms, length: MemoryLayout<GPUVisibilityUniforms>.stride, index: 3)
        let threadgroup = min(candidates.count, pipeline.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(MTLSize(width: candidates.count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: threadgroup, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func readCounters(slot: Int) {
        guard let buffer = counterBuffers[slot] else { return }
        let values = buffer.contents().bindMemory(to: UInt32.self, capacity: 3)
        lastCounts = (values[0], values[1], values[2])
    }

    private func ensureBuffer(_ buffers: inout [MTLBuffer?], slot: Int, length: Int) -> MTLBuffer? {
        let length = max(length, 4)
        if let existing = buffers[slot], existing.length >= length { return existing }
        let buffer = device.makeBuffer(length: length, options: .storageModeShared)
        buffers[slot] = buffer
        return buffer
    }

    // MARK: - Previous-frame culling plumbing (no draw filtering here)

    /// Stable object ids classified `occludedCandidate` for a completed frame slot. Read **only** after
    /// that slot's command buffer has completed (e.g. in its completion handler, or at the next reuse of
    /// the slot). This is the producer side of previous-frame culling:
    /// the consumer maps these ids onto a later frame's render
    /// items and decides whether to skip them under the conservative reset rules. This pass never skips
    /// a draw itself.
    func occludedObjectIDs(frameSlot: Int, candidateCount: Int) -> [UInt64] {
        let slot = ((frameSlot % frameSlotCount) + frameSlotCount) % frameSlotCount
        guard candidateCount > 0,
              let candidateBuffer = candidateBuffers[slot],
              let resultBuffer = resultBuffers[slot] else { return [] }
        var ids: [UInt64] = []
        forEachOccludedObjectID(
            candidateCount: candidateCount,
            candidateBuffer: candidateBuffer,
            resultBuffer: resultBuffer
        ) { ids.append($0) }
        return ids
    }

    /// Reusable-set variant for the live renderer path; avoids the intermediate `[UInt64]` allocation
    /// before previous-frame occluded ids are mapped back onto this frame's render items.
    func fillOccludedObjectIDs(frameSlot: Int, candidateCount: Int, into ids: inout Set<UInt64>) {
        let slot = ((frameSlot % frameSlotCount) + frameSlotCount) % frameSlotCount
        ids.removeAll(keepingCapacity: true)
        guard candidateCount > 0,
              let candidateBuffer = candidateBuffers[slot],
              let resultBuffer = resultBuffers[slot] else { return }
        forEachOccludedObjectID(
            candidateCount: candidateCount,
            candidateBuffer: candidateBuffer,
            resultBuffer: resultBuffer
        ) { ids.insert($0) }
    }

    private func forEachOccludedObjectID(
        candidateCount: Int,
        candidateBuffer: MTLBuffer,
        resultBuffer: MTLBuffer,
        _ body: (UInt64) -> Void
    ) {
        let candidates = candidateBuffer.contents().bindMemory(to: GPUVisibilityCandidate.self, capacity: candidateCount)
        let results = resultBuffer.contents().bindMemory(to: GPUVisibilityResult.self, capacity: candidateCount)
        for i in 0 ..< candidateCount where results[i].state == GPUVisibilityResult.stateOccluded {
            let candidate = candidates[i]
            body((UInt64(candidate.objectIDHigh) << 32) | UInt64(candidate.objectIDLow))
        }
    }

    // MARK: - Test accessors (read back after command-buffer completion)

    #if DEBUG
    func debugResults(frameSlot: Int, count: Int) -> [GPUVisibilityResult] {
        let slot = ((frameSlot % frameSlotCount) + frameSlotCount) % frameSlotCount
        guard let buffer = resultBuffers[slot] else { return [] }
        let pointer = buffer.contents().bindMemory(to: GPUVisibilityResult.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    func debugCounts(frameSlot: Int) -> (visible: UInt32, occluded: UInt32, unknown: UInt32) {
        let slot = ((frameSlot % frameSlotCount) + frameSlotCount) % frameSlotCount
        guard let buffer = counterBuffers[slot] else { return (0, 0, 0) }
        let values = buffer.contents().bindMemory(to: UInt32.self, capacity: 3)
        return (values[0], values[1], values[2])
    }
    #endif
}
