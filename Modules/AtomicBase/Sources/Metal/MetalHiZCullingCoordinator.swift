import Foundation
import Metal

/// Owns the per-frame-slot Hi-Z visibility bookkeeping that carries GPU occlusion verdicts from
/// the frame that produced them to the later frame (same slot) that may consume them:
/// candidate counts, culling-gate signatures, and the scratch collections.
///
/// Lock-protected on purpose: the *record* side (`classifyAndRecord`) runs inside a render-graph
/// pass closure on the render worker, while the *consume* side (`makeFrameDecision`) runs on the
/// main actor at frame start. Keeping both behind one lock removes the cross-thread access to
/// renderer-owned arrays that the inline version had.
final class MetalHiZCullingCoordinator: @unchecked Sendable {
    /// Frame-start outcome: the signature the classification pass should record for this slot,
    /// and the previous frame's occluded set when the gate proves it is safe to consume.
    struct FrameDecision {
        let signature: MetalHiZVisibilityCullingSignature?
        let culledObjectIDs: Set<UInt64>?
    }

    private let lock = NSLock()
    private var candidateCountsBySlot: [Int]
    private var signaturesBySlot: [MetalHiZVisibilityCullingSignature?]
    private var culledObjectIDScratch = Set<UInt64>()
    private var candidatesScratch: [GPUVisibilityCandidate] = []

    init(maxFramesInFlight: Int) {
        let slotCount = max(1, maxFramesInFlight)
        candidateCountsBySlot = Array(repeating: 0, count: slotCount)
        signaturesBySlot = Array(repeating: nil, count: slotCount)
    }

    /// Decides at frame start whether the previous frame in `frameSlot` left a consumable
    /// occluded set, then clears the slot (it is re-recorded only if classification runs this
    /// frame). Main-actor because the gate compares live signatures.
    @MainActor
    func makeFrameDecision(
        frameSlot: Int,
        isEnabled: Bool,
        snapshot: RenderFrameSnapshot,
        viewProjectionMatrix: Matrix4x4,
        visibilityPass: MetalHiZVisibilityPass
    ) -> FrameDecision {
        lock.lock()
        let previousCount = candidateCountsBySlot.indices.contains(frameSlot)
            ? candidateCountsBySlot[frameSlot]
            : 0
        let previousSignature = signaturesBySlot.indices.contains(frameSlot)
            ? signaturesBySlot[frameSlot]
            : nil
        if candidateCountsBySlot.indices.contains(frameSlot) {
            candidateCountsBySlot[frameSlot] = 0
            signaturesBySlot[frameSlot] = nil
        }
        lock.unlock()

        guard isEnabled else {
            return FrameDecision(signature: nil, culledObjectIDs: nil)
        }

        let currentSignature = MetalHiZVisibilityCullingGate.makeSignature(
            snapshot: snapshot,
            viewProjectionMatrix: viewProjectionMatrix
        )
        let canConsume = MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
            isEnabled: true,
            previousSignature: previousSignature,
            currentSignature: currentSignature
        )
        guard canConsume, previousCount > 0 else {
            return FrameDecision(signature: currentSignature, culledObjectIDs: nil)
        }

        lock.lock()
        visibilityPass.fillOccludedObjectIDs(
            frameSlot: frameSlot,
            candidateCount: previousCount,
            into: &culledObjectIDScratch
        )
        let culled = culledObjectIDScratch.isEmpty ? nil : culledObjectIDScratch
        lock.unlock()
        return FrameDecision(signature: currentSignature, culledObjectIDs: culled)
    }

    /// Fills visibility candidates from the snapshot, encodes GPU classification, and records the
    /// slot's candidate count + signature for the future frame that shares this slot. Runs inside
    /// a render-graph pass closure (render worker in async mode).
    func classifyAndRecord(
        snapshot: RenderFrameSnapshot,
        projector: ScreenSpaceProjector,
        visibilityPass: MetalHiZVisibilityPass,
        pyramid: MTLTexture,
        mip0Width: Int,
        mip0Height: Int,
        mipCount: Int,
        frameSlot: Int,
        signature: MetalHiZVisibilityCullingSignature?,
        commandBuffer: MTLCommandBuffer
    ) {
        lock.lock()
        defer { lock.unlock() }
        MetalHiZVisibilityPass.fillCandidates(
            snapshot: snapshot,
            projector: projector,
            width: mip0Width,
            height: mip0Height,
            into: &candidatesScratch
        )
        visibilityPass.classify(
            candidates: candidatesScratch,
            pyramid: pyramid,
            mip0Width: mip0Width,
            mip0Height: mip0Height,
            mipCount: mipCount,
            frameSlot: frameSlot,
            commandBuffer: commandBuffer
        )
        if candidateCountsBySlot.indices.contains(frameSlot) {
            candidateCountsBySlot[frameSlot] = candidatesScratch.count
            signaturesBySlot[frameSlot] = signature
        }
    }

    /// Test/diagnostic access to a slot's recorded candidate count.
    func recordedCandidateCount(frameSlot: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard candidateCountsBySlot.indices.contains(frameSlot) else { return 0 }
        return candidateCountsBySlot[frameSlot]
    }
}
