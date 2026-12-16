import Foundation
import Metal

/// Keeps the budgets of the surface visibility traces (``SurfaceShadowTraceBudget``), one per kind of kernel, and
/// measures the live frames that trace. The render worker asks and Metal's completion handlers answer.
final class SurfaceShadowTraceMeter: @unchecked Sendable {
    /// The traces whose texels cost alike: a light's or the sky's, over the whole atlas or over listed texels.
    struct Kind: Hashable {
        let isSky: Bool
        let isListed: Bool
    }

    private static let millisecondsPerSecond = 1000.0

    private let lock = NSLock()
    private var budgets: [Kind: SurfaceShadowTraceBudget] = [:]
    /// The size of the frames measured, pixels, and whether another size came before it.
    private var frameSize: SIMD2<Int>?
    private var hasNewFrameSize = false
    /// When the GPU finished the last frame that traced, its clock, seconds.
    private var lastEnd: CFTimeInterval = 0

    /// Starts the budgets over where the frames come in another size: what fitted beside a small view, unseen or in a
    /// corner, makes a large one late. Until one is measured, traces of the new size wait for the camera.
    func beginFrame(size: SIMD2<Int>) {
        lock.withLock {
            guard size != frameSize else { return }

            hasNewFrameSize = frameSize != nil
            frameSize = size
            budgets.removeAll()
        }
    }

    /// Texels a frame of `kind` may trace; `initialTexels` where none has been measured.
    func texels(for kind: Kind, initialTexels: Int) -> Int {
        lock.withLock {
            if let budget = budgets[kind], budget.initialTexels == max(1, initialTexels) { return budget.texels }

            let budget = SurfaceShadowTraceBudget(initialTexels: initialTexels, yieldsToCamera: hasNewFrameSize)
            budgets[kind] = budget
            return budget.texels
        }
    }

    /// Whether traces of `kind` wait while the camera moves (``SurfaceShadowTraceBudget/yieldsToCamera``).
    func yieldsToCamera(_ kind: Kind) -> Bool {
        lock.withLock { budgets[kind]?.yieldsToCamera ?? hasNewFrameSize }
    }

    /// Holds back the first frames of a new layer of `kind`.
    func beginLayer(of kind: Kind) {
        lock.withLock { budgets[kind]?.beginLayer() }
    }

    /// Measures the frame of `commandBuffer`, which spent the whole budget of `texels` on traces of `kind`.
    func measure(_ kind: Kind, texels: Int, displayInterval: CFTimeInterval, commandBuffer: MTLCommandBuffer) {
        commandBuffer.addCompletedHandler { [weak self] buffer in
            guard buffer.status == .completed else { return }

            self?.finish(kind, texels: texels, displayInterval: displayInterval,
                         start: buffer.gpuStartTime, end: buffer.gpuEndTime)
        }
    }

    private func finish(_ kind: Kind, texels: Int, displayInterval: CFTimeInterval, start: CFTimeInterval,
                        end: CFTimeInterval) {
        lock.withLock {
            // A frame starts while the one before is still being drawn: only its own time counts.
            let frame = end - max(start, lastEnd)
            lastEnd = max(lastEnd, end)
            guard frame > 0 else { return }

            budgets[kind]?.record(tracedTexels: texels, frameMilliseconds: frame * Self.millisecondsPerSecond,
                                  displayMilliseconds: displayInterval * Self.millisecondsPerSecond)
        }
    }
}
