import Foundation
import Metal

/// Watches when live frames reach the display and how long the GPU took for them, for a ``RasterResolutionGovernor``.
/// The main thread asks for the scale; Metal's handlers answer.
final class RasterResolutionMeter: @unchecked Sendable {
    /// How many of the last frames' GPU times a late presentation is held against: the frame before may have been the
    /// slow one.
    private static let recentFrames = 3

    private let lock = NSLock()
    private var governor: RasterResolutionGovernor
    private var recentGPUSeconds: [CFTimeInterval] = []
    /// When the GPU finished the last frame, its clock, seconds.
    private var lastEnd: CFTimeInterval = 0

    /// A meter whose first movement is drawn at step `level` of ``RasterResolutionGovernor/levels``.
    init(level: Int = 0) {
        governor = RasterResolutionGovernor(level: level)
    }

    /// The scale for a frame drawn at `now`.
    func scale(isMoving: Bool, at now: CFTimeInterval) -> Float {
        lock.withLock { governor.scale(isMoving: isMoving, at: now) }
    }

    /// Measures the GPU's time for the frame of `commandBuffer`.
    func measure(_ commandBuffer: MTLCommandBuffer) {
        commandBuffer.addCompletedHandler { [weak self] buffer in
            guard buffer.status == .completed else { return }

            // From when the frame was ready for the GPU: another program's work may hold it up before it starts.
            self?.finish(ready: min(buffer.kernelEndTime, buffer.gpuStartTime), end: buffer.gpuEndTime)
        }
    }

    /// Notes when the display shows `drawable`.
    func observe(_ drawable: any MTLDrawable, displayInterval: CFTimeInterval) {
        drawable.addPresentedHandler { [weak self] presented in
            // Zero: the frame was dropped, never shown.
            guard let self, presented.presentedTime > 0 else { return }

            lock.withLock {
                self.governor.recordPresentation(at: presented.presentedTime,
                                                 gpuSeconds: self.recentGPUSeconds.max() ?? 0,
                                                 displayInterval: displayInterval)
            }
        }
    }

    private func finish(ready: CFTimeInterval, end: CFTimeInterval) {
        lock.withLock {
            // A frame is ready while the one before is still being drawn: only its own time counts.
            let own = end - max(ready, lastEnd)
            lastEnd = max(lastEnd, end)
            recentGPUSeconds = recentGPUSeconds.suffix(Self.recentFrames - 1) + [max(own, 0)]
        }
    }
}
