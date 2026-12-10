import Foundation
import os

/// What tracing one pixel has cost the live path tracer lately, from the GPU times of its command buffers.
///
/// Command buffers complete on Metal's own threads, so the record is guarded by a lock. The estimate is a
/// running blend, so one slow frame (a material bake, the system busy) does not swing the slicing at once.
final class MetalPathTracerFrameCost: @unchecked Sendable {
    /// Weight of the newest frame in the blended estimate.
    private static let newestWeight = 0.25

    private let lock = OSAllocatedUnfairLock<Double?>(initialState: nil)

    /// GPU milliseconds per traced pixel, or nil before any frame has completed.
    var millisecondsPerPixel: Double? {
        lock.withLock { $0 }
    }

    /// Folds in a completed frame that traced `pixels` pixels in `milliseconds` of GPU time.
    func record(milliseconds: Double, pixels: Int) {
        guard milliseconds > 0, milliseconds.isFinite, pixels > 0 else { return }

        let perPixel = milliseconds / Double(pixels)
        lock.withLock { estimate in
            estimate = estimate.map { $0 + (perPixel - $0) * Self.newestWeight } ?? perPixel
        }
    }

    /// Forgets the estimate, for a scene whose cost has nothing to do with the last one's.
    func reset() {
        lock.withLock { $0 = nil }
    }
}
