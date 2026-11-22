import XCTest
@testable import AtomicBase

/// The completed-frame cadence behind `RendererStats.framesPerSecond`.
final class MetalGPUFrameTimeStoreTests: XCTestCase {
    func testASteadyCadenceReadsItsRate() {
        let store = MetalGPUFrameTimeStore()
        complete(store, intervals: Array(repeating: 1.0 / 60, count: 120))

        XCTAssertEqual(store.completedFramesPerSecond, 60, accuracy: 0.5)
    }

    /// Frames that complete in pairs (one right behind another, then a long wait) update the view at
    /// the pairs' rate; averaging per-frame rates read them as hundreds of frames per second.
    func testFramesCompletingInBurstsReadTheirTrueRate() {
        let store = MetalGPUFrameTimeStore()
        let bursts = (0..<200).map { $0.isMultiple(of: 2) ? 0.001 : 0.099 }
        complete(store, intervals: bursts)

        XCTAssertEqual(store.completedFramesPerSecond, 20, accuracy: 2)
    }

    func testAnIdlePauseDoesNotDragTheRateDown() {
        let store = MetalGPUFrameTimeStore()
        var time = complete(store, intervals: Array(repeating: 1.0 / 60, count: 60))
        time += 5
        store.record(seconds: 0.001, completedAt: time)
        complete(store, intervals: Array(repeating: 1.0 / 60, count: 3), from: time)

        XCTAssertEqual(store.completedFramesPerSecond, 60, accuracy: 0.5)
    }

    /// Records one completion at `start` and one after each interval; returns the last timestamp.
    @discardableResult
    private func complete(_ store: MetalGPUFrameTimeStore, intervals: [Double], from start: Double = 100) -> Double {
        var time = start
        store.record(seconds: 0.001, completedAt: time)
        for interval in intervals {
            time += interval
            store.record(seconds: 0.001, completedAt: time)
        }
        return time
    }
}
