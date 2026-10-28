import Metal
import Synchronization

/// Opt-in, frame-owned readback. The CPU encoder registers leased shared buffers; the frame-slot
/// completion fence reads them before reuse and releases every buffer reference before publishing
/// scalar samples. The mutex publishes state across the CPU encoder and Metal completion threads.
final class MetalLightTilingObservation: Sendable {
    /// Metal's imported buffer reference is not Sendable. This immutable lease crosses threads
    /// only inside the capture: GPU writes finish before readCompleted, and the frame-slot fence
    /// prevents CPU/GPU reuse until that read releases the lease. It never escapes in a sample.
    private struct Grid: @unchecked Sendable {
        let headers: MTLBuffer
        let tileCount: Int
    }
    private struct State: Sendable {
        var grids: [Grid] = []
        var invalid = false
        var completed = false
        var sample: RenderLightTilingSample?
    }
    private let state: Mutex<State>
    private let frameIndex: UInt64
    private let handler: @Sendable (RenderLightTilingSample) -> Void

    init(frameIndex: UInt64, handler: @escaping @Sendable (RenderLightTilingSample) -> Void) {
        self.frameIndex = frameIndex
        self.handler = handler
        var initial = State()
        initial.grids.reserveCapacity(2)
        state = Mutex(initial)
    }

    func register(headers: MTLBuffer, tileCount: Int) {
        let grid = Grid(headers: headers, tileCount: tileCount)
        state.withLock {
            guard !$0.completed else { return }
            guard tileCount > 0, tileCount <= grid.headers.length / MemoryLayout<SIMD4<UInt32>>.stride else {
                $0.invalid = true
                return
            }
            $0.grids.append(grid)
        }
    }

    /// Must run inside the completion fence before its frame slot is released. No user code runs
    /// here. Failed commands never expose stale/partial GPU contents as a successful count.
    func readCompleted(_ command: MTLCommandBuffer) {
        state.withLock {
            guard !$0.completed else { return }
            $0.completed = true
            let valid = command.status == .completed && command.error == nil && !$0.invalid && !$0.grids.isEmpty
            var count = 0
            if valid {
                for grid in $0.grids {
                    let headers = grid.headers.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
                    for index in 0..<grid.tileCount { count += Int(headers[index].z) }
                }
            }
            $0.sample = RenderLightTilingSample(frameIndex: frameIndex, gpuGridCount: $0.grids.count,
                gpuTileCount: $0.grids.reduce(0) { $0 + $1.tileCount }, gpuOverflowCount: valid ? count : nil)
            $0.grids.removeAll(keepingCapacity: false)
        }
    }

    /// Runs after the slot has been released. The callback receives only a value snapshot and
    /// cannot delay buffer reuse; duplicate publication attempts are ignored.
    func publish() {
        let sample = state.withLock { value -> RenderLightTilingSample? in
            let result = value.sample
            value.sample = nil
            return result
        }
        if let sample { handler(sample) }
    }
}
