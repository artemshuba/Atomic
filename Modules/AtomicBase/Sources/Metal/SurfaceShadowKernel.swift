import Foundation
import Metal

/// One kernel of the surface visibility atlas, compiled off the render worker the first time it is asked for:
/// a ray-tracing kernel takes tens of milliseconds on a cold shader cache, which a live frame cannot wait for.
final class SurfaceShadowKernel: @unchecked Sendable {
    enum State {
        case compiling
        /// The compiled kernel; nil when it could not be made.
        case finished(MTLComputePipelineState?)
    }

    private let device: MTLDevice
    private let library: MTLLibrary
    private let function: String
    private let condition = NSCondition()
    private var hasStarted = false
    private var state = State.compiling

    init(device: MTLDevice, library: MTLLibrary, function: String) {
        self.device = device
        self.library = library
        self.function = function
    }

    /// Starts the compilation, unless it has started already.
    func prepare() {
        let starts = condition.withLock {
            defer { hasStarted = true }
            return !hasStarted
        }
        guard starts else { return }

        DispatchQueue.global(qos: .userInitiated).async { [self] in
            let pipeline = try? MetalPipelineFactory.makeComputePipelineState(device: device, library: library,
                                                                              function: function)
            condition.withLock {
                state = .finished(pipeline)
                condition.broadcast()
            }
        }
    }

    /// The kernel as it stands, its compilation started; `waits` holds the caller until it is finished.
    func result(waits: Bool) -> State {
        prepare()
        return condition.withLock {
            while waits, case .compiling = state { condition.wait() }
            return state
        }
    }
}
