import Metal

/// Errors thrown by ``MetalComputeHarness``.
public enum MetalComputeHarnessError: Error {
    /// The named function was not found in the supplied library.
    case functionNotFound(String)
}

/// A minimal public harness for host-supplied GPU compute (specified generically).
///
/// Any host needing data-parallel GPU work — procedural texture/heightfield generation, N-body,
/// simulation — can register its own kernel, own storage buffers, dispatch, and read results back.
/// Mirrors the `ShaderMaterial` safety stance: **the engine never compiles arbitrary shader source**;
/// the host provides a compiled `MTLLibrary` (from its own metallib or `MTLDevice.makeLibrary`) and a
/// function name.
///
/// Threading/lifetime: the harness submits on its **own** command buffer/queue, so it does not share
/// encoders with — or fight — the off-main render worker. The host owns buffer lifetime; shared-storage
/// buffers can be read back on the CPU after a `waitUntilCompleted` dispatch. The type is nonisolated
/// and usable from any context.
public final class MetalComputeHarness {
    /// The device backing this harness (typically `renderer.device`).
    public let device: MTLDevice
    private let commandQueue: MTLCommandQueue

    /// Creates a harness on `device`, reusing `commandQueue` if provided or making its own otherwise.
    public init?(device: MTLDevice, commandQueue: MTLCommandQueue? = nil) {
        guard let queue = commandQueue ?? device.makeCommandQueue() else { return nil }
        self.device = device
        self.commandQueue = queue
    }

    /// Builds a compute pipeline from a **host-provided** library + function name. The engine compiles
    /// no source; the host supplies the `MTLLibrary`.
    public func makePipeline(library: MTLLibrary, function: String) throws -> MTLComputePipelineState {
        guard let kernel = library.makeFunction(name: function) else {
            throw MetalComputeHarnessError.functionNotFound(function)
        }
        return try device.makeComputePipelineState(function: kernel)
    }

    /// Allocates a host-owned storage buffer of `length` bytes.
    public func makeBuffer(length: Int, options: MTLResourceOptions = .storageModeShared) -> MTLBuffer? {
        device.makeBuffer(length: max(1, length), options: options)
    }

    /// Allocates a host-owned storage buffer initialised from `values`.
    public func makeBuffer<Element>(_ values: [Element], options: MTLResourceOptions = .storageModeShared) -> MTLBuffer? {
        guard !values.isEmpty else { return makeBuffer(length: 1, options: options) }
        return values.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: options)
        }
    }

    /// Dispatches `pipeline` with explicit grid/threadgroup sizing, binding `buffers` and `textures` at
    /// their array indices. Returns `false` if the encoder could not be created.
    @discardableResult
    public func dispatch(pipeline: MTLComputePipelineState,
                         threadgroupsPerGrid: MTLSize,
                         threadsPerThreadgroup: MTLSize,
                         buffers: [MTLBuffer?] = [],
                         textures: [MTLTexture?] = [],
                         waitUntilCompleted: Bool = true) -> Bool {
        encode(pipeline: pipeline, buffers: buffers, textures: textures,
               waitUntilCompleted: waitUntilCompleted) { encoder in
            encoder.dispatchThreadgroups(threadgroupsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
        }
    }

    /// 1D convenience: dispatches exactly `threadCount` threads (threadgroup sized from the pipeline),
    /// binding `buffers` at their array indices. Uses non-uniform threadgroups so no overshoot guard is
    /// required in the kernel.
    @discardableResult
    public func dispatch(pipeline: MTLComputePipelineState,
                         threadCount: Int,
                         buffers: [MTLBuffer?] = [],
                         waitUntilCompleted: Bool = true) -> Bool {
        guard threadCount > 0 else { return true }
        let width = max(1, min(pipeline.maxTotalThreadsPerThreadgroup, pipeline.threadExecutionWidth))
        return encode(pipeline: pipeline, buffers: buffers, textures: [],
                      waitUntilCompleted: waitUntilCompleted) { encoder in
            encoder.dispatchThreads(MTLSize(width: threadCount, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        }
    }

    private func encode(pipeline: MTLComputePipelineState,
                        buffers: [MTLBuffer?],
                        textures: [MTLTexture?],
                        waitUntilCompleted: Bool,
                        _ dispatchBody: (MTLComputeCommandEncoder) -> Void) -> Bool {
        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return false }
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        for (index, texture) in textures.enumerated() { encoder.setTexture(texture, index: index) }
        dispatchBody(encoder)
        encoder.endEncoding()
        commandBuffer.commit()
        if waitUntilCompleted { commandBuffer.waitUntilCompleted() }
        return true
    }
}
