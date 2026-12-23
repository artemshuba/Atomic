import Metal
import Synchronization

/// Runs the kernels of deformed meshes (``MeshDeformer``) and hands out the vertex buffers they write.
///
/// Each deformation writes a new buffer, so a generation other frames still draw is never overwritten.
/// The buffers are private to the GPU and hazard-tracked on their own rather than placed in the mesh heaps,
/// where one write would wait for every earlier read of the heap.
///
/// - Important: Apart from the pipelines, which build on background threads, the pass has no
///   synchronization of its own: ``MetalResourceCache`` calls it under its lock.
final class MetalMeshDeformationPass: @unchecked Sendable {
    /// The largest argument `setBytes` accepts.
    private static let largestInlineByteCount = 4096
    private static let logger = AtomicLog.logger("MetalMeshDeformationPass")

    /// A deformer's unchanging GPU buffers.
    private struct Resources {
        weak var deformer: MeshDeformer?
        let restVertices: MTLBuffer
        let constants: [MTLBuffer]
    }

    /// Built pipeline states are immutable and safe to share between threads.
    private struct Pipeline: @unchecked Sendable {
        let state: MTLComputePipelineState
    }

    private enum PipelineEntry {
        case building
        case ready(Pipeline)
        case failed
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipelines = Mutex<[String: PipelineEntry]>([:])
    /// Holds the pipelines being built.
    private let builds = DispatchGroup()
    private var resources: [ObjectIdentifier: Resources] = [:]

    init(device: MTLDevice, queue: MTLCommandQueue) {
        self.device = device
        self.queue = queue
    }

    /// Deformers whose buffers the pass holds.
    var residentDeformerCount: Int { resources.count }

    /// Starts a run of deformations.
    ///
    /// - Parameter commandBuffer: Takes the work; its owner must commit it whatever becomes of the frame,
    ///   since the meshes count as resident from now on. `nil` gives the run a command buffer of its own,
    ///   committed by ``Batch/finish()``.
    func makeBatch(on commandBuffer: MTLCommandBuffer?) -> Batch {
        Batch(pass: self, commandBuffer: commandBuffer)
    }

    /// Lets go of the buffers of deformers nothing uses any more.
    func releaseUnusedResources() {
        resources = resources.filter { $0.value.deformer != nil }
    }

    func clear() {
        resources.removeAll()
    }

    /// Blocks until every pipeline asked for so far is built or has failed.
    func waitForPipelines() {
        builds.wait()
    }

    // MARK: Pipelines

    /// The kernel's pipeline, or `nil` while it builds (the first call starts that) and when it cannot be built.
    private func pipeline(for kernel: MeshDeformationKernel) -> MTLComputePipelineState? {
        let entry = pipelines.withLock { entries -> PipelineEntry? in
            if let entry = entries[kernel.identifier] { return entry }
            entries[kernel.identifier] = .building
            return nil
        }
        switch entry {
        case .ready(let pipeline): return pipeline.state
        case .building, .failed: return nil
        case nil:
            build(kernel)
            return nil
        }
    }

    private func build(_ kernel: MeshDeformationKernel) {
        DispatchQueue.global(qos: .userInitiated).async(group: builds) { [self] in
            let entry: PipelineEntry
            do {
                let state = try MetalPipelineFactory.makeComputePipelineState(
                    device: device, library: kernel.makeLibrary(device), function: kernel.functionName)
                entry = .ready(Pipeline(state: state))
            } catch {
                Self.logger.error("Mesh deformation kernel \(kernel.identifier) failed to build, its meshes deform on the CPU: \(error)")
                entry = .failed
            }
            pipelines.withLock { $0[kernel.identifier] = entry }
        }
    }

    // MARK: Buffers

    private func resources(for deformer: MeshDeformer) -> Resources? {
        let key = ObjectIdentifier(deformer)
        if let existing = resources[key], existing.deformer === deformer { return existing }

        let restVertices = deformer.restVertices.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap {
                device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
            }
        }
        let constants = deformer.constants.compactMap { data in
            data.withUnsafeBytes { bytes in
                bytes.baseAddress.flatMap {
                    device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
                }
            }
        }
        guard let restVertices, constants.count == deformer.constants.count else { return nil }

        let made = Resources(deformer: deformer, restVertices: restVertices, constants: constants)
        resources[key] = made
        return made
    }
}

// MARK: - Batch

extension MetalMeshDeformationPass {
    /// Deformations encoded together: none reads what another writes, so they may overlap on the GPU.
    /// The encoder opens with the first one, so a run without any leaves no empty encoder behind.
    final class Batch {
        private let pass: MetalMeshDeformationPass
        private let suppliedCommandBuffer: MTLCommandBuffer?
        private var ownCommandBuffer: MTLCommandBuffer?
        private var encoder: MTLComputeCommandEncoder?
        /// The pipeline `encoder` holds, so meshes that share a kernel do not set it again.
        private var boundPipeline: MTLComputePipelineState?

        fileprivate init(pass: MetalMeshDeformationPass, commandBuffer: MTLCommandBuffer?) {
            self.pass = pass
            self.suppliedCommandBuffer = commandBuffer
        }

        /// Encodes `deformation` and returns the buffer it writes, or `nil` when the GPU cannot take it now
        /// (the pipeline is not ready, or an allocation failed) and the caller must evaluate it on the CPU.
        func encode(_ deformation: MeshDeformation) -> MTLBuffer? {
            let deformer = deformation.deformer
            let byteCount = deformer.restVertices.count * MemoryLayout<Vertex>.stride
            guard byteCount > 0,
                  let pipeline = pass.pipeline(for: deformer.kernel),
                  let resources = pass.resources(for: deformer),
                  let output = pass.device.makeBuffer(length: byteCount, options: .storageModePrivate),
                  let encoder = openEncoder() else { return nil }

            output.label = "Deformed Vertices"

            if boundPipeline !== pipeline {
                encoder.setComputePipelineState(pipeline)
                boundPipeline = pipeline
            }

            encoder.setBuffer(resources.restVertices, offset: 0, index: MeshDeformationKernel.restVertexBufferIndex)
            encoder.setBuffer(output, offset: 0, index: MeshDeformationKernel.deformedVertexBufferIndex)
            for (index, constant) in resources.constants.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: MeshDeformationKernel.firstConstantBufferIndex + index)
            }
            guard bind(deformation.parameters, on: encoder) else { return nil }

            encoder.dispatchThreads(
                MTLSize(width: deformer.restVertices.count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            return output
        }

        /// Ends the encoder, and commits the command buffer when it is the batch's own.
        func finish() {
            encoder?.endEncoding()
            encoder = nil
            boundPipeline = nil
            ownCommandBuffer?.commit()
            ownCommandBuffer = nil
        }

        private func openEncoder() -> MTLComputeCommandEncoder? {
            if let encoder { return encoder }
            if suppliedCommandBuffer == nil, ownCommandBuffer == nil {
                ownCommandBuffer = pass.queue.makeCommandBuffer()
                ownCommandBuffer?.label = "Mesh Deformation"
            }
            encoder = (suppliedCommandBuffer ?? ownCommandBuffer)?
                .makeComputeCommandEncoder(dispatchType: .concurrent)
            encoder?.label = "Mesh Deformation"
            return encoder
        }

        private func bind(_ parameters: [SIMD4<Float>], on encoder: MTLComputeCommandEncoder) -> Bool {
            guard !parameters.isEmpty else { return true }
            return parameters.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return false }
                if bytes.count <= MetalMeshDeformationPass.largestInlineByteCount {
                    encoder.setBytes(base, length: bytes.count, index: MeshDeformationKernel.parameterBufferIndex)
                    return true
                }
                guard let buffer = pass.device.makeBuffer(bytes: base, length: bytes.count,
                                                          options: .storageModeShared) else { return false }
                encoder.setBuffer(buffer, offset: 0, index: MeshDeformationKernel.parameterBufferIndex)
                return true
            }
        }
    }
}
