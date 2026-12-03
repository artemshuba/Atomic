import Metal

/// A compute encoder the lightmap pass's kernels share, remembering what each slot holds so a kernel sets only
/// what differs from the one before.
///
/// The bake, resolve, denoise, dilate, reset and composite kernels run in one encoder and use the same slots
/// for different things. Each kernel binds every resource it reads before its dispatch; this skips the ones
/// already there, which the Metal debug layer reports as redundant, and never leaves a slot holding what an
/// earlier kernel put in it unnoticed.
final class LightmapComputeEncoder {
    let encoder: MTLComputeCommandEncoder

    private var buffers: [Int: (ObjectIdentifier, Int)] = [:]
    private var textures: [Int: ObjectIdentifier] = [:]
    private var samplers: [Int: ObjectIdentifier] = [:]
    private var accelerationStructures: [Int: ObjectIdentifier] = [:]
    private var pipeline: ObjectIdentifier?

    init(_ encoder: MTLComputeCommandEncoder) {
        self.encoder = encoder
    }

    func setComputePipelineState(_ state: MTLComputePipelineState) {
        let id = ObjectIdentifier(state)
        guard pipeline != id else { return }

        pipeline = id
        encoder.setComputePipelineState(state)
    }

    func setBuffer(_ buffer: MTLBuffer, offset: Int, index: Int) {
        let binding = (ObjectIdentifier(buffer), offset)
        if let bound = buffers[index], bound == binding { return }

        buffers[index] = binding
        accelerationStructures[index] = nil
        encoder.setBuffer(buffer, offset: offset, index: index)
    }

    /// Small constant data, set every time: it takes the slot from whatever buffer held it.
    func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int) {
        buffers[index] = nil
        accelerationStructures[index] = nil
        encoder.setBytes(bytes, length: length, index: index)
    }

    func setTexture(_ texture: MTLTexture, index: Int) {
        let id = ObjectIdentifier(texture)
        guard textures[index] != id else { return }

        textures[index] = id
        encoder.setTexture(texture, index: index)
    }

    func setSamplerState(_ sampler: MTLSamplerState, index: Int) {
        let id = ObjectIdentifier(sampler)
        guard samplers[index] != id else { return }

        samplers[index] = id
        encoder.setSamplerState(sampler, index: index)
    }

    func setAccelerationStructure(_ structure: MTLAccelerationStructure, bufferIndex: Int) {
        let id = ObjectIdentifier(structure)
        guard accelerationStructures[bufferIndex] != id else { return }

        accelerationStructures[bufferIndex] = id
        buffers[bufferIndex] = nil
        encoder.setAccelerationStructure(structure, bufferIndex: bufferIndex)
    }

    func useResource(_ resource: MTLResource, usage: MTLResourceUsage) {
        encoder.useResource(resource, usage: usage)
    }

    func dispatchThreads(_ threads: MTLSize, threadsPerThreadgroup: MTLSize) {
        encoder.dispatchThreads(threads, threadsPerThreadgroup: threadsPerThreadgroup)
    }

    func endEncoding() {
        encoder.endEncoding()
    }
}
