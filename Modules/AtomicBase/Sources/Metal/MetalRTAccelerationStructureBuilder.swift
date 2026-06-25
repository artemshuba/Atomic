import Metal
import QuartzCore
import simd

@MainActor
struct MetalRTAccelerationStructureFrame {
    var topLevelAccelerationStructure: any MTLAccelerationStructure
    var bottomLevelAccelerationStructures: [any MTLAccelerationStructure]
    var instancePrimitiveOffsetBuffer: MTLBuffer
    var instanceGeometryIndices: [Int]
    var primitiveCount: Int
    var instanceCount: Int
    var memoryByteCount: Int
}

@MainActor
struct MetalRTAccelerationStructureBuildResult {
    var frame: MetalRTAccelerationStructureFrame?
    var buildTimeSeconds: Double
    var didReuseCachedFrame: Bool
}

@MainActor
final class MetalRTAccelerationStructureBuilder {
    private struct GeometryBuffers {
        var vertexBuffer: MTLBuffer
        var indexBuffer: MTLBuffer?
        var geometryIndex: Int
        var primitiveStart: Int
        var triangleCount: Int
        var memoryByteCount: Int
        // World placement of this instance. BLAS vertices are now stored in LOCAL space (so the
        // structure is transform-independent and cacheable); the transform rides on the TLAS instance.
        var worldMatrix: Matrix4x4
    }

    private struct RetainedFrameResources {
        var geometryBuffers: [GeometryBuffers]
        var instanceBuffer: MTLBuffer
        var instancePrimitiveOffsetBuffer: MTLBuffer
        var scratchBuffers: [MTLBuffer]
    }

    private let device: MTLDevice
    private var cachedGeometryKey: PathTracerGeometryKey?
    private var cachedFrame: MetalRTAccelerationStructureFrame?
    private var retainedResources: RetainedFrameResources?

    init(device: MTLDevice) {
        self.device = device
    }

    var isSupported: Bool {
        device.supportsRaytracing
    }

    var memoryByteCount: Int {
        cachedFrame?.memoryByteCount ?? 0
    }

    func reset() {
        cachedGeometryKey = nil
        cachedFrame = nil
        retainedResources = nil
    }

    func makeFrame(
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer
    ) -> MetalRTAccelerationStructureFrame? {
        makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer).frame
    }

    func makeFrameResult(
        snapshot: SceneRenderSnapshot,
        commandBuffer: MTLCommandBuffer
    ) -> MetalRTAccelerationStructureBuildResult {
        let buildStart = CACurrentMediaTime()

        func result(
            frame: MetalRTAccelerationStructureFrame?,
            didReuseCachedFrame: Bool = false
        ) -> MetalRTAccelerationStructureBuildResult {
            MetalRTAccelerationStructureBuildResult(
                frame: frame,
                buildTimeSeconds: CACurrentMediaTime() - buildStart,
                didReuseCachedFrame: didReuseCachedFrame
            )
        }

        guard isSupported else {
            reset()
            return result(frame: nil)
        }

        let geometryKey = PathTracerGeometryKey(snapshot: snapshot)
        if cachedGeometryKey == geometryKey, let cachedFrame {
            return result(frame: cachedFrame, didReuseCachedFrame: true)
        }

        let geometryBuffers = makeGeometryBuffers(from: snapshot)
        guard !geometryBuffers.isEmpty,
              let encoder = commandBuffer.makeAccelerationStructureCommandEncoder() else {
            reset()
            return result(frame: nil)
        }

        var scratchBuffers: [MTLBuffer] = []
        var bottomLevelAccelerationStructures: [any MTLAccelerationStructure] = []
        var primitiveCount = 0
        var memoryByteCount = 0
        for buffers in geometryBuffers {
            guard let bottomLevel = encodeBottomLevelAccelerationStructure(
                geometryBuffers: buffers,
                encoder: encoder,
                scratchBuffers: &scratchBuffers
            ) else {
                encoder.endEncoding()
                reset()
                return result(frame: nil)
            }
            bottomLevelAccelerationStructures.append(bottomLevel)
            primitiveCount += buffers.triangleCount
            memoryByteCount += bottomLevel.allocatedSize + buffers.memoryByteCount
        }

        let instancePrimitiveOffsets = geometryBuffers.map { UInt32(clamping: $0.primitiveStart) }
        guard let instanceBuffer = makeInstanceBuffer(geometryBuffers: geometryBuffers),
              let instancePrimitiveOffsetBuffer = makeBuffer(from: instancePrimitiveOffsets),
              let topLevel = encodeTopLevelAccelerationStructure(
                bottomLevelAccelerationStructures: bottomLevelAccelerationStructures,
                instanceBuffer: instanceBuffer,
                encoder: encoder,
                scratchBuffers: &scratchBuffers
              ) else {
            encoder.endEncoding()
            reset()
            return result(frame: nil)
        }

        encoder.endEncoding()

        memoryByteCount += topLevel.allocatedSize
        memoryByteCount += instanceBuffer.length
        memoryByteCount += instancePrimitiveOffsetBuffer.length
        memoryByteCount += scratchBuffers.reduce(0) { $0 + $1.length }
        let frame = MetalRTAccelerationStructureFrame(
            topLevelAccelerationStructure: topLevel,
            bottomLevelAccelerationStructures: bottomLevelAccelerationStructures,
            instancePrimitiveOffsetBuffer: instancePrimitiveOffsetBuffer,
            instanceGeometryIndices: geometryBuffers.map(\.geometryIndex),
            primitiveCount: primitiveCount,
            instanceCount: bottomLevelAccelerationStructures.count,
            memoryByteCount: memoryByteCount
        )
        cachedGeometryKey = geometryKey
        cachedFrame = frame
        retainedResources = RetainedFrameResources(
            geometryBuffers: geometryBuffers,
            instanceBuffer: instanceBuffer,
            instancePrimitiveOffsetBuffer: instancePrimitiveOffsetBuffer,
            scratchBuffers: scratchBuffers
        )
        return result(frame: frame)
    }

    private func makeGeometryBuffers(from snapshot: SceneRenderSnapshot) -> [GeometryBuffers] {
        var primitiveStart = 0
        var buffers: [GeometryBuffers] = []
        buffers.reserveCapacity(snapshot.items.count)
        for (geometryIndex, item) in snapshot.items.enumerated() {
            guard let geometryBuffers = makeGeometryBuffers(
                from: item,
                geometryIndex: geometryIndex,
                primitiveStart: primitiveStart
            ) else {
                continue
            }
            buffers.append(geometryBuffers)
            primitiveStart += geometryBuffers.triangleCount
        }
        return buffers
    }

    private func makeGeometryBuffers(
        from item: RenderGeometrySnapshot,
        geometryIndex: Int,
        primitiveStart: Int
    ) -> GeometryBuffers? {
        let triangleCount = item.triangleCount
        guard triangleCount > 0 else { return nil }

        // Local-space vertices: the world transform is applied by the TLAS instance, not baked here,
        // so a moving object reuses its cached BLAS instead of rebuilding it every frame.
        let positions = item.vertices.map { vertex -> SIMD3<Float> in
            SIMD3<Float>(vertex.position.x, vertex.position.y, vertex.position.z)
        }
        guard let vertexBuffer = makeBuffer(from: positions) else { return nil }

        let indexBuffer: MTLBuffer?
        if item.indices.isEmpty {
            indexBuffer = nil
        } else {
            indexBuffer = makeBuffer(from: item.indices)
        }
        if !item.indices.isEmpty, indexBuffer == nil {
            return nil
        }

        return GeometryBuffers(
            vertexBuffer: vertexBuffer,
            indexBuffer: indexBuffer,
            geometryIndex: geometryIndex,
            primitiveStart: primitiveStart,
            triangleCount: triangleCount,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0),
            worldMatrix: item.worldMatrix
        )
    }

    private func encodeBottomLevelAccelerationStructure(
        geometryBuffers: GeometryBuffers,
        encoder: MTLAccelerationStructureCommandEncoder,
        scratchBuffers: inout [MTLBuffer]
    ) -> (any MTLAccelerationStructure)? {
        let geometryDescriptor = MTLAccelerationStructureTriangleGeometryDescriptor()
        geometryDescriptor.vertexBuffer = geometryBuffers.vertexBuffer
        geometryDescriptor.vertexFormat = .float3
        geometryDescriptor.vertexStride = MemoryLayout<SIMD3<Float>>.stride
        geometryDescriptor.triangleCount = geometryBuffers.triangleCount
        if let indexBuffer = geometryBuffers.indexBuffer {
            geometryDescriptor.indexBuffer = indexBuffer
            geometryDescriptor.indexType = .uint32
        }

        let descriptor = MTLPrimitiveAccelerationStructureDescriptor()
        descriptor.usage = [.preferFastBuild]
        descriptor.geometryDescriptors = [geometryDescriptor]
        return encodeAccelerationStructure(descriptor: descriptor, encoder: encoder, scratchBuffers: &scratchBuffers)
    }

    private func encodeTopLevelAccelerationStructure(
        bottomLevelAccelerationStructures: [any MTLAccelerationStructure],
        instanceBuffer: MTLBuffer,
        encoder: MTLAccelerationStructureCommandEncoder,
        scratchBuffers: inout [MTLBuffer]
    ) -> (any MTLAccelerationStructure)? {
        let descriptor = MTLInstanceAccelerationStructureDescriptor()
        descriptor.usage = [.preferFastBuild]
        descriptor.instancedAccelerationStructures = bottomLevelAccelerationStructures
        descriptor.instanceDescriptorBuffer = instanceBuffer
        descriptor.instanceCount = bottomLevelAccelerationStructures.count
        return encodeAccelerationStructure(descriptor: descriptor, encoder: encoder, scratchBuffers: &scratchBuffers)
    }

    private func encodeAccelerationStructure(
        descriptor: MTLAccelerationStructureDescriptor,
        encoder: MTLAccelerationStructureCommandEncoder,
        scratchBuffers: inout [MTLBuffer]
    ) -> (any MTLAccelerationStructure)? {
        let sizes = device.accelerationStructureSizes(descriptor: descriptor)
        guard sizes.accelerationStructureSize > 0,
              sizes.buildScratchBufferSize > 0,
              let accelerationStructure = device.makeAccelerationStructure(size: sizes.accelerationStructureSize),
              let scratchBuffer = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate) else {
            return nil
        }

        encoder.build(
            accelerationStructure: accelerationStructure,
            descriptor: descriptor,
            scratchBuffer: scratchBuffer,
            scratchBufferOffset: 0
        )
        scratchBuffers.append(scratchBuffer)
        return accelerationStructure
    }

    private func makeInstanceBuffer(geometryBuffers: [GeometryBuffers]) -> MTLBuffer? {
        var instances: [MTLAccelerationStructureInstanceDescriptor] = []
        instances.reserveCapacity(geometryBuffers.count)
        for (index, buffers) in geometryBuffers.enumerated() {
            var descriptor = MTLAccelerationStructureInstanceDescriptor()
            descriptor.transformationMatrix = packedTransform(buffers.worldMatrix)
            descriptor.options = [.opaque]
            descriptor.mask = 0xFF
            descriptor.intersectionFunctionTableOffset = 0
            descriptor.accelerationStructureIndex = UInt32(clamping: index)
            instances.append(descriptor)
        }
        return makeBuffer(from: instances)
    }

    /// Pack a world matrix into the 4x3 affine transform Metal expects on a TLAS instance. The HW
    /// applies this per ray, so moving an object only updates its instance — never its BLAS.
    private func packedTransform(_ matrix: Matrix4x4) -> MTLPackedFloat4x3 {
        let m = matrix.simdMatrix
        func column(_ c: SIMD4<Float>) -> MTLPackedFloat3 {
            var packed = MTLPackedFloat3()
            packed.x = c.x
            packed.y = c.y
            packed.z = c.z
            return packed
        }
        var result = MTLPackedFloat4x3()
        result.columns.0 = column(m.columns.0)
        result.columns.1 = column(m.columns.1)
        result.columns.2 = column(m.columns.2)
        result.columns.3 = column(m.columns.3)
        return result
    }

    private func makeBuffer<T>(from values: [T]) -> MTLBuffer? {
        guard !values.isEmpty else { return nil }
        return values.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
    }
}
