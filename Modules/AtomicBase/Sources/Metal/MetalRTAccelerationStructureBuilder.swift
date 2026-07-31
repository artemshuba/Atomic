import Metal
import QuartzCore
import simd

struct MetalRTAccelerationStructureFrame {
    var topLevelAccelerationStructure: any MTLAccelerationStructure
    var bottomLevelAccelerationStructures: [any MTLAccelerationStructure]
    var instancePrimitiveOffsetBuffer: MTLBuffer
    var instanceGeometryIndices: [Int]
    var primitiveCount: Int
    var instanceCount: Int
    var memoryByteCount: Int
}

/// Per-frame acceleration-build accounting, proving the static/dynamic partition: a frame's cost is
/// proportional to the moved/deformed set plus the (cheap) top level, never the whole scene.
///
/// Classification is inferred, needing no host API: a mesh whose `(meshID, meshContentVersion)` is
/// already cached counts as `bottomLevelReused` (its geometry is unchanged, whether or not it moved);
/// one whose version bumped or that is new counts as `bottomLevelBuilt` (deformed/added geometry). The
/// top level is rebuilt whenever anything moved or the mesh set changed (`topLevelRebuilt`), and skipped
/// entirely when the whole frame is reused (`didReuseCachedFrame`).
struct MetalRTAccelerationStructureBuildStats: Equatable {
    /// Bottom-level structures built this frame (new or version-changed/deformed meshes).
    var bottomLevelBuilt: Int = 0
    /// Bottom-level structures reused from cache this frame (unchanged geometry, moved or not).
    var bottomLevelReused: Int = 0
    /// Whether the top level was (re)built this frame. False only on a fully reused frame.
    var topLevelRebuilt: Bool = false
}

struct MetalRTAccelerationStructureBuildResult {
    var frame: MetalRTAccelerationStructureFrame?
    var buildTimeSeconds: Double
    var didReuseCachedFrame: Bool
    var buildStats: MetalRTAccelerationStructureBuildStats = MetalRTAccelerationStructureBuildStats()
}

final class MetalRTAccelerationStructureBuilder {
    private struct GeometryBuffers {
        var vertexBuffer: MTLBuffer
        var indexBuffer: MTLBuffer?
        var triangleCount: Int
        var memoryByteCount: Int
    }

    /// A bottom-level structure cached by mesh identity, keyed on `meshContentVersion`. A moving object
    /// (transform changes, geometry unchanged) reuses it — only the cheap TLAS rebuilds; a deforming or
    /// animated mesh (version bump) rebuilds its small BLAS. Retains the local-space buffers that back it.
    private struct CachedBLAS {
        var version: UInt64
        var structure: any MTLAccelerationStructure
        var vertexBuffer: MTLBuffer
        var indexBuffer: MTLBuffer?
        var triangleCount: Int
        var memoryByteCount: Int
        /// Build generation this entry was last submitted in, so entries for geometry the host is not
        /// currently submitting can be retired oldest-first instead of immediately.
        var lastUsedGeneration: UInt64 = 0
    }

    private struct RetainedFrameResources {
        var instanceBuffer: MTLBuffer
        var instancePrimitiveOffsetBuffer: MTLBuffer
        var scratchBuffers: [MTLBuffer]
    }

    private let device: MTLDevice
    private var cachedGeometryKey: PathTracerGeometryKey?
    private var cachedFrame: MetalRTAccelerationStructureFrame?
    private var retainedResources: RetainedFrameResources?
    /// Static-BLAS cache keyed by mesh id; persists across frames so a static world is built once.
    ///
    /// Entries are retained **across submitted-set changes**, not just across frames. A host that culls
    /// its world (PVS, portals, streaming, visibility toggles) submits a different item set every frame
    /// as the camera moves; rebuilding this map from only the current frame's items meant a mesh that
    /// left the set for one frame lost its structure and was rebuilt from scratch on return — a
    /// continuous, scene-sized rebuild on a world where nothing but the camera moved.
    private var blasCache: [UUID: CachedBLAS] = [:]
    /// Increments once per build so retained-but-unsubmitted entries can be aged out.
    private var buildGeneration: UInt64 = 0

    /// Bytes of bottom-level structures (plus their retained vertex/index buffers) kept for geometry the
    /// current frame did **not** submit. Sized to hold a typical culled world's off-screen half; past it
    /// the least-recently-submitted entries are released, so a streaming host cannot grow this without
    /// bound. Submitted geometry is never evicted regardless of this budget.
    static let retainedUnsubmittedByteBudget = 256 * 1024 * 1024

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
        blasCache.removeAll()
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
            didReuseCachedFrame: Bool = false,
            buildStats: MetalRTAccelerationStructureBuildStats = MetalRTAccelerationStructureBuildStats()
        ) -> MetalRTAccelerationStructureBuildResult {
            MetalRTAccelerationStructureBuildResult(
                frame: frame,
                buildTimeSeconds: CACurrentMediaTime() - buildStart,
                didReuseCachedFrame: didReuseCachedFrame,
                buildStats: buildStats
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

        guard let encoder = commandBuffer.makeAccelerationStructureCommandEncoder() else {
            reset()
            return result(frame: nil)
        }

        var scratchBuffers: [MTLBuffer] = []
        var bottomLevelAccelerationStructures: [any MTLAccelerationStructure] = []
        var instanceWorldMatrices: [Matrix4x4] = []
        var instancePrimitiveOffsets: [UInt32] = []
        var instanceGeometryIndices: [Int] = []
        buildGeneration &+= 1
        var newBLASCache: [UUID: CachedBLAS] = [:]
        var buildStats = MetalRTAccelerationStructureBuildStats()
        var primitiveCount = 0
        var memoryByteCount = 0
        var primitiveStart = 0

        // One BLAS per mesh, cached by (meshID, meshContentVersion). The transform is NOT part of the
        // key — it lives on the TLAS instance — so a moving object reuses its BLAS and only the TLAS is
        // rebuilt. The per-frame primitive offsets are recomputed here so they always match the host's
        // attribute buffer layout regardless of which BLASes were reused.
        for (geometryIndex, item) in snapshot.items.enumerated() {
            guard item.triangleCount > 0 else { continue }

            let blas: any MTLAccelerationStructure
            let blasMemory: Int
            let triangleCount: Int
            if let cached = blasCache[item.meshID], cached.version == item.meshContentVersion {
                blas = cached.structure
                blasMemory = cached.structure.allocatedSize + cached.memoryByteCount
                triangleCount = cached.triangleCount
                var refreshed = cached
                refreshed.lastUsedGeneration = buildGeneration
                newBLASCache[item.meshID] = refreshed
                buildStats.bottomLevelReused += 1
            } else {
                guard let buffers = makeGeometryBuffers(from: item) else { continue }
                guard let built = encodeBottomLevelAccelerationStructure(
                    geometryBuffers: buffers,
                    encoder: encoder,
                    scratchBuffers: &scratchBuffers
                ) else {
                    encoder.endEncoding()
                    reset()
                    return result(frame: nil)
                }
                blas = built
                blasMemory = built.allocatedSize + buffers.memoryByteCount
                triangleCount = buffers.triangleCount
                newBLASCache[item.meshID] = CachedBLAS(
                    version: item.meshContentVersion,
                    structure: built,
                    vertexBuffer: buffers.vertexBuffer,
                    indexBuffer: buffers.indexBuffer,
                    triangleCount: buffers.triangleCount,
                    memoryByteCount: buffers.memoryByteCount,
                    lastUsedGeneration: buildGeneration
                )
                buildStats.bottomLevelBuilt += 1
            }

            bottomLevelAccelerationStructures.append(blas)
            instanceWorldMatrices.append(item.worldMatrix)
            instancePrimitiveOffsets.append(UInt32(clamping: primitiveStart))
            instanceGeometryIndices.append(geometryIndex)
            primitiveCount += triangleCount
            memoryByteCount += blasMemory
            primitiveStart += triangleCount
        }

        guard !bottomLevelAccelerationStructures.isEmpty else {
            encoder.endEncoding()
            reset()
            return result(frame: nil)
        }

        guard let instanceBuffer = makeInstanceBuffer(worldMatrices: instanceWorldMatrices),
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
        // The top level is always rebuilt on a non-reused frame — it references the (possibly reused)
        // bottom-level set with this frame's instance transforms. Its cost is proportional to the
        // instance count, not the triangle count, which is what makes moving geometry cheap.
        buildStats.topLevelRebuilt = true

        memoryByteCount += topLevel.allocatedSize
        memoryByteCount += instanceBuffer.length
        memoryByteCount += instancePrimitiveOffsetBuffer.length
        memoryByteCount += scratchBuffers.reduce(0) { $0 + $1.length }
        let frame = MetalRTAccelerationStructureFrame(
            topLevelAccelerationStructure: topLevel,
            bottomLevelAccelerationStructures: bottomLevelAccelerationStructures,
            instancePrimitiveOffsetBuffer: instancePrimitiveOffsetBuffer,
            instanceGeometryIndices: instanceGeometryIndices,
            primitiveCount: primitiveCount,
            instanceCount: bottomLevelAccelerationStructures.count,
            memoryByteCount: memoryByteCount
        )
        blasCache = Self.retainingUnsubmitted(
            submitted: newBLASCache,
            previous: blasCache,
            byteBudget: Self.retainedUnsubmittedByteBudget
        )
        cachedGeometryKey = geometryKey
        cachedFrame = frame
        retainedResources = RetainedFrameResources(
            instanceBuffer: instanceBuffer,
            instancePrimitiveOffsetBuffer: instancePrimitiveOffsetBuffer,
            scratchBuffers: scratchBuffers
        )
        return result(frame: frame, buildStats: buildStats)
    }

    /// Merges this build's submitted entries with the still-useful ones from the previous cache.
    ///
    /// Submitted entries always survive. Unsubmitted ones are kept most-recently-submitted first until
    /// `byteBudget` is exhausted, so culled geometry keeps its structure across the frames it is out of
    /// view while a host that streams new geometry indefinitely still releases the old.
    private static func retainingUnsubmitted(
        submitted: [UUID: CachedBLAS],
        previous: [UUID: CachedBLAS],
        byteBudget: Int
    ) -> [UUID: CachedBLAS] {
        let unsubmitted = previous.filter { submitted[$0.key] == nil }
        guard !unsubmitted.isEmpty else { return submitted }

        var merged = submitted
        var retainedBytes = 0
        for (meshID, entry) in unsubmitted.sorted(by: { $0.value.lastUsedGeneration > $1.value.lastUsedGeneration }) {
            let bytes = entry.structure.allocatedSize + entry.memoryByteCount
            guard retainedBytes + bytes <= byteBudget else { break }
            retainedBytes += bytes
            merged[meshID] = entry
        }
        return merged
    }

    private func makeGeometryBuffers(from item: RenderGeometrySnapshot) -> GeometryBuffers? {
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
            triangleCount: triangleCount,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0)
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

    private func makeInstanceBuffer(worldMatrices: [Matrix4x4]) -> MTLBuffer? {
        var instances: [MTLAccelerationStructureInstanceDescriptor] = []
        instances.reserveCapacity(worldMatrices.count)
        for (index, worldMatrix) in worldMatrices.enumerated() {
            var descriptor = MTLAccelerationStructureInstanceDescriptor()
            descriptor.transformationMatrix = packedTransform(worldMatrix)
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
