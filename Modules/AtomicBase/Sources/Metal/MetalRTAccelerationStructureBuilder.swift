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
    /// Unique allocations used by this frame: AS allocated sizes and logical buffer lengths,
    /// including build scratch. Excludes unsubmitted cached generations and external/GPU-only readers.
    var memoryByteCount: Int
}

/// Per-frame acceleration-build accounting, proving the static/dynamic partition: a frame's cost is
/// proportional to the moved/deformed set plus the (cheap) top level, never the whole scene.
///
/// Classification is inferred, needing no host API: a mesh whose `(meshID, meshContentVersion)` is
/// already cached (including an earlier instance in this frame) counts as `bottomLevelReused`: its
/// geometry is unchanged, whether or not it moved;
/// one whose version bumped or that is new counts as `bottomLevelBuilt` (deformed/added geometry). The
/// top level is rebuilt whenever anything moved or the mesh set changed (`topLevelRebuilt`), and skipped
/// entirely when the whole frame is reused (`didReuseCachedFrame`).
struct MetalRTAccelerationStructureBuildStats: Equatable {
    /// Bottom-level structures built this frame (new or version-changed/deformed meshes).
    var bottomLevelBuilt: Int = 0
    /// Instance references reused from this/previous frame cache (unchanged geometry, moved or not).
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

/// Per-triangle vertex data attached to every bottom-level structure as Metal primitive data
/// (`MTLAccelerationStructureTriangleGeometryDescriptor.primitiveDataBuffer`), object space, in index
/// order. Mirrors `RTPrimitiveVertexData` in `RTShadows.metal`: six `packed_float3`, 72 bytes.
struct MetalRTPrimitiveVertexData {
    var p0: SIMD3<Float>
    var p1: SIMD3<Float>
    var p2: SIMD3<Float>
    var n0: SIMD3<Float>
    var n1: SIMD3<Float>
    var n2: SIMD3<Float>

    static let stride = 72
    static let zero = MetalRTPrimitiveVertexData(p0: .zero, p1: .zero, p2: .zero, n0: .zero, n1: .zero, n2: .zero)

    init(p0: SIMD3<Float>, p1: SIMD3<Float>, p2: SIMD3<Float>, n0: SIMD3<Float>, n1: SIMD3<Float>, n2: SIMD3<Float>) {
        self.p0 = p0; self.p1 = p1; self.p2 = p2; self.n0 = n0; self.n1 = n1; self.n2 = n2
    }

    init(p0: Vector3, p1: Vector3, p2: Vector3, n0: Vector3, n1: Vector3, n2: Vector3) {
        self.init(p0: SIMD3(p0.x, p0.y, p0.z), p1: SIMD3(p1.x, p1.y, p1.z), p2: SIMD3(p2.x, p2.y, p2.z),
                  n0: SIMD3(n0.x, n0.y, n0.z), n1: SIMD3(n1.x, n1.y, n1.z), n2: SIMD3(n2.x, n2.y, n2.z))
    }

    /// Appends the record's 72 contiguous bytes to `floats` (SIMD3<Float> has a 16-byte stride in Swift, so
    /// the record is serialized rather than copied).
    func append(to floats: inout [Float]) {
        append(p0, to: &floats)
        append(p1, to: &floats)
        append(p2, to: &floats)
        append(n0, to: &floats)
        append(n1, to: &floats)
        append(n2, to: &floats)
    }

    private func append(_ value: SIMD3<Float>, to floats: inout [Float]) {
        floats.append(value.x)
        floats.append(value.y)
        floats.append(value.z)
    }
}

final class MetalRTAccelerationStructureBuilder {
    private struct GeometryBuffers {
        var vertexBuffer: MTLBuffer
        var indexBuffer: MTLBuffer?
        /// Per-triangle vertex data (``MetalRTPrimitiveVertexData``) attached to the geometry as Metal
        /// primitive data, so any intersector — not just the path tracer with its own attribute
        /// buffer — can read a hit's vertex positions and normals. Mandatory like the vertex and
        /// index buffers: a failed allocation rejects the whole frame rather than publishing a
        /// structure whose hits carry no data.
        var primitiveDataBuffer: MTLBuffer
        var triangleCount: Int
        var memoryByteCount: Int
    }

    /// A bottom-level structure cached by the full immutable mesh-generation key. A moving object
    /// (transform changes, geometry unchanged) reuses it — only the cheap TLAS rebuilds; a deforming or
    /// animated mesh (version bump) rebuilds its small BLAS. Retains the local-space buffers that back it.
    private struct CachedBLAS {
        var structure: any MTLAccelerationStructure
        var vertexBuffer: MTLBuffer
        var indexBuffer: MTLBuffer?
        var primitiveDataBuffer: MTLBuffer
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

    /// Masks of instances the camera sees and of those hidden from it (`ptSeenInstanceMask`): only the path tracer's
    /// camera rays tell them apart, every other ray meets both.
    private static let seenInstanceMask: UInt32 = 1
    private static let hiddenInstanceMask: UInt32 = 2
    /// Bit 2 belongs only to raster shadow rays (RTShadows.metal). PT still sees the same geometry.
    private static let rasterShadowMask: UInt32 = 4

    private let device: MTLDevice
    /// Immutable experiment seam; changing a cached generation's build policy requires a new builder.
    private let bottomLevelUsage: MTLAccelerationStructureUsage
    /// Internal allocation seam for deterministic failure/recovery verification. Nil uses Metal.
    private let sharedBufferAllocator: ((UnsafeRawPointer, Int) -> MTLBuffer?)?
    private var cachedGeometryKey: PathTracerGeometryKey?
    private var cachedFrame: MetalRTAccelerationStructureFrame?
    private var retainedResources: RetainedFrameResources?
    /// Static-BLAS cache keyed by mesh id and content generation; several generations of one asset
    /// can coexist, and a static world is built once.
    ///
    /// Entries are retained **across submitted-set changes**, not just across frames. A host that culls
    /// its world (PVS, portals, streaming, visibility toggles) submits a different item set every frame
    /// as the camera moves; rebuilding this map from only the current frame's items meant a mesh that
    /// left the set for one frame lost its structure and was rebuilt from scratch on return — a
    /// continuous, scene-sized rebuild on a world where nothing but the camera moved.
    private var blasCache: [RenderMeshResourceKey: CachedBLAS] = [:]
    private var retainedUnsubmittedMemoryByteCount = 0
    /// Increments once per build so retained-but-unsubmitted entries can be aged out.
    private var buildGeneration: UInt64 = 0

    /// Bytes of bottom-level structures (plus their retained vertex/index buffers) kept for geometry the
    /// current frame did **not** submit. Sized to hold a typical culled world's off-screen half; past it
    /// the least-recently-submitted entries are released, so a streaming host cannot grow this without
    /// bound. Submitted geometry is never evicted regardless of this budget.
    static let retainedUnsubmittedByteBudget = 256 * 1024 * 1024

    /// What one portion of ``buildMissingMeshes(of:commandBuffer:)`` builds at most: about a millisecond of the
    /// render worker and of the GPU each (M4 Pro). Packing grows with the triangles, encoding with the meshes.
    static let portionTriangleCount = 16_384
    static let portionMeshCount = 24

    enum PortionResult {
        /// Every mesh has its structure, and none was built in this call.
        case complete
        /// Some were built; the caller asks again in its next frame.
        case partial
        case failed
    }

    init(device: MTLDevice, sharedBufferAllocator: ((UnsafeRawPointer, Int) -> MTLBuffer?)? = nil,
         bottomLevelUsage: MTLAccelerationStructureUsage = .preferFastBuild) {
        self.device = device
        self.sharedBufferAllocator = sharedBufferAllocator
        self.bottomLevelUsage = bottomLevelUsage
    }

    var isSupported: Bool {
        device.supportsRaytracing
    }

    /// Unique builder-owned residency, including unsubmitted cached generations. AS sizes and
    /// logical buffer lengths are category accounting, not process footprint or allocator overhead.
    /// External frames/command readers can retain allocations after this builder releases them.
    var memoryByteCount: Int {
        (cachedFrame?.memoryByteCount ?? 0) + retainedUnsubmittedMemoryByteCount
    }

    func reset() {
        cachedGeometryKey = nil
        cachedFrame = nil
        retainedResources = nil
        blasCache.removeAll()
        retainedUnsubmittedMemoryByteCount = 0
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
        var instances: [RenderGeometrySnapshot] = []
        var instancePrimitiveOffsets: [UInt32] = []
        var instanceGeometryIndices: [Int] = []
        buildGeneration &+= 1
        var newBLASCache: [RenderMeshResourceKey: CachedBLAS] = [:]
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

            let key = RenderMeshResourceKey(meshID: item.meshID, contentVersion: item.meshContentVersion)
            let blas: any MTLAccelerationStructure
            let triangleCount: Int
            if let current = newBLASCache[key] {
                // A previous instance already resolved/built this immutable generation. The TLAS
                // still gets a separate transform/primitive offset; the allocation is counted once.
                blas = current.structure
                triangleCount = current.triangleCount
                buildStats.bottomLevelReused += 1
            } else {
                var entry: CachedBLAS
                if let cached = blasCache[key] {
                    entry = cached
                    entry.lastUsedGeneration = buildGeneration
                    buildStats.bottomLevelReused += 1
                } else {
                    guard let built = buildMesh(item, encoder: encoder, scratchBuffers: &scratchBuffers) else {
                        // A missing mesh would misrepresent the scene and cache that partial result
                        // as complete. Let the caller fall back, then rebuild the whole next attempt.
                        encoder.endEncoding()
                        reset()
                        return result(frame: nil)
                    }
                    entry = built
                    buildStats.bottomLevelBuilt += 1
                }
                newBLASCache[key] = entry
                blas = entry.structure
                triangleCount = entry.triangleCount
                memoryByteCount += entry.structure.allocatedSize + entry.memoryByteCount
            }

            bottomLevelAccelerationStructures.append(blas)
            instances.append(item)
            instancePrimitiveOffsets.append(UInt32(clamping: primitiveStart))
            instanceGeometryIndices.append(geometryIndex)
            primitiveCount += triangleCount
            primitiveStart += triangleCount
        }

        guard !bottomLevelAccelerationStructures.isEmpty else {
            encoder.endEncoding()
            reset()
            return result(frame: nil)
        }

        guard let instanceBuffer = makeInstanceBuffer(items: instances),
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
        let retained = Self.retainingUnsubmitted(
            submitted: newBLASCache,
            previous: blasCache,
            byteBudget: Self.retainedUnsubmittedByteBudget
        )
        blasCache = retained.entries
        retainedUnsubmittedMemoryByteCount = retained.byteCount
        cachedGeometryKey = geometryKey
        cachedFrame = frame
        retainedResources = RetainedFrameResources(
            instanceBuffer: instanceBuffer,
            instancePrimitiveOffsetBuffer: instancePrimitiveOffsetBuffer,
            scratchBuffers: scratchBuffers
        )
        return result(frame: frame, buildStats: buildStats)
    }

    /// Builds the structures of the meshes `snapshot` has and the cache lacks, as many as one live frame can
    /// take: a scene met for the first time would otherwise hold a frame for all of them. Once the portion is
    /// ``PortionResult/complete``, ``makeFrame(snapshot:commandBuffer:)`` has only the top level left to build.
    func buildMissingMeshes(of snapshot: SceneRenderSnapshot, commandBuffer: MTLCommandBuffer) -> PortionResult {
        guard isSupported else { return .failed }
        if cachedFrame != nil, cachedGeometryKey == PathTracerGeometryKey(snapshot: snapshot) { return .complete }

        var encoder: MTLAccelerationStructureCommandEncoder?
        defer { encoder?.endEncoding() }
        var scratchBuffers: [MTLBuffer] = []
        var triangleCount = 0
        for item in snapshot.items where item.triangleCount > 0 {
            let key = RenderMeshResourceKey(meshID: item.meshID, contentVersion: item.meshContentVersion)
            guard blasCache[key] == nil else { continue }

            // A mesh larger than a portion goes alone.
            let isFull = scratchBuffers.count >= Self.portionMeshCount
                || (triangleCount > 0 && triangleCount + item.triangleCount > Self.portionTriangleCount)
            if isFull { return .partial }

            encoder = encoder ?? commandBuffer.makeAccelerationStructureCommandEncoder()
            guard let encoder, let built = buildMesh(item, encoder: encoder, scratchBuffers: &scratchBuffers) else {
                return .failed
            }
            blasCache[key] = built
            // Until a frame takes them in, they count as the unsubmitted ones do.
            retainedUnsubmittedMemoryByteCount += built.structure.allocatedSize + built.memoryByteCount
            triangleCount += item.triangleCount
        }
        return scratchBuffers.isEmpty ? .complete : .partial
    }

    /// Packs `item`'s mesh and encodes its structure, for this build generation; nil when Metal refuses.
    private func buildMesh(_ item: RenderGeometrySnapshot, encoder: MTLAccelerationStructureCommandEncoder,
                           scratchBuffers: inout [MTLBuffer]) -> CachedBLAS? {
        guard let buffers = makeGeometryBuffers(from: item),
              let structure = encodeBottomLevelAccelerationStructure(
                geometryBuffers: buffers, encoder: encoder, scratchBuffers: &scratchBuffers) else { return nil }

        return CachedBLAS(
            structure: structure,
            vertexBuffer: buffers.vertexBuffer,
            indexBuffer: buffers.indexBuffer,
            primitiveDataBuffer: buffers.primitiveDataBuffer,
            triangleCount: buffers.triangleCount,
            memoryByteCount: buffers.memoryByteCount,
            lastUsedGeneration: buildGeneration
        )
    }

    /// Merges this build's submitted entries with the still-useful ones from the previous cache.
    ///
    /// Submitted entries always survive. Unsubmitted ones are kept most-recently-submitted first until
    /// `byteBudget` is exhausted, so culled geometry keeps its structure across the frames it is out of
    /// view while a host that streams new geometry indefinitely still releases the old.
    private static func retainingUnsubmitted(
        submitted: [RenderMeshResourceKey: CachedBLAS],
        previous: [RenderMeshResourceKey: CachedBLAS],
        byteBudget: Int
    ) -> (entries: [RenderMeshResourceKey: CachedBLAS], byteCount: Int) {
        let unsubmitted = previous.filter { submitted[$0.key] == nil }
        guard !unsubmitted.isEmpty else { return (submitted, 0) }

        var merged = submitted
        var retainedBytes = 0
        for (meshID, entry) in unsubmitted.sorted(by: { $0.value.lastUsedGeneration > $1.value.lastUsedGeneration }) {
            let bytes = entry.structure.allocatedSize + entry.memoryByteCount
            guard retainedBytes + bytes <= byteBudget else { break }
            retainedBytes += bytes
            merged[meshID] = entry
        }
        return (merged, retainedBytes)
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

        // Object-space vertex positions and normals per triangle, in index order (primitive i is
        // indices 3i…3i+2), so a hit's `primitive_data` gives the smooth surface the vertex normals
        // describe without any per-consumer attribute buffer. A vertex without a normal falls back to
        // the face normal, which makes its Phong displacement zero.
        guard let primitiveDataBuffer = makePrimitiveDataBuffer(from: item, triangleCount: triangleCount) else {
            return nil
        }

        return GeometryBuffers(
            vertexBuffer: vertexBuffer,
            indexBuffer: indexBuffer,
            primitiveDataBuffer: primitiveDataBuffer,
            triangleCount: triangleCount,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0) + primitiveDataBuffer.length
        )
    }

    private func makePrimitiveDataBuffer(from item: RenderGeometrySnapshot, triangleCount: Int) -> MTLBuffer? {
        let vertices = item.vertices
        var packed = [Float]()
        packed.reserveCapacity(triangleCount * MetalRTPrimitiveVertexData.stride / MemoryLayout<Float>.stride)
        for triangle in 0..<triangleCount {
            let base = triangle * 3
            let i0: Int, i1: Int, i2: Int
            if item.indices.isEmpty {
                (i0, i1, i2) = (base, base + 1, base + 2)
            } else if base + 2 < item.indices.count {
                (i0, i1, i2) = (Int(item.indices[base]), Int(item.indices[base + 1]), Int(item.indices[base + 2]))
            } else {
                MetalRTPrimitiveVertexData.zero.append(to: &packed)
                continue
            }
            guard vertices.indices.contains(i0), vertices.indices.contains(i1), vertices.indices.contains(i2) else {
                MetalRTPrimitiveVertexData.zero.append(to: &packed)
                continue
            }
            let p0 = vertices[i0].position, p1 = vertices[i1].position, p2 = vertices[i2].position
            let faceCross = Vector3.cross(p1 - p0, p2 - p0)
            let faceNormal = faceCross.length() > 0 ? faceCross.normalized() : Vector3(0, 1, 0)
            func normal(_ vertex: Vertex) -> Vector3 {
                vertex.normal.length() > 1e-6 ? vertex.normal.normalized() : faceNormal
            }
            let record = MetalRTPrimitiveVertexData(
                p0: p0, p1: p1, p2: p2,
                n0: normal(vertices[i0]), n1: normal(vertices[i1]), n2: normal(vertices[i2])
            )
            record.append(to: &packed)
        }
        return makeBuffer(from: packed)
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
        geometryDescriptor.primitiveDataBuffer = geometryBuffers.primitiveDataBuffer
        geometryDescriptor.primitiveDataStride = MetalRTPrimitiveVertexData.stride
        geometryDescriptor.primitiveDataElementSize = MetalRTPrimitiveVertexData.stride

        let descriptor = MTLPrimitiveAccelerationStructureDescriptor()
        descriptor.usage = bottomLevelUsage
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

    private func makeInstanceBuffer(items: [RenderGeometrySnapshot]) -> MTLBuffer? {
        var instances: [MTLAccelerationStructureInstanceDescriptor] = []
        instances.reserveCapacity(items.count)
        for (index, item) in items.enumerated() {
            var descriptor = MTLAccelerationStructureInstanceDescriptor()
            descriptor.transformationMatrix = packedTransform(item.worldMatrix)
            descriptor.options = [.opaque]
            let visibility = item.isHiddenFromCamera ? Self.hiddenInstanceMask : Self.seenInstanceMask
            descriptor.mask = visibility | (item.castsRasterShadows ? Self.rasterShadowMask : 0)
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
            if let sharedBufferAllocator { return sharedBufferAllocator(baseAddress, bytes.count) }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
    }
}
