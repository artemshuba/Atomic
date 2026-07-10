import Foundation
import Metal

/// Value payload for creating renderer-owned mesh buffers away from the main actor.
///
/// The main actor may read live ``Mesh`` values to produce this request, but Metal buffer creation can
/// happen later on the render worker without touching live scene state.
struct MetalMeshBufferUploadRequest: Sendable {
    let key: RenderMeshResourceKey
    let vertices: [Vertex]
    let indices: [UInt32]
    let vertexContentVersion: UInt64
    let topologyContentVersion: UInt64

    init(mesh: Mesh) {
        self.key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        self.vertices = mesh.vertices
        self.indices = mesh.indices
        self.vertexContentVersion = mesh.vertexContentVersion
        self.topologyContentVersion = mesh.topologyContentVersion
    }
}

/// Renderer-owned GPU resource cache.
///
/// The renderer still keeps one off-main frame in flight, but the cache also serializes its
/// dictionaries internally so async encoding cannot race with main-side cleanup.
final class MetalResourceCache: @unchecked Sendable {
    private static let logger = AtomicLog.logger("MetalResourceCache")

    let device: MTLDevice
    private let textureLoader: TextureLoader
    private let lock = NSLock()

    /// One reusable allocation per live frame slot. A slot is returned by the frame pacer only after
    /// its command buffer completes, so rewriting that slot cannot race a GPU read from an older frame.
    /// Static meshes keep using `current` and therefore occupy only the first slot they touch.
    private struct MeshBufferPool {
        var current: GPUMeshBuffers
        var buffersByFrameSlot: [Int: GPUMeshBuffers]

        var memoryByteCount: Int {
            buffersByFrameSlot.values.reduce(0) { $0 + $1.memoryByteCount }
        }
    }

    private var meshBufferCache: [UUID: MeshBufferPool] = [:]
    private var meshBufferCacheIndex = MeshBufferCacheIndex()
    private var textureResourceCache: [TextureReference: MTLTexture] = [:]
    private struct DynamicTextureResource {
        var texture: MTLTexture
        var revision: UInt64
    }
    private var dynamicTextureResourceCache: [TextureReference: DynamicTextureResource] = [:]
    private var failedTextureReferences: Set<TextureReference> = []

    init(device: MTLDevice) {
        self.device = device
        self.textureLoader = TextureLoader(device: device)
    }

    var meshBufferCacheCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return meshBufferCacheIndex.count
    }

    var meshBufferMemoryByteCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return meshBufferCacheIndex.memoryByteCount
    }

    var textureResourceCacheCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return textureResourceCache.count + dynamicTextureResourceCache.count
    }

    func textureResourceMemoryByteCount(additionalByteCount: Int = 0) -> Int {
        lock.lock()
        defer { lock.unlock() }
        let staticBytes = textureResourceCache.values.reduce(additionalByteCount) { $0 + $1.allocatedSize }
        return dynamicTextureResourceCache.values.reduce(staticBytes) { $0 + $1.texture.allocatedSize }
    }

    func clear() {
        lock.lock()
        defer { lock.unlock() }
        meshBufferCache.removeAll()
        meshBufferCacheIndex.removeAll()
        textureResourceCache.removeAll()
        dynamicTextureResourceCache.removeAll()
        failedTextureReferences.removeAll()
    }

    func resolveTexture(_ reference: TextureReference?, stats: inout RendererStats) -> MTLTexture? {
        guard let reference else { return nil }
        if case .dynamic(let asset) = reference.source {
            return resolveDynamicTexture(reference, asset: asset, stats: &stats)
        }
        lock.lock()
        guard !failedTextureReferences.contains(reference) else {
            lock.unlock()
            return nil
        }
        if let cached = textureResourceCache[reference] {
            stats.textureCacheHitCount += 1
            lock.unlock()
            return cached
        }
        lock.unlock()

        // Load outside the lock: texture loading is disk I/O + decode, and holding the cache
        // lock across it would stall every other cache client for the duration. Two threads may
        // race to load the same reference; the double-checked insert below keeps one winner.
        stats.textureCacheMissCount += 1
        let texture: MTLTexture
        do {
            texture = try textureLoader.loadTexture(reference)
        } catch {
            lock.lock()
            let isFirstFailure = failedTextureReferences.insert(reference).inserted
            lock.unlock()
            if isFirstFailure {
                Self.logger.error(
                    "Texture load failed for \(Self.logName(for: reference)): \(error)"
                )
            }
            return nil
        }

        lock.lock()
        if let cached = textureResourceCache[reference] {
            lock.unlock()
            return cached
        }
        textureResourceCache[reference] = texture
        lock.unlock()
        stats.textureUploadCount += 1
        return texture
    }

    private func resolveDynamicTexture(
        _ reference: TextureReference,
        asset: DynamicTextureAsset,
        stats: inout RendererStats
    ) -> MTLTexture? {
        lock.lock()
        guard !failedTextureReferences.contains(reference) else {
            lock.unlock()
            return nil
        }
        if var cached = dynamicTextureResourceCache[reference] {
            // Serialize updates for this stable allocation. Region replacement and per-slice mip generation
            // happen only when the asset revision advanced; an unchanged frame is a normal cache hit.
            let update = textureLoader.updateTexture(cached.texture, from: asset, after: cached.revision)
            cached.revision = update.revision
            dynamicTextureResourceCache[reference] = cached
            lock.unlock()
            stats.textureCacheHitCount += 1
            if update.uploadedByteCount > 0 { stats.textureUploadCount += 1 }
            return cached.texture
        }
        lock.unlock()

        stats.textureCacheMissCount += 1
        guard let created = textureLoader.createTexture(from: asset, colorEncoding: reference.colorEncoding) else {
            lock.lock()
            let isFirstFailure = failedTextureReferences.insert(reference).inserted
            lock.unlock()
            if isFirstFailure {
                Self.logger.error("Dynamic texture creation failed for \(asset.id.uuidString)")
            }
            return nil
        }

        lock.lock()
        if let cached = dynamicTextureResourceCache[reference] {
            lock.unlock()
            return cached.texture
        }
        dynamicTextureResourceCache[reference] = DynamicTextureResource(
            texture: created.texture,
            revision: created.revision
        )
        lock.unlock()
        stats.textureUploadCount += 1
        return created.texture
    }

    private static func logName(for reference: TextureReference) -> String {
        switch reference.source {
        case .file(let url):
            return url.path
        case .generated:
            return "generated texture"
        case .dynamic(let asset):
            return "dynamic texture \(asset.id.uuidString)"
        }
    }

    func pruneTextureResourceCache(retaining activeTextureReferences: Set<TextureReference>, stats: inout RendererStats) {
        lock.lock()
        defer { lock.unlock() }
        let staleReferences = textureResourceCache.keys.filter { !activeTextureReferences.contains($0) }
        let staleDynamicReferences = dynamicTextureResourceCache.keys.filter {
            !activeTextureReferences.contains($0)
        }
        guard !staleReferences.isEmpty || !staleDynamicReferences.isEmpty else {
            failedTextureReferences = failedTextureReferences.filter { activeTextureReferences.contains($0) }
            return
        }

        for reference in staleReferences {
            textureResourceCache.removeValue(forKey: reference)
        }
        for reference in staleDynamicReferences {
            dynamicTextureResourceCache.removeValue(forKey: reference)
        }
        failedTextureReferences = failedTextureReferences.filter { activeTextureReferences.contains($0) }
        stats.texturePruneCount += staleReferences.count + staleDynamicReferences.count
    }

    func buffers(for mesh: Mesh, frameSlot: Int = 0, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        if let cached = meshBufferCache[mesh.id], cached.current.contentVersion == mesh.contentVersion {
            stats.meshCacheHitCount += 1
            return cached.current
        }
        stats.meshCacheMissCount += 1

        let existing = meshBufferCache[mesh.id]?.buffersByFrameSlot[frameSlot]
        guard let buffers = makeOrUpdateBuffers(
            vertices: mesh.vertices,
            indices: mesh.indices,
            contentVersion: mesh.contentVersion,
            vertexContentVersion: mesh.vertexContentVersion,
            topologyContentVersion: mesh.topologyContentVersion,
            reusing: existing,
            stats: &stats
        ) else { return nil }
        updatePool(meshID: mesh.id, frameSlot: frameSlot, buffers: buffers)
        stats.meshUploadCount += 1
        return buffers
    }

    func hasValidBuffers(for key: RenderMeshResourceKey) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key.meshID] else { return false }
        return cached.current.contentVersion == key.contentVersion
    }

    func uploadBuffers(
        for requests: [MetalMeshBufferUploadRequest],
        frameSlot: Int = 0,
        stats: inout RendererStats
    ) {
        for request in requests {
            _ = uploadBuffers(for: request, frameSlot: frameSlot, stats: &stats)
        }
    }

    func uploadBuffers(
        for request: MetalMeshBufferUploadRequest,
        frameSlot: Int = 0,
        stats: inout RendererStats
    ) -> GPUMeshBuffers? {
        lock.lock()
        if let cached = meshBufferCache[request.key.meshID],
           cached.current.contentVersion == request.key.contentVersion {
            lock.unlock()
            return cached.current
        }
        let existing = meshBufferCache[request.key.meshID]?.buffersByFrameSlot[frameSlot]
        guard let buffers = makeOrUpdateBuffers(
            vertices: request.vertices,
            indices: request.indices,
            contentVersion: request.key.contentVersion,
            vertexContentVersion: request.vertexContentVersion,
            topologyContentVersion: request.topologyContentVersion,
            reusing: existing,
            stats: &stats
        ) else {
            lock.unlock()
            return nil
        }
        updatePool(meshID: request.key.meshID, frameSlot: frameSlot, buffers: buffers)
        lock.unlock()

        stats.meshUploadCount += 1
        return buffers
    }

    func cachedBuffers(for key: RenderMeshResourceKey, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key.meshID], cached.current.contentVersion == key.contentVersion else {
            stats.meshCacheMissCount += 1
            return nil
        }
        stats.meshCacheHitCount += 1
        return cached.current
    }

    func cachedBuffers(for key: RenderMeshResourceKey) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key.meshID], cached.current.contentVersion == key.contentVersion else {
            return nil
        }
        return cached.current
    }

    func pruneMeshBufferCache(retaining activeMeshIDs: Set<UUID>) {
        lock.lock()
        defer { lock.unlock() }
        let staleIDs = meshBufferCacheIndex.prune(retaining: activeMeshIDs)
        for id in staleIDs {
            meshBufferCache.removeValue(forKey: id)
        }
    }

    /// Rewrites a completed frame slot when its allocation still fits, growing only the buffers whose
    /// capacity is insufficient. The caller holds `lock` for the entire operation.
    private func makeOrUpdateBuffers(
        vertices: [Vertex],
        indices: [UInt32],
        contentVersion: UInt64,
        vertexContentVersion: UInt64,
        topologyContentVersion: UInt64,
        reusing existing: GPUMeshBuffers?,
        stats: inout RendererStats
    ) -> GPUMeshBuffers? {
        let vertexBuffer: MTLBuffer
        if let existing,
           existing.vertexContentVersion == vertexContentVersion,
           existing.vertexCount == vertices.count {
            vertexBuffer = existing.vertexBuffer
        } else {
            guard let updated = makeOrUpdateBuffer(values: vertices, reusing: existing?.vertexBuffer) else {
                return nil
            }
            vertexBuffer = updated
        }
        let indexBuffer: MTLBuffer?
        if indices.isEmpty {
            indexBuffer = nil
        } else if let existing,
                  existing.topologyContentVersion == topologyContentVersion,
                  existing.indexCount == indices.count,
                  let cached = existing.indexBuffer {
            indexBuffer = cached
        } else {
            guard let updated = makeOrUpdateBuffer(values: indices, reusing: existing?.indexBuffer) else {
                return nil
            }
            indexBuffer = updated
            stats.meshIndexUploadCount += 1
        }
        return GPUMeshBuffers(
            vertexBuffer: vertexBuffer,
            indexBuffer: indexBuffer,
            vertexCount: vertices.count,
            indexCount: indices.count,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0),
            contentVersion: contentVersion,
            vertexContentVersion: vertexContentVersion,
            topologyContentVersion: topologyContentVersion
        )
    }

    private func makeOrUpdateBuffer<Element>(values: [Element], reusing existing: MTLBuffer?) -> MTLBuffer? {
        let byteCount = values.count * MemoryLayout<Element>.stride
        guard byteCount > 0 else { return nil }
        if let existing, existing.length >= byteCount {
            values.withUnsafeBytes { bytes in
                guard let source = bytes.baseAddress else { return }
                existing.contents().copyMemory(from: source, byteCount: byteCount)
            }
            return existing
        }
        return values.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: source, length: byteCount, options: .storageModeShared)
        }
    }

    private func updatePool(meshID: UUID, frameSlot: Int, buffers: GPUMeshBuffers) {
        var pool = meshBufferCache[meshID] ?? MeshBufferPool(current: buffers, buffersByFrameSlot: [:])
        pool.current = buffers
        pool.buffersByFrameSlot[frameSlot] = buffers
        meshBufferCache[meshID] = pool
        meshBufferCacheIndex.insert(meshID, memoryByteCount: pool.memoryByteCount)
    }
}
