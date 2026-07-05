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

    init(mesh: Mesh) {
        self.key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        self.vertices = mesh.vertices
        self.indices = mesh.indices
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

    private var meshBufferCache: [UUID: GPUMeshBuffers] = [:]
    private var meshBufferCacheIndex = MeshBufferCacheIndex()
    private var textureResourceCache: [TextureReference: MTLTexture] = [:]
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
        return textureResourceCache.count
    }

    func textureResourceMemoryByteCount(additionalByteCount: Int = 0) -> Int {
        lock.lock()
        defer { lock.unlock() }
        return textureResourceCache.values.reduce(additionalByteCount) { $0 + $1.allocatedSize }
    }

    func clear() {
        lock.lock()
        defer { lock.unlock() }
        meshBufferCache.removeAll()
        meshBufferCacheIndex.removeAll()
        textureResourceCache.removeAll()
        failedTextureReferences.removeAll()
    }

    func resolveTexture(_ reference: TextureReference?, stats: inout RendererStats) -> MTLTexture? {
        guard let reference else { return nil }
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
                    "Texture load failed for \(Self.logName(for: reference), privacy: .public): \(error, privacy: .public)"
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

    private static func logName(for reference: TextureReference) -> String {
        switch reference.source {
        case .file(let url):
            return url.path
        case .generated:
            return "generated texture"
        }
    }

    func pruneTextureResourceCache(retaining activeTextureReferences: Set<TextureReference>, stats: inout RendererStats) {
        lock.lock()
        defer { lock.unlock() }
        let staleReferences = textureResourceCache.keys.filter { !activeTextureReferences.contains($0) }
        guard !staleReferences.isEmpty else {
            failedTextureReferences = failedTextureReferences.filter { activeTextureReferences.contains($0) }
            return
        }

        for reference in staleReferences {
            textureResourceCache.removeValue(forKey: reference)
        }
        failedTextureReferences = failedTextureReferences.filter { activeTextureReferences.contains($0) }
        stats.texturePruneCount += staleReferences.count
    }

    func buffers(for mesh: Mesh, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        if let cached = meshBufferCache[mesh.id], cached.contentVersion == mesh.contentVersion {
            stats.meshCacheHitCount += 1
            return cached
        }
        stats.meshCacheMissCount += 1

        guard let vertexBuffer = device.makeBuffer(
            bytes: mesh.vertices,
            length: mesh.vertices.count * MemoryLayout<Vertex>.stride,
            options: .storageModeShared
        ) else {
            return nil
        }

        let indexBuffer: MTLBuffer?
        if mesh.indices.isEmpty {
            indexBuffer = nil
        } else {
            indexBuffer = device.makeBuffer(
                bytes: mesh.indices,
                length: mesh.indices.count * MemoryLayout<UInt32>.stride,
                options: .storageModeShared
            )
        }

        let buffers = GPUMeshBuffers(
            vertexBuffer: vertexBuffer,
            indexBuffer: indexBuffer,
            vertexCount: mesh.vertices.count,
            indexCount: mesh.indices.count,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0),
            contentVersion: mesh.contentVersion
        )
        meshBufferCache[mesh.id] = buffers
        meshBufferCacheIndex.insert(mesh.id, memoryByteCount: buffers.memoryByteCount)
        stats.meshUploadCount += 1
        return buffers
    }

    func hasValidBuffers(for key: RenderMeshResourceKey) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key.meshID] else { return false }
        return cached.contentVersion == key.contentVersion
    }

    func uploadBuffers(for requests: [MetalMeshBufferUploadRequest], stats: inout RendererStats) {
        for request in requests {
            _ = uploadBuffers(for: request, stats: &stats)
        }
    }

    func uploadBuffers(for request: MetalMeshBufferUploadRequest, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        if let cached = meshBufferCache[request.key.meshID],
           cached.contentVersion == request.key.contentVersion {
            lock.unlock()
            return cached
        }
        lock.unlock()

        guard let vertexBuffer = device.makeBuffer(
            bytes: request.vertices,
            length: request.vertices.count * MemoryLayout<Vertex>.stride,
            options: .storageModeShared
        ) else {
            return nil
        }

        let indexBuffer: MTLBuffer?
        if request.indices.isEmpty {
            indexBuffer = nil
        } else {
            indexBuffer = device.makeBuffer(
                bytes: request.indices,
                length: request.indices.count * MemoryLayout<UInt32>.stride,
                options: .storageModeShared
            )
        }

        let buffers = GPUMeshBuffers(
            vertexBuffer: vertexBuffer,
            indexBuffer: indexBuffer,
            vertexCount: request.vertices.count,
            indexCount: request.indices.count,
            memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0),
            contentVersion: request.key.contentVersion
        )

        lock.lock()
        if let cached = meshBufferCache[request.key.meshID],
           cached.contentVersion == request.key.contentVersion {
            lock.unlock()
            return cached
        }
        meshBufferCache[request.key.meshID] = buffers
        meshBufferCacheIndex.insert(request.key.meshID, memoryByteCount: buffers.memoryByteCount)
        lock.unlock()

        stats.meshUploadCount += 1
        return buffers
    }

    func cachedBuffers(for key: RenderMeshResourceKey, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key.meshID], cached.contentVersion == key.contentVersion else {
            stats.meshCacheMissCount += 1
            return nil
        }
        stats.meshCacheHitCount += 1
        return cached
    }

    func cachedBuffers(for key: RenderMeshResourceKey) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key.meshID], cached.contentVersion == key.contentVersion else {
            return nil
        }
        return cached
    }

    func pruneMeshBufferCache(retaining activeMeshIDs: Set<UUID>) {
        lock.lock()
        defer { lock.unlock() }
        let staleIDs = meshBufferCacheIndex.prune(retaining: activeMeshIDs)
        for id in staleIDs {
            meshBufferCache.removeValue(forKey: id)
        }
    }
}
