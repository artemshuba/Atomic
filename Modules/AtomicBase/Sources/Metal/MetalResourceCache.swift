import Foundation
import Metal

/// Renderer-owned GPU resource cache.
///
/// The cache is not internally synchronized. `MetalRenderer` currently mutates it from the main
/// actor; future off-main encoding must keep all cache access serialized through the renderer's
/// preparation/encoding pipeline.
final class MetalResourceCache: @unchecked Sendable {
    private let device: MTLDevice
    private let textureLoader: TextureLoader

    private var meshBufferCache: [UUID: GPUMeshBuffers] = [:]
    private var meshBufferCacheIndex = MeshBufferCacheIndex()
    private var textureResourceCache: [TextureReference: MTLTexture] = [:]
    private var failedTextureReferences: Set<TextureReference> = []

    init(device: MTLDevice) {
        self.device = device
        self.textureLoader = TextureLoader(device: device)
    }

    var meshBufferCacheCount: Int {
        meshBufferCacheIndex.count
    }

    var meshBufferMemoryByteCount: Int {
        meshBufferCacheIndex.memoryByteCount
    }

    var textureResourceCacheCount: Int {
        textureResourceCache.count
    }

    func textureResourceMemoryByteCount(additionalByteCount: Int = 0) -> Int {
        textureResourceCache.values.reduce(additionalByteCount) { $0 + $1.allocatedSize }
    }

    func clear() {
        meshBufferCache.removeAll()
        meshBufferCacheIndex.removeAll()
        textureResourceCache.removeAll()
        failedTextureReferences.removeAll()
    }

    func resolveTexture(_ reference: TextureReference?, stats: inout RendererStats) -> MTLTexture? {
        guard let reference else { return nil }
        guard !failedTextureReferences.contains(reference) else { return nil }

        if let cached = textureResourceCache[reference] {
            stats.textureCacheHitCount += 1
            return cached
        }

        stats.textureCacheMissCount += 1
        guard let texture = try? textureLoader.loadTexture(reference) else {
            failedTextureReferences.insert(reference)
            return nil
        }

        textureResourceCache[reference] = texture
        stats.textureUploadCount += 1
        return texture
    }

    func pruneTextureResourceCache(retaining activeTextureReferences: Set<TextureReference>, stats: inout RendererStats) {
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

    func cachedBuffers(for key: RenderMeshResourceKey, stats: inout RendererStats) -> GPUMeshBuffers? {
        guard let cached = meshBufferCache[key.meshID], cached.contentVersion == key.contentVersion else {
            stats.meshCacheMissCount += 1
            return nil
        }
        stats.meshCacheHitCount += 1
        return cached
    }

    func cachedBuffers(for key: RenderMeshResourceKey) -> GPUMeshBuffers? {
        guard let cached = meshBufferCache[key.meshID], cached.contentVersion == key.contentVersion else {
            return nil
        }
        return cached
    }

    func pruneMeshBufferCache(retaining activeMeshIDs: Set<UUID>) {
        let staleIDs = meshBufferCacheIndex.prune(retaining: activeMeshIDs)
        for id in staleIDs {
            meshBufferCache.removeValue(forKey: id)
        }
    }
}
