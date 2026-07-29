// atomic-feature: geometry.streaming_meshes

import Foundation
import Metal

/// Lifetime domain for dynamic textures prepared onto a raster command buffer.
///
/// Live allocations are reused only after the frame pacer returns that slot on GPU completion. Offscreen
/// command buffers can commit before, after, or not at all relative to a live frame, so they always receive
/// isolated allocations that never publish speculative revision state into the shared cache.
enum DynamicTexturePreparationScope: Sendable, Equatable {
    case liveFrameSlot(Int)
    /// Persistent interactive render surface whose API forbids a second submission until the previous
    /// command buffer completes.
    case serialSurface(UUID)
    case isolated
}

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
    private enum DynamicTextureAllocationSlot: Hashable {
        case synchronous
        case liveFrame(Int)
        case serialSurface(UUID)
    }
    private struct DynamicTextureResource {
        var texture: MTLTexture
        /// Last revision known to have reached the GPU. `nil` means an initial serial-surface upload was
        /// encoded but has not completed (or its command buffer failed), so the next use must upload full.
        var revision: UInt64?
        /// Identifies the newest completion-gated upload encoded for this allocation. An older command
        /// buffer handler must not publish over a newer retry if frame-slot/surface reuse wins the race.
        var pendingUploadToken: UInt64?
    }
    private struct DynamicTextureResourcePool {
        var allocations: [DynamicTextureAllocationSlot: DynamicTextureResource] = [:]

        var memoryByteCount: Int {
            allocations.values.reduce(0) { $0 + $1.texture.allocatedSize }
        }
    }
    /// Allocation-stable key (`TextureReference` deliberately ignores a pinned dynamic revision) → one
    /// synchronous allocation plus one allocation per live frame slot that has touched the texture.
    private var dynamicTextureResourceCache: [TextureReference: DynamicTextureResourcePool] = [:]
    private var nextDynamicUploadToken: UInt64 = 0
    private var failedTextureReferences: Set<TextureReference> = []
    /// Exact allocations preflighted for the command buffer currently being encoded on each render thread.
    /// This is a map, not a membership set: offscreen frames and separate live frame slots may bind different
    /// MTLTextures for the same stable logical reference.
    private var preparedDynamicTexturesByThread: [ObjectIdentifier: [TextureReference: MTLTexture]] = [:]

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
            + dynamicTextureResourceCache.values.reduce(0) { $0 + $1.allocations.count }
    }

    /// Diagnostic guard used by tests: long-lived cache keys must never own frame-pinned pixel bytes.
    var dynamicTextureCacheKeySnapshotByteCount: Int {
        lock.lock()
        defer { lock.unlock() }
        let dynamicBytes = dynamicTextureResourceCache.keys.reduce(0) {
            $0 + ($1.dynamicFrameSnapshot?.bytes.count ?? 0)
        }
        let failedBytes = failedTextureReferences.reduce(0) {
            $0 + ($1.dynamicFrameSnapshot?.bytes.count ?? 0)
        }
        return dynamicBytes + failedBytes
    }

    func textureResourceMemoryByteCount(additionalByteCount: Int = 0) -> Int {
        lock.lock()
        defer { lock.unlock() }
        let staticBytes = textureResourceCache.values.reduce(additionalByteCount) { $0 + $1.allocatedSize }
        return dynamicTextureResourceCache.values.reduce(staticBytes) { $0 + $1.memoryByteCount }
    }

    func clear() {
        lock.lock()
        defer { lock.unlock() }
        meshBufferCache.removeAll()
        meshBufferCacheIndex.removeAll()
        textureResourceCache.removeAll()
        dynamicTextureResourceCache.removeAll()
        nextDynamicUploadToken = 0
        failedTextureReferences.removeAll()
        preparedDynamicTexturesByThread.removeAll()
    }

    /// Drops persistent dynamic allocations owned by a secondary render surface. Command buffers retain
    /// any resources they already reference, so this is safe even when the surface is released in flight;
    /// the completion callback simply finds no matching cache entry.
    func releaseSerialSurface(_ surfaceID: UUID) {
        lock.lock()
        defer { lock.unlock() }
        let slot = DynamicTextureAllocationSlot.serialSurface(surfaceID)
        for reference in Array(dynamicTextureResourceCache.keys) {
            guard var pool = dynamicTextureResourceCache[reference] else { continue }
            pool.allocations.removeValue(forKey: slot)
            if pool.allocations.isEmpty {
                dynamicTextureResourceCache.removeValue(forKey: reference)
            } else {
                dynamicTextureResourceCache[reference] = pool
            }
        }
    }

    func resolveTexture(_ reference: TextureReference?, stats: inout RendererStats) -> MTLTexture? {
        guard let reference else { return nil }
        if case .animated = reference.source {
            // The selection is read here, below the render snapshot, so a host advancing the frame does
            // not have to touch the material (which would change its identity) or bump a scene revision
            // (which the collect cache keys on, and which a material write does not do anyway). Each
            // frame is cached under its own reference, so cycling never re-uploads.
            return resolveTexture(reference.resolvedFrame, stats: &stats)
        }
        if case .dynamic(let asset) = reference.source {
            return resolveDynamicTexture(reference, asset: asset, stats: &stats)
        }
        let identity = reference.unpinnedIdentity
        lock.lock()
        guard !failedTextureReferences.contains(identity) else {
            lock.unlock()
            return nil
        }
        if let cached = textureResourceCache[identity] {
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
            let isFirstFailure = failedTextureReferences.insert(identity).inserted
            lock.unlock()
            if isFirstFailure {
                Self.logger.error(
                    "Texture load failed for \(Self.logName(for: reference)): \(error)"
                )
            }
            return nil
        }

        lock.lock()
        if let cached = textureResourceCache[identity] {
            lock.unlock()
            return cached
        }
        textureResourceCache[identity] = texture
        lock.unlock()
        stats.textureUploadCount += 1
        return texture
    }

    private func resolveDynamicTexture(
        _ reference: TextureReference,
        asset: DynamicTextureAsset,
        stats: inout RendererStats,
        allocationSlot: DynamicTextureAllocationSlot = .synchronous,
        commandBuffer: MTLCommandBuffer? = nil
    ) -> MTLTexture? {
        let identity = reference.unpinnedIdentity
        let threadID = ObjectIdentifier(Thread.current)
        lock.lock()
        if let prepared = preparedDynamicTexturesByThread[threadID]?[identity] {
            lock.unlock()
            stats.textureCacheHitCount += 1
            return prepared
        }
        guard !failedTextureReferences.contains(identity) else {
            lock.unlock()
            return nil
        }
        if var pool = dynamicTextureResourceCache[identity],
           var cached = pool.allocations[allocationSlot] {
            // A render snapshot carries a COW full snapshot captured alongside its material parameters.
            // Non-frame callers retain the legacy "latest revision" behavior. Resolve this only after
            // the prepared-frame fast path so ordinary material binding does no extra snapshot work.
            let targetSnapshot = reference.dynamicFrameSnapshot ?? asset.fullSnapshot()
            // Serialize updates for this stable allocation. Region replacement and per-slice mip generation
            // happen only when the asset revision advanced; an unchanged frame is a normal cache hit.
            let update = textureLoader.updateTexture(
                cached.texture,
                from: asset,
                after: cached.revision ?? UInt64.max,
                through: targetSnapshot,
                colorEncoding: reference.colorEncoding,
                commandBuffer: commandBuffer
            )
            let isCompletionGated: Bool
            switch allocationSlot {
            case .liveFrame, .serialSurface:
                isCompletionGated = true
            case .synchronous:
                isCompletionGated = false
            }
            var uploadToken: UInt64?
            if isCompletionGated, update.uploadedByteCount > 0 {
                nextDynamicUploadToken &+= 1
                uploadToken = nextDynamicUploadToken
                cached.revision = nil
                cached.pendingUploadToken = uploadToken
            } else if !isCompletionGated {
                cached.revision = update.revision
                cached.pendingUploadToken = nil
            }
            pool.allocations[allocationSlot] = cached
            dynamicTextureResourceCache[identity] = pool
            if isCompletionGated,
               update.uploadedByteCount > 0,
               let commandBuffer,
               let uploadToken {
                recordPreparedAllocationCompletion(
                    reference: identity,
                    allocationSlot: allocationSlot,
                    texture: cached.texture,
                    targetRevision: update.revision,
                    uploadToken: uploadToken,
                    commandBuffer: commandBuffer)
            }
            lock.unlock()
            stats.textureCacheHitCount += 1
            if update.uploadedByteCount > 0 { stats.textureUploadCount += 1 }
            return cached.texture
        }
        lock.unlock()

        stats.textureCacheMissCount += 1
        let targetSnapshot = reference.dynamicFrameSnapshot ?? asset.fullSnapshot()
        guard let created = textureLoader.createTexture(
            from: asset,
            snapshot: targetSnapshot,
            colorEncoding: reference.colorEncoding,
            commandBuffer: commandBuffer
        ) else {
            lock.lock()
            let isFirstFailure = failedTextureReferences.insert(identity).inserted
            lock.unlock()
            if isFirstFailure {
                Self.logger.error("Dynamic texture creation failed for \(asset.id.uuidString)")
            }
            return nil
        }

        lock.lock()
        var pool = dynamicTextureResourceCache[identity] ?? DynamicTextureResourcePool()
        if pool.allocations[allocationSlot] != nil {
            // Another creator won the same logical allocation while this texture was built outside the
            // lock. Retry against the winner so this command buffer's exact target revision is materialized
            // there; returning it untouched would bind the winner's unrelated first target.
            lock.unlock()
            return resolveDynamicTexture(
                reference,
                asset: asset,
                stats: &stats,
                allocationSlot: allocationSlot,
                commandBuffer: commandBuffer)
        }
        let isCompletionGated: Bool
        switch allocationSlot {
        case .liveFrame, .serialSurface:
            isCompletionGated = true
        case .synchronous:
            isCompletionGated = false
        }
        let uploadToken: UInt64?
        if isCompletionGated {
            nextDynamicUploadToken &+= 1
            uploadToken = nextDynamicUploadToken
        } else {
            uploadToken = nil
        }
        pool.allocations[allocationSlot] = DynamicTextureResource(
            texture: created.texture,
            revision: isCompletionGated ? nil : created.revision,
            pendingUploadToken: uploadToken
        )
        dynamicTextureResourceCache[identity] = pool
        if isCompletionGated, let commandBuffer, let uploadToken {
            recordPreparedAllocationCompletion(
                reference: identity,
                allocationSlot: allocationSlot,
                texture: created.texture,
                targetRevision: created.revision,
                uploadToken: uploadToken,
                commandBuffer: commandBuffer)
        }
        lock.unlock()
        stats.textureUploadCount += 1
        return created.texture
    }

    /// A live frame slot or serial render surface cannot be reused until this completion fires. Publishing
    /// its revision here therefore matches actual GPU state; an error marks it unknown for a full retry,
    /// while an abandoned command buffer never makes speculative revision state visible.
    private func recordPreparedAllocationCompletion(
        reference: TextureReference,
        allocationSlot: DynamicTextureAllocationSlot,
        texture: MTLTexture,
        targetRevision: UInt64,
        uploadToken: UInt64,
        commandBuffer: MTLCommandBuffer
    ) {
        precondition(
            reference.dynamicFrameSnapshot == nil,
            "completion callbacks must not retain frame-pinned texture bytes")
        let textureID = ObjectIdentifier(texture as AnyObject)
        commandBuffer.addCompletedHandler { [weak self] completed in
            guard let self else { return }
            self.lock.lock()
            defer { self.lock.unlock() }
            guard var pool = self.dynamicTextureResourceCache[reference],
                  var resource = pool.allocations[allocationSlot],
                  ObjectIdentifier(resource.texture as AnyObject) == textureID,
                  resource.pendingUploadToken == uploadToken else { return }
            resource.revision = completed.status == .completed ? targetRevision : nil
            resource.pendingUploadToken = nil
            pool.allocations[allocationSlot] = resource
            self.dynamicTextureResourceCache[reference] = pool
        }
    }

    /// Creates a command-buffer-private exact snapshot. It is intentionally never inserted into the
    /// shared cache: an offscreen encode can commit before/after a live frame or return early without
    /// committing at all. The command buffer retains the allocation through execution when it does commit.
    private func resolveIsolatedDynamicTexture(
        _ reference: TextureReference,
        asset: DynamicTextureAsset,
        stats: inout RendererStats,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture? {
        let targetSnapshot = reference.dynamicFrameSnapshot ?? asset.fullSnapshot()
        stats.textureCacheMissCount += 1
        guard let created = textureLoader.createTexture(
            from: asset,
            snapshot: targetSnapshot,
            colorEncoding: reference.colorEncoding,
            commandBuffer: commandBuffer
        ) else {
            Self.logger.error("Isolated dynamic texture creation failed for \(asset.id.uuidString)")
            return nil
        }
        stats.textureUploadCount += 1
        return created.texture
    }

    /// Resolves every active dynamic texture before raster passes start, encoding any required mip
    /// generation into the frame's own command buffer. Subsequent material bindings on this thread see
    /// exactly this prepared revision and cannot trigger a second update in the middle of graph encoding.
    /// Pair every call with ``finishDynamicTexturePreparation()`` after all frame passes are encoded.
    func prepareDynamicTextures(
        retaining activeTextureReferences: Set<TextureReference>,
        commandBuffer: MTLCommandBuffer,
        scope: DynamicTexturePreparationScope = .liveFrameSlot(0),
        stats: inout RendererStats
    ) {
        let threadID = ObjectIdentifier(Thread.current)
        // Make each preflight authoritative even if a prior encode exited abnormally before balancing
        // its scope. In the normal path `finishDynamicTexturePreparation()` already removed this entry.
        lock.lock()
        preparedDynamicTexturesByThread.removeValue(forKey: threadID)
        lock.unlock()

        var prepared: [TextureReference: MTLTexture] = [:]
        prepared.reserveCapacity(activeTextureReferences.count)
        for reference in activeTextureReferences {
            guard case .dynamic(let asset) = reference.source else { continue }
            let texture: MTLTexture?
            switch scope {
            case .liveFrameSlot(let frameSlot):
                texture = resolveDynamicTexture(
                    reference,
                    asset: asset,
                    stats: &stats,
                    allocationSlot: .liveFrame(max(0, frameSlot)),
                    commandBuffer: commandBuffer)
            case .serialSurface(let surfaceID):
                texture = resolveDynamicTexture(
                    reference,
                    asset: asset,
                    stats: &stats,
                    allocationSlot: .serialSurface(surfaceID),
                    commandBuffer: commandBuffer)
            case .isolated:
                texture = resolveIsolatedDynamicTexture(
                    reference,
                    asset: asset,
                    stats: &stats,
                    commandBuffer: commandBuffer)
            }
            guard let texture else { continue }
            prepared[reference.unpinnedIdentity] = texture
        }
        guard !prepared.isEmpty else { return }
        lock.lock()
        preparedDynamicTexturesByThread[threadID] = prepared
        lock.unlock()
    }

    /// Ends the same-thread frame-preparation scope started by ``prepareDynamicTextures``.
    func finishDynamicTexturePreparation() {
        lock.lock()
        preparedDynamicTexturesByThread.removeValue(forKey: ObjectIdentifier(Thread.current))
        lock.unlock()
    }

    private static func logName(for reference: TextureReference) -> String {
        switch reference.source {
        case .file(let url):
            return url.path
        case .generated:
            return "generated texture"
        case .dynamic(let asset):
            return "dynamic texture \(asset.id.uuidString)"
        case .animated(let asset):
            return "animated texture \(asset.id.uuidString) frame \(asset.frameIndex)"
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
