// atomic-feature: geometry.streaming_meshes

import Foundation
import Metal
import QuartzCore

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
    /// Computes the drawn vertices from ``vertices``, for a deformed mesh.
    let deformation: MeshDeformation?

    init(mesh: Mesh) {
        self.key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        self.vertices = mesh.vertices
        self.indices = mesh.indices
        self.vertexContentVersion = mesh.vertexContentVersion
        self.topologyContentVersion = mesh.topologyContentVersion
        self.deformation = mesh.deformation
    }
}

/// Renderer-owned GPU resource cache.
///
/// The renderer still keeps one off-main frame in flight, but the cache also serializes its
/// dictionaries internally so async encoding cannot race with main-side cleanup.
final class MetalResourceCache: @unchecked Sendable {
    private static let logger = AtomicLog.logger("MetalResourceCache")
    /// Mesh slots past this many are looked up by key alone: the slot table is a dense array.
    private static let maximumMeshSlotCount = 1 << 20

    /// A mesh slot's last lookup.
    private struct MeshSlotEntry {
        let key: RenderMeshResourceKey
        let buffers: GPUMeshBuffers
    }

    let device: MTLDevice
    /// The owner of the material bindings prepared from this cache's textures: its
    /// ``textureContentGeneration`` means nothing to another cache.
    let bindingOwner = MaterialBindingOwner.make()
    private let textureLoader: TextureLoader
    /// Internal failure-injection seam, invoked synchronously under the cache lock. It must copy
    /// the supplied bytes before returning, exactly like MTLDevice.makeBuffer(bytes:length:options:).
    private let meshBufferAllocator: (@Sendable (UnsafeRawPointer, Int) -> MTLBuffer?)?
    /// Holds mesh buffers and generated textures, so a frame's submission lists a few heaps rather
    /// than every allocation.
    private let heapArena: MetalResourceHeapArena
    /// Computes deformed meshes' vertices on the GPU. Without one they are computed on the CPU.
    private let deformationPass: MetalMeshDeformationPass?
    private let lock = NSLock()

    /// Published generations are immutable. Different contents of one logical asset may coexist in
    /// one frame, so a last-generation-only map cannot serve frame-resource lookups correctly.
    private var meshBufferCache: [RenderMeshResourceKey: GPUMeshBuffers] = [:]
    /// Cached buffers by the collector's mesh slot (``RasterRenderItemHot/meshSlot``), each with the key
    /// it was looked up for. Passes look a draw's buffers up here by comparing that key rather than
    /// hashing it into ``meshBufferCache``. Emptied whenever a key leaves the cache, so an entry never
    /// outlives its buffers there.
    private var meshBuffersBySlot: [MeshSlotEntry?] = []
    private var latestMeshResourceKeys: [UUID: RenderMeshResourceKey] = [:]
    private var textureResourceCache: [TextureReference: MTLTexture] = [:]
    /// Moves on whenever what ``resolveTexture(_:stats:)`` returns for a file or generated texture can
    /// change: a texture loaded, published, pruned or failed, or the cache cleared.
    private var textureGeneration: UInt64 = 0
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
    /// Static texture identities and mesh generations this cache dropped, so reloading one reports a
    /// re-decode / re-upload. Bounded; reset by ``clear()``.
    private var releasedTextureIdentities = MetalResourceReleaseHistory<TextureReference>(
        capacity: MetalResourceCache.releaseHistoryCapacity)
    private var releasedMeshGenerations = MetalResourceReleaseHistory<RenderMeshResourceKey>(
        capacity: MetalResourceCache.releaseHistoryCapacity)
    /// Releases remembered per kind and history generation (see ``MetalResourceReleaseHistory``).
    static let releaseHistoryCapacity = 4096
    /// Exact allocations preflighted for the command buffer currently being encoded on each render thread.
    /// This is a map, not a membership set: offscreen frames and separate live frame slots may bind different
    /// MTLTextures for the same stable logical reference.
    private var preparedDynamicTexturesByThread: [ObjectIdentifier: [TextureReference: MTLTexture]] = [:]

    // MARK: Off-frame preparation state

    /// Newest-request-wins publication identities for off-frame texture and mesh preparation.
    /// Cancellation withdraws a token and ``clear()`` supersedes them all, so a late GPU completion
    /// can never publish stale or abandoned content.
    private var pendingTexturePublications = PendingPublicationRegistry<TextureReference>()
    private var pendingMeshPublications = PendingPublicationRegistry<RenderMeshResourceKey>()
    /// Prepared resources kept resident for a ticket until a frame references all of them (hand-off to
    /// scene ownership) or the ticket is cancelled. Without a pin, the first prune after publication
    /// would release content that is prepared but not attached yet.
    private struct PreparationPin {
        var textures: Set<TextureReference>
        var meshes: Set<RenderMeshResourceKey>
        /// The ticket finished, so a frame referencing every resource takes ownership.
        var canHandOff = false
    }
    private var preparationPins: [UInt64: PreparationPin] = [:]
    /// A pin was released or became eligible for hand-off, or an unpinned preparation published: the
    /// next frame must prune even if its scene did not change.
    private var preparationNeedsPrune = false
    /// Bumped by ``clear()``; a preparation that started in an older epoch was superseded.
    private var preparationEpoch: UInt64 = 0
    private var unpreparedPolicy: UnpreparedResourcePolicy = .loadSynchronously
    /// Starts off-frame preparation for a resource a frame reached unprepared under
    /// ``UnpreparedResourcePolicy/deferWithPlaceholder``. Installed by the renderer's preparer.
    private var deferredPreparationRequester: (@Sendable (DeferredPreparation) -> Void)?
    /// Publication counters accumulated since the last frame drained them.
    private var offFramePublicationCounters = OffFramePublicationCounters()

    enum DeferredPreparation: Sendable {
        case texture(TextureReference)
        case mesh(Mesh)
    }

    struct OffFramePublicationCounters: Equatable, Sendable {
        var textures = 0
        var meshes = 0
        var uploadBytes = 0
        var textureRedecodes = 0
        var meshReuploads = 0
        var rejected = 0
    }

    /// - Parameter deformationQueue: The queue the frames that draw this cache's meshes are committed to: the
    ///   GPU orders a deformation before its draws only within one queue.
    init(device: MTLDevice, deformationQueue: MTLCommandQueue? = nil,
         meshBufferAllocator: (@Sendable (UnsafeRawPointer, Int) -> MTLBuffer?)? = nil) {
        self.device = device
        self.deformationPass = deformationQueue.map { MetalMeshDeformationPass(device: device, queue: $0) }
        self.meshBufferAllocator = meshBufferAllocator
        let heapArena = MetalResourceHeapArena(device: device)
        self.heapArena = heapArena
        self.textureLoader = TextureLoader(device: device, heapArena: heapArena)
    }

    var meshBufferCacheCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return meshBufferCache.count
    }

    /// Unique logical lengths owned by this cache. Excludes pending-only command references,
    /// temporary CPU owners, readbacks and driver overhead; never a total GPU residency figure.
    var meshBufferMemoryByteCount: Int {
        lock.lock()
        defer { lock.unlock() }
        var allocations = Set<ObjectIdentifier>()
        var bytes = 0
        for buffers in meshBufferCache.values {
            for buffer in [buffers.vertexBuffer, buffers.indexBuffer].compactMap({ $0 }) {
                if allocations.insert(ObjectIdentifier(buffer)).inserted { bytes += buffer.length }
            }
        }
        return bytes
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
        deformationPass?.clear()
        meshBuffersBySlot.removeAll()
        latestMeshResourceKeys.removeAll()
        textureResourceCache.removeAll()
        textureGeneration &+= 1
        dynamicTextureResourceCache.removeAll()
        nextDynamicUploadToken = 0
        failedTextureReferences.removeAll()
        preparedDynamicTexturesByThread.removeAll()
        releasedTextureIdentities.removeAll()
        releasedMeshGenerations.removeAll()
        pendingTexturePublications.removeAll()
        pendingMeshPublications.removeAll()
        preparationPins.removeAll()
        preparationNeedsPrune = false
        preparationEpoch &+= 1
        offFramePublicationCounters = OffFramePublicationCounters()
        heapArena.releaseEmptyHeaps()
    }

    /// Heaps holding mesh buffers and generated textures. Diagnostic for tests.
    var resourceHeapCount: Int { heapArena.heapCount }

    /// Distinct released identities remembered for re-decode reporting. Diagnostic guard for tests:
    /// the history must stay bounded however long a host streams.
    var releaseHistoryCount: (textures: Int, meshGenerations: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (releasedTextureIdentities.count, releasedMeshGenerations.count)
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
        if case .external(let texture) = reference.source {
            // The host's GPU texture is bound as-is: no load, no cache entry, no upload or memory
            // accounting, and none of the hit/miss counters (nothing was looked up). A handle this
            // backend cannot sample leaves the slot unbound, which the binder fills with its placeholder.
            return (texture as? ExternalTextureHandle)?.texture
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
        if unpreparedPolicy == .deferWithPlaceholder {
            // Off-frame preparation instead of a frame-path load: the material binds its placeholder
            // until the prepared texture is published. One request per pending identity.
            let requester = pendingTexturePublications.isPending(identity) ? nil : deferredPreparationRequester
            lock.unlock()
            stats.textureCacheMissCount += 1
            stats.deferredTextureCount += 1
            requester?(.texture(identity))
            return nil
        }
        lock.unlock()

        // Load outside the lock: texture loading is disk I/O + decode, and holding the cache
        // lock across it would stall every other cache client for the duration. Two threads may
        // race to load the same reference; the double-checked insert below keeps one winner.
        // Every load here runs inside frame encoding, so it is reported as a synchronous
        // frame-path load whether it succeeds or not; a loser of the race still paid for its copy.
        stats.textureCacheMissCount += 1
        let loadStart = CACurrentMediaTime()
        let texture: MTLTexture
        do {
            texture = try textureLoader.loadTexture(reference)
            Self.recordSynchronousTextureLoad(since: loadStart, uploadedByteCount: texture.allocatedSize, stats: &stats)
        } catch {
            Self.recordSynchronousTextureLoad(since: loadStart, uploadedByteCount: 0, stats: &stats)
            lock.lock()
            let isFirstFailure = failedTextureReferences.insert(identity).inserted
            if isFirstFailure { textureGeneration &+= 1 }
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
        textureGeneration &+= 1
        let isRedecode = releasedTextureIdentities.consumeRelease(of: identity)
        lock.unlock()
        stats.textureUploadCount += 1
        if isRedecode { stats.textureRedecodeCount += 1 }
        return texture
    }

    private static func recordSynchronousTextureLoad(
        since start: CFTimeInterval,
        uploadedByteCount: Int,
        stats: inout RendererStats
    ) {
        stats.synchronousTextureLoadCount += 1
        stats.synchronousTextureLoadMilliseconds += max(0, CACurrentMediaTime() - start) * 1000
        stats.framePathUploadByteCount += uploadedByteCount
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

    /// How many threads have dynamic textures prepared for a frame they encode: none once every frame
    /// ended, however it ended.
    var preparedDynamicTextureScopeCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return preparedDynamicTexturesByThread.count
    }

    /// Resolves every active dynamic texture before raster passes start, encoding any required mip
    /// generation into the frame's own command buffer. Subsequent material bindings on this thread see
    /// exactly this prepared revision and cannot trigger a second update in the middle of graph encoding.
    /// Pair every call with ``finishDynamicTexturePreparation()`` after all frame passes are encoded, in one
    /// synchronous section that ends it on every exit (`defer`): the prepared textures are found by the
    /// calling thread, so a section that suspended and went on on another thread would miss them, and
    /// a section left open would leave them to the next unrelated lookup on this thread.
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
        case .external(let texture):
            return "external texture \(texture.sourceLabel ?? "unlabeled")"
        }
    }

    func pruneTextureResourceCache(retaining activeTextureReferences: Set<TextureReference>, stats: inout RendererStats) {
        lock.lock()
        defer { lock.unlock() }
        let pinned = pinnedTextureIdentities()
        let staleReferences = textureResourceCache.keys.filter {
            !activeTextureReferences.contains($0) && !pinned.contains($0)
        }
        let staleDynamicReferences = dynamicTextureResourceCache.keys.filter {
            !activeTextureReferences.contains($0)
        }
        guard !staleReferences.isEmpty || !staleDynamicReferences.isEmpty else {
            pruneFailedTextureReferences(retaining: activeTextureReferences)
            return
        }
        if !staleReferences.isEmpty { textureGeneration &+= 1 }

        for reference in staleReferences {
            textureResourceCache.removeValue(forKey: reference)
            releasedTextureIdentities.recordRelease(reference)
        }
        for reference in staleDynamicReferences {
            dynamicTextureResourceCache.removeValue(forKey: reference)
        }
        pruneFailedTextureReferences(retaining: activeTextureReferences)
        stats.texturePruneCount += staleReferences.count + staleDynamicReferences.count
        heapArena.releaseEmptyHeaps()
    }

    /// Forgets failures of textures no frame uses any more, so they load again when they return.
    /// Caller holds the lock.
    private func pruneFailedTextureReferences(retaining activeTextureReferences: Set<TextureReference>) {
        let retained = failedTextureReferences.filter { activeTextureReferences.contains($0) }
        guard retained.count != failedTextureReferences.count else { return }
        failedTextureReferences = retained
        textureGeneration &+= 1
    }

    /// The current ``textureGeneration``: a binding prepared from resolved textures stays valid while
    /// it does not move.
    var textureContentGeneration: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return textureGeneration
    }

    func buffers(for mesh: Mesh, frameSlot: Int = 0, stats: inout RendererStats) -> GPUMeshBuffers? {
        let request = MetalMeshBufferUploadRequest(mesh: mesh)
        lock.lock()
        defer { lock.unlock() }
        if let cached = meshBufferCache[request.key] {
            stats.meshCacheHitCount += 1
            return cached
        }
        stats.meshCacheMissCount += 1
        if unpreparedPolicy == .deferWithPlaceholder {
            // Same contract as the snapshot path: start off-frame preparation, draw without it.
            if !pendingMeshPublications.isPending(request.key), let requester = deferredPreparationRequester {
                lock.unlock()
                requester(.mesh(mesh))
                lock.lock()
            }
            return nil
        }
        let deformations = deformationPass?.makeBatch(on: nil)
        defer { deformations?.finish() }
        return uploadImmutableBuffers(for: request, deformations: deformations, stats: &stats)
    }

    /// Blocks until the deformation kernels asked for so far are compiled: until then their meshes are
    /// deformed on the CPU.
    func waitForDeformationPipelines() {
        deformationPass?.waitForPipelines()
    }

    /// Deformers whose rest vertices and constants are on the GPU.
    var residentDeformerCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return deformationPass?.residentDeformerCount ?? 0
    }

    func hasValidBuffers(for key: RenderMeshResourceKey) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return meshBufferCache[key] != nil
    }

    /// Prepares every nonempty required mesh before encoding. Failure leaves earlier immutable
    /// cache entries valid, but callers must reject the frame rather than draw partial geometry.
    /// Empty vertices contribute no draw; empty indices remain valid non-indexed geometry.
    ///
    /// - Parameter commandBuffer: Takes the deformed meshes' kernels, so that they count in the frame's GPU
    ///   time. The caller must commit it even when the frame fails, for the meshes stay cached. Without one
    ///   they run in a command buffer committed before this returns.
    @discardableResult
    func uploadBuffers(
        for requests: [MetalMeshBufferUploadRequest],
        frameSlot: Int = 0,
        commandBuffer: MTLCommandBuffer? = nil,
        stats: inout RendererStats
    ) -> Bool {
        guard !requests.isEmpty else { return true }
        lock.lock()
        defer { lock.unlock() }
        let deformations = deformationPass?.makeBatch(on: commandBuffer)
        defer { deformations?.finish() }
        for request in requests where !request.vertices.isEmpty && meshBufferCache[request.key] == nil {
            guard uploadImmutableBuffers(for: request, deformations: deformations, stats: &stats) != nil else {
                return false
            }
        }
        return true
    }

    func uploadBuffers(
        for request: MetalMeshBufferUploadRequest,
        frameSlot: Int = 0,
        stats: inout RendererStats
    ) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        if let cached = meshBufferCache[request.key] { return cached }
        let deformations = deformationPass?.makeBatch(on: nil)
        defer { deformations?.finish() }
        return uploadImmutableBuffers(for: request, deformations: deformations, stats: &stats)
    }

    /// Caller holds the lock. Sharing an unchanged vertex/index allocation is safe because no
    /// generation ever rewrites it. `frameSlot` remains accepted by callers but grants no write lease.
    private func uploadImmutableBuffers(
        for request: MetalMeshBufferUploadRequest,
        deformations: MetalMeshDeformationPass.Batch?,
        stats: inout RendererStats
    ) -> GPUMeshBuffers? {
        let existing = latestMeshResourceKeys[request.key.meshID].flatMap { meshBufferCache[$0] }
        guard let buffers = makeOrUpdateBuffers(
            vertices: request.vertices, indices: request.indices,
            deformation: request.deformation, deformations: deformations,
            contentVersion: request.key.contentVersion,
            vertexContentVersion: request.vertexContentVersion,
            topologyContentVersion: request.topologyContentVersion,
            reusing: existing, stats: &stats
        ) else { return nil }
        meshBufferCache[request.key] = buffers
        latestMeshResourceKeys[request.key.meshID] = request.key
        stats.meshUploadCount += 1
        if releasedMeshGenerations.consumeRelease(of: request.key) { stats.meshBufferReuploadCount += 1 }
        return buffers
    }

    func cachedBuffers(for key: RenderMeshResourceKey, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        guard let cached = meshBufferCache[key] else {
            stats.meshCacheMissCount += 1
            return nil
        }
        stats.meshCacheHitCount += 1
        return cached
    }

    func cachedBuffers(for key: RenderMeshResourceKey) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        return meshBufferCache[key]
    }

    /// The buffers of `key`, found through the draw's mesh `slot`: a key compare when the slot last
    /// held the same key, the hashed lookup otherwise.
    func cachedBuffers(for key: RenderMeshResourceKey, slot: UInt32) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        return slotBuffers(for: key, slot: slot)
    }

    /// As ``cachedBuffers(for:slot:)``, counting the hit or miss.
    func cachedBuffers(for key: RenderMeshResourceKey, slot: UInt32, stats: inout RendererStats) -> GPUMeshBuffers? {
        lock.lock()
        defer { lock.unlock() }
        guard let buffers = slotBuffers(for: key, slot: slot) else {
            stats.meshCacheMissCount += 1
            return nil
        }
        stats.meshCacheHitCount += 1
        return buffers
    }

    /// Caller holds the lock.
    private func slotBuffers(for key: RenderMeshResourceKey, slot: UInt32) -> GPUMeshBuffers? {
        let index = Int(slot)
        if index < meshBuffersBySlot.count, let entry = meshBuffersBySlot[index], entry.key == key {
            return entry.buffers
        }
        guard let buffers = meshBufferCache[key] else { return nil }
        guard index < Self.maximumMeshSlotCount else { return buffers }
        if index >= meshBuffersBySlot.count {
            meshBuffersBySlot.append(contentsOf: repeatElement(nil, count: index - meshBuffersBySlot.count + 1))
        }
        meshBuffersBySlot[index] = MeshSlotEntry(key: key, buffers: buffers)
        return buffers
    }

    /// Drops inactive generations from the cache. Already encoded command buffers retain their bound
    /// allocations. Legacy callers without generation sets retain every generation of an active ID.
    ///
    /// Only generations of meshes that left the submission entirely are remembered as released: a
    /// generation superseded by newer content of a still-active mesh is replaced, not released, and
    /// a deforming mesh must not fill the history.
    func pruneMeshBufferCache(retaining activeMeshIDs: Set<UUID>,
                              generations: Set<RenderMeshResourceKey>? = nil) {
        lock.lock()
        defer { lock.unlock() }
        let pinned = pinnedMeshGenerations()
        let countBeforePrune = meshBufferCache.count
        meshBufferCache = meshBufferCache.filter { key, _ in
            let retained = (generations?.contains(key) ?? activeMeshIDs.contains(key.meshID))
                || pinned.contains(key)
            if !retained && !activeMeshIDs.contains(key.meshID) {
                releasedMeshGenerations.recordRelease(key)
            }
            return retained
        }
        if meshBufferCache.count < countBeforePrune {
            meshBuffersBySlot.removeAll(keepingCapacity: true)
            deformationPass?.releaseUnusedResources()
            heapArena.releaseEmptyHeaps()
        }
        latestMeshResourceKeys.removeAll(keepingCapacity: true)
        for key in meshBufferCache.keys {
            if key.contentVersion > (latestMeshResourceKeys[key.meshID]?.contentVersion ?? 0) {
                latestMeshResourceKeys[key.meshID] = key
            }
        }
    }

    /// Allocates changed data and shares only unchanged immutable allocations. The caller holds
    /// `lock` for the entire operation; prior generations are never overwritten.
    private func makeOrUpdateBuffers(
        vertices: [Vertex],
        indices: [UInt32],
        deformation: MeshDeformation?,
        deformations: MetalMeshDeformationPass.Batch?,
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
            guard let updated = makeVertexBuffer(vertices: vertices, deformation: deformation,
                                                 deformations: deformations, stats: &stats) else {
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
            guard let updated = makeImmutableBuffer(values: indices) else {
                return nil
            }
            indexBuffer = updated
            stats.meshIndexUploadCount += 1
            stats.framePathUploadByteCount += updated.length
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

    /// The buffer a new vertex generation is drawn from: a copy of `vertices`, or what `deformation` makes of
    /// them, computed on the GPU when it can take it now.
    private func makeVertexBuffer(
        vertices: [Vertex],
        deformation: MeshDeformation?,
        deformations: MetalMeshDeformationPass.Batch?,
        stats: inout RendererStats
    ) -> MTLBuffer? {
        if let deformation, let deformed = deformations?.encode(deformation) {
            stats.gpuDeformedMeshCount += 1
            stats.framePathUploadByteCount += deformation.parameters.count * MemoryLayout<SIMD4<Float>>.stride
            return deformed
        }

        guard let copy = makeImmutableBuffer(values: deformation?.evaluateVertices() ?? vertices) else { return nil }
        if deformation != nil { stats.cpuDeformedMeshCount += 1 }
        stats.framePathUploadByteCount += copy.length
        return copy
    }

    private func makeImmutableBuffer<Element>(values: [Element]) -> MTLBuffer? {
        let byteCount = values.count * MemoryLayout<Element>.stride
        guard byteCount > 0 else { return nil }
        return values.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return nil }
            if let meshBufferAllocator { return meshBufferAllocator(source, byteCount) }
            return heapArena.makeBuffer(bytes: source, byteCount: byteCount)
        }
    }
}

// MARK: - Off-frame preparation

extension MetalResourceCache {
    /// Resources a preparation still has to load, each with its publication token.
    struct PreparationPlan {
        var textureTokens: [(reference: TextureReference, token: UUID)] = []
        var meshTokens: [(key: RenderMeshResourceKey, token: UUID)] = []
        var epoch: UInt64 = 0

        var isEmpty: Bool { textureTokens.isEmpty && meshTokens.isEmpty }
    }

    struct PreparedTexture {
        let reference: TextureReference
        let token: UUID
        let texture: MTLTexture
    }

    struct PreparedMesh {
        let key: RenderMeshResourceKey
        let token: UUID
        let buffers: GPUMeshBuffers
    }

    /// What one ``publishPreparation`` call did.
    struct PublicationOutcome: Equatable {
        var published = 0
        var rejected = 0
        var failedTextures: [TextureReference] = []
        var failedMeshCount = 0
        /// ``clear()`` ran after the preparation began.
        var superseded = false
    }

    /// What a frame does with unprepared static resources. Read on the frame path under the lock.
    var unpreparedResourcePolicy: UnpreparedResourcePolicy {
        get {
            lock.lock()
            defer { lock.unlock() }
            return unpreparedPolicy
        }
        set {
            lock.lock()
            unpreparedPolicy = newValue
            lock.unlock()
        }
    }

    func setDeferredPreparationRequester(_ requester: (@Sendable (DeferredPreparation) -> Void)?) {
        lock.lock()
        deferredPreparationRequester = requester
        lock.unlock()
    }

    /// Frame-path hook for a mesh with no cached buffers. Under
    /// ``UnpreparedResourcePolicy/deferWithPlaceholder`` it starts off-frame preparation (once per
    /// pending generation) and returns `true`: the caller must not upload the mesh and every raster pass
    /// skips it until its buffers are published. Returns `false` under the default policy.
    ///
    /// The mesh's material textures are requested in the same step, so they are not discovered one
    /// frame later when the published mesh first binds its material. Main actor: reads the material.
    @MainActor
    func defersUnpreparedMesh(_ mesh: Mesh, key: RenderMeshResourceKey, material: (any Material)?) -> Bool {
        lock.lock()
        guard unpreparedPolicy == .deferWithPlaceholder else {
            lock.unlock()
            return false
        }
        let requester = deferredPreparationRequester
        let requestsMesh = !pendingMeshPublications.isPending(key)
        lock.unlock()
        guard let requester else { return true }
        if requestsMesh { requester(.mesh(mesh)) }
        var references = Set<TextureReference>()
        SceneRenderCollector.collectTextureReferences(from: material, into: &references)
        SceneRenderCollector.expandAnimatedFrames(in: &references)
        for reference in references {
            guard reference.dynamicTextureAsset == nil, reference.externalTexture == nil,
                  reference.animatedTextureAsset == nil else { continue }
            let identity = reference.unpinnedIdentity
            lock.lock()
            let needed = textureResourceCache[identity] == nil
                && !failedTextureReferences.contains(identity)
                && !pendingTexturePublications.isPending(identity)
            lock.unlock()
            if needed { requester(.texture(identity)) }
        }
        return true
    }

    /// Plans a preparation. Resources already resident need no work; every other one receives a
    /// publication token, superseding any older pending token for it (newest wins). With a `pinID`,
    /// every requested resource (resident or not) is pinned against pruning until hand-off or cancel.
    /// `skipPending` (deferred frame requests) leaves resources that already have a pending
    /// publication to that preparation instead of superseding it.
    func beginPreparation(
        pinID: UInt64?,
        textures: [TextureReference],
        meshKeys: [RenderMeshResourceKey],
        skipPending: Bool
    ) -> PreparationPlan {
        lock.lock()
        defer { lock.unlock() }
        var plan = PreparationPlan(epoch: preparationEpoch)
        var seenTextures = Set<TextureReference>()
        for reference in textures where seenTextures.insert(reference).inserted {
            guard textureResourceCache[reference] == nil else { continue }
            if skipPending, pendingTexturePublications.isPending(reference) { continue }
            plan.textureTokens.append((reference, pendingTexturePublications.begin(reference)))
        }
        var seenMeshes = Set<RenderMeshResourceKey>()
        for key in meshKeys where seenMeshes.insert(key).inserted {
            guard meshBufferCache[key] == nil else { continue }
            if skipPending, pendingMeshPublications.isPending(key) { continue }
            plan.meshTokens.append((key, pendingMeshPublications.begin(key)))
        }
        if let pinID {
            preparationPins[pinID] = PreparationPin(textures: seenTextures, meshes: seenMeshes)
        }
        return plan
    }

    /// Publishes a preparation's GPU-complete results. Each resource publishes only while its token is
    /// still current (not cancelled, not superseded by a newer request or by ``clear()``); a resource a
    /// frame loaded synchronously meanwhile keeps its existing copy. Failures are remembered like
    /// failed synchronous loads. Call only after the upload command buffer completed.
    func publishPreparation(
        textures: [PreparedTexture],
        meshes: [PreparedMesh],
        failedTextures: [(reference: TextureReference, token: UUID)],
        failedMeshes: [(key: RenderMeshResourceKey, token: UUID)],
        epoch: UInt64
    ) -> PublicationOutcome {
        lock.lock()
        var outcome = PublicationOutcome(superseded: epoch != preparationEpoch)
        var newlyFailed: [TextureReference] = []
        for prepared in textures {
            guard pendingTexturePublications.isCurrent(prepared.reference, token: prepared.token) else {
                outcome.rejected += 1
                continue
            }
            pendingTexturePublications.end(prepared.reference, token: prepared.token)
            outcome.published += 1
            guard textureResourceCache[prepared.reference] == nil else { continue }
            textureResourceCache[prepared.reference] = prepared.texture
            failedTextureReferences.remove(prepared.reference)
            textureGeneration &+= 1
            offFramePublicationCounters.textures += 1
            offFramePublicationCounters.uploadBytes += prepared.texture.allocatedSize
            if releasedTextureIdentities.consumeRelease(of: prepared.reference) {
                offFramePublicationCounters.textureRedecodes += 1
            }
        }
        for prepared in meshes {
            guard pendingMeshPublications.isCurrent(prepared.key, token: prepared.token) else {
                outcome.rejected += 1
                continue
            }
            pendingMeshPublications.end(prepared.key, token: prepared.token)
            outcome.published += 1
            guard meshBufferCache[prepared.key] == nil else { continue }
            meshBufferCache[prepared.key] = prepared.buffers
            if prepared.key.contentVersion >= (latestMeshResourceKeys[prepared.key.meshID]?.contentVersion ?? 0) {
                latestMeshResourceKeys[prepared.key.meshID] = prepared.key
            }
            offFramePublicationCounters.meshes += 1
            offFramePublicationCounters.uploadBytes += prepared.buffers.memoryByteCount
            if releasedMeshGenerations.consumeRelease(of: prepared.key) {
                offFramePublicationCounters.meshReuploads += 1
            }
        }
        for failed in failedTextures where pendingTexturePublications.isCurrent(failed.reference, token: failed.token) {
            pendingTexturePublications.end(failed.reference, token: failed.token)
            outcome.failedTextures.append(failed.reference)
            if failedTextureReferences.insert(failed.reference).inserted {
                newlyFailed.append(failed.reference)
                textureGeneration &+= 1
            }
        }
        for failed in failedMeshes where pendingMeshPublications.isCurrent(failed.key, token: failed.token) {
            pendingMeshPublications.end(failed.key, token: failed.token)
            outcome.failedMeshCount += 1
        }
        offFramePublicationCounters.rejected += outcome.rejected
        // A published resource no frame references yet (a deferred request whose content left, or a
        // pinned one cancelled meanwhile) must not outlive the next frame's prune.
        if outcome.published > 0 || outcome.rejected > 0 { preparationNeedsPrune = true }
        lock.unlock()
        for reference in newlyFailed {
            Self.preparationLogger.error("Prepared texture load failed for \(Self.preparationLogName(for: reference))")
        }
        return outcome
    }

    /// Withdraws a cancelled preparation's tokens (its late results are rejected) and drops its pin, so
    /// the next frame releases whatever it published that no frame references.
    func cancelPreparation(
        pinID: UInt64?,
        textureTokens: [(reference: TextureReference, token: UUID)],
        meshTokens: [(key: RenderMeshResourceKey, token: UUID)]
    ) {
        lock.lock()
        for entry in textureTokens { pendingTexturePublications.withdraw(entry.reference, token: entry.token) }
        for entry in meshTokens { pendingMeshPublications.withdraw(entry.key, token: entry.token) }
        if let pinID, preparationPins.removeValue(forKey: pinID) != nil { preparationNeedsPrune = true }
        lock.unlock()
    }

    /// The ticket finished: a frame that references every pinned resource now takes ownership.
    func finishPreparation(pinID: UInt64) {
        lock.lock()
        if preparationPins[pinID] != nil {
            preparationPins[pinID]?.canHandOff = true
            preparationNeedsPrune = true
        }
        lock.unlock()
    }

    /// Hands finished pins over to the scene when this frame's submission references all of their
    /// resources; from then on residency follows scene membership as for any other resource.
    func handOffPreparationPins(
        activeTextureReferences: Set<TextureReference>,
        activeMeshIDs: Set<UUID>,
        activeMeshGenerations: Set<RenderMeshResourceKey>?
    ) {
        lock.lock()
        defer { lock.unlock() }
        guard !preparationPins.isEmpty else { return }
        for (pinID, pin) in preparationPins where pin.canHandOff {
            let texturesOwned = pin.textures.allSatisfy { activeTextureReferences.contains($0) }
            let meshesOwned = pin.meshes.allSatisfy {
                activeMeshGenerations?.contains($0) ?? activeMeshIDs.contains($0.meshID)
            }
            if texturesOwned && meshesOwned { preparationPins.removeValue(forKey: pinID) }
        }
    }

    /// Returns and clears whether preparation requires the next frame to prune.
    func consumePreparationPruneRequest() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        let requested = preparationNeedsPrune
        preparationNeedsPrune = false
        return requested
    }

    /// Moves the publication counters accumulated since the previous frame into `stats`.
    func drainOffFramePublicationCounters(into stats: inout RendererStats) {
        lock.lock()
        let counters = offFramePublicationCounters
        offFramePublicationCounters = OffFramePublicationCounters()
        lock.unlock()
        guard counters != OffFramePublicationCounters() else { return }
        stats.preparedTexturePublicationCount += counters.textures
        stats.preparedMeshPublicationCount += counters.meshes
        stats.preparedUploadByteCount += counters.uploadBytes
        stats.preparedPublicationRejectedCount += counters.rejected
        stats.textureRedecodeCount += counters.textureRedecodes
        stats.meshBufferReuploadCount += counters.meshReuploads
    }

    /// Diagnostics for tests: live pins and pending publications.
    var preparationStateCounts: (pins: Int, pendingTextures: Int, pendingMeshes: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (preparationPins.count, pendingTexturePublications.count, pendingMeshPublications.count)
    }

    /// Whether a static texture identity is resident (diagnostics for tests).
    func hasCachedTexture(_ reference: TextureReference) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return textureResourceCache[reference.unpinnedIdentity] != nil
    }

    /// The cached texture for `reference`, if resident; never loads. The path tracer's atlas copies generated
    /// maps from it instead of reading their bytes back.
    func cachedTexture(_ reference: TextureReference) -> MTLTexture? {
        lock.lock()
        defer { lock.unlock() }
        return textureResourceCache[reference.unpinnedIdentity]
    }

    /// Caller holds the lock.
    private func pinnedTextureIdentities() -> Set<TextureReference> {
        guard !preparationPins.isEmpty else { return [] }
        return preparationPins.values.reduce(into: Set<TextureReference>()) { $0.formUnion($1.textures) }
    }

    /// Caller holds the lock.
    private func pinnedMeshGenerations() -> Set<RenderMeshResourceKey> {
        guard !preparationPins.isEmpty else { return [] }
        return preparationPins.values.reduce(into: Set<RenderMeshResourceKey>()) { $0.formUnion($1.meshes) }
    }

    private static let preparationLogger = AtomicLog.logger("MetalResourcePreparation")

    private static func preparationLogName(for reference: TextureReference) -> String {
        if case .file(let url) = reference.source { return url.path }
        return "generated texture"
    }
}
