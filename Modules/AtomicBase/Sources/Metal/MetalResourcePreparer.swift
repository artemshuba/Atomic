import Foundation
import Metal

/// Runs the CPU half of off-frame resource preparation (file I/O, decode, staging copies).
///
/// The determinism seam of off-frame
/// preparation: production uses ``BoundedResourcePreparationExecutor``; tests inject
/// ``ManualResourcePreparationExecutor`` and advance it per tick so a flythrough is reproducible.
protocol ResourcePreparationExecutor: AnyObject, Sendable {
    /// Schedules `work`. Higher priorities start first; equal priorities run in submission order.
    func enqueue(priority: ResourcePreparationPriority, _ work: @escaping @Sendable () -> Void)
}

/// At most `maxConcurrentJobs` preparation jobs at once on a utility-QoS concurrent queue, so decode
/// never floods the CPU or the memory of concurrently decoded images.
final class BoundedResourcePreparationExecutor: ResourcePreparationExecutor, @unchecked Sendable {
    /// Half the active cores, between one and four.
    static var defaultConcurrency: Int {
        max(1, min(4, ProcessInfo.processInfo.activeProcessorCount / 2))
    }

    let maxConcurrentJobs: Int
    private let lock = NSLock()
    private var queues = PriorityWorkQueues()
    private var runningJobs = 0
    private let dispatchQueue: DispatchQueue

    init(maxConcurrentJobs: Int = BoundedResourcePreparationExecutor.defaultConcurrency) {
        self.maxConcurrentJobs = max(1, maxConcurrentJobs)
        dispatchQueue = DispatchQueue(label: "com.atomic.resource-preparation", qos: .utility,
                                      attributes: .concurrent)
    }

    func enqueue(priority: ResourcePreparationPriority, _ work: @escaping @Sendable () -> Void) {
        lock.lock()
        queues.append(work, priority: priority)
        let startsWorker = runningJobs < maxConcurrentJobs
        if startsWorker { runningJobs += 1 }
        lock.unlock()
        if startsWorker { dispatchQueue.async { [self] in drain() } }
    }

    private func drain() {
        while let work = nextWork() {
            autoreleasepool { work() }
        }
    }

    private func nextWork() -> (@Sendable () -> Void)? {
        lock.lock()
        defer { lock.unlock() }
        if let work = queues.popFirst() { return work }
        runningJobs -= 1
        return nil
    }
}

/// Runs nothing until told to: tests advance it explicitly, on the calling thread.
final class ManualResourcePreparationExecutor: ResourcePreparationExecutor, @unchecked Sendable {
    private let lock = NSLock()
    private var queues = PriorityWorkQueues()

    init() {}

    /// Work items waiting to run.
    var pendingCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return queues.count
    }

    func enqueue(priority: ResourcePreparationPriority, _ work: @escaping @Sendable () -> Void) {
        lock.lock()
        queues.append(work, priority: priority)
        lock.unlock()
    }

    /// Runs the next item (highest priority, then oldest). Returns `false` when nothing was queued.
    @discardableResult
    func runNext() -> Bool {
        lock.lock()
        let work = queues.popFirst()
        lock.unlock()
        guard let work else { return false }
        autoreleasepool { work() }
        return true
    }

    /// Runs items until the queue is empty, including items enqueued meanwhile. Returns how many ran.
    @discardableResult
    func runAll() -> Int {
        var count = 0
        while runNext() { count += 1 }
        return count
    }
}

/// FIFO queues per priority. Not thread-safe; owners lock.
private struct PriorityWorkQueues {
    private var queues: [[(@Sendable () -> Void)?]] = Array(repeating: [], count: ResourcePreparationPriority.allCases.count)
    private var heads: [Int] = Array(repeating: 0, count: ResourcePreparationPriority.allCases.count)

    var count: Int {
        zip(queues, heads).reduce(0) { $0 + $1.0.count - $1.1 }
    }

    mutating func append(_ work: @escaping @Sendable () -> Void, priority: ResourcePreparationPriority) {
        queues[priority.rawValue].append(work)
    }

    mutating func popFirst() -> (@Sendable () -> Void)? {
        for index in queues.indices.reversed() where heads[index] < queues[index].count {
            let work = queues[index][heads[index]]
            // A busy queue may never drain. Release the capture now and compact amortized O(1).
            queues[index][heads[index]] = nil
            heads[index] += 1
            if heads[index] >= queues[index].count - heads[index] {
                queues[index].removeFirst(heads[index])
                heads[index] = 0
            }
            return work
        }
        return nil
    }
}

/// Off-frame resource preparation for ``MetalRenderer``.
///
/// One job per ticket: each texture decodes as its own executor item into CPU-visible staging storage
/// (``TextureLoader/loadStagingTexture(_:)``, identical decode and mips to the frame-path load), all
/// meshes copy into staging buffers in one item, and when the last item finishes a single blit command
/// buffer on the preparer's own queue copies everything into private storage. Its completion handler
/// publishes to ``MetalResourceCache`` — only for tokens still current, so cancellation, a newer
/// request and ``MetalResourceCache/clear()`` all win over a late completion (ABA-safe) — and finishes
/// the ticket. The frame path never waits for any of this.
final class MetalResourcePreparer: @unchecked Sendable {
    private static let logger = AtomicLog.logger("MetalResourcePreparation")

    private let device: MTLDevice
    private let cache: MetalResourceCache
    /// Dedicated transfer queue: preparation blits never interleave with frame command buffers.
    private let uploadQueue: MTLCommandQueue?
    /// Shared by per-job texture loaders for their software sRGB conversion.
    private let conversionQueue: MTLCommandQueue?
    private let lock = NSLock()
    private var executor: any ResourcePreparationExecutor
    private var liveJobs: [UInt64: Job] = [:]
    /// Test seam: when set, every upload command buffer waits on the GPU for this event to reach
    /// `uploadGateValue` before its copies run, so a test can cancel a ticket deterministically after
    /// its upload was committed and before it completed.
    private var uploadGate: (event: MTLSharedEvent, value: UInt64)?

    /// Test seam for observing lifetimes independently of cache counters, including deferred jobs.
    typealias SettlementObserver = @Sendable (AnyObject, ResourcePreparationTicket, [MTLResource]) -> Void
    private let observeSettlement: SettlementObserver?

    init(device: MTLDevice, cache: MetalResourceCache,
         executor: any ResourcePreparationExecutor = BoundedResourcePreparationExecutor(),
         observeSettlement: SettlementObserver? = nil) {
        self.observeSettlement = observeSettlement
        self.device = device
        self.cache = cache
        self.executor = executor
        uploadQueue = device.makeCommandQueue()
        uploadQueue?.label = "Atomic resource preparation upload"
        conversionQueue = device.makeCommandQueue()
        conversionQueue?.label = "Atomic resource preparation conversion"
        cache.setDeferredPreparationRequester { [weak self] item in
            self?.prepareDeferred(item)
        }
    }

    /// Replaces the executor for jobs started afterwards (tests inject a manual one).
    func setExecutor(_ executor: any ResourcePreparationExecutor) {
        lock.lock()
        self.executor = executor
        lock.unlock()
    }

    /// Installs or removes the upload gate (see `uploadGate`).
    func setUploadGate(_ event: MTLSharedEvent?, value: UInt64) {
        lock.lock()
        uploadGate = event.map { ($0, value) }
        lock.unlock()
    }

    /// Waits until no job has background or GPU work outstanding, including deferred frame requests
    /// and cancelled jobs whose committed upload has not completed yet.
    func waitUntilIdle() async {
        while let ticket = anyLiveTicket() {
            await ticket.waitUntilWorkSettled()
        }
    }

    private func anyLiveTicket() -> ResourcePreparationTicket? {
        lock.lock()
        defer { lock.unlock() }
        return liveJobs.values.first?.ticket
    }

    /// Jobs whose background or GPU work is still outstanding.
    var liveJobCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return liveJobs.count
    }

    /// Starts a pinned preparation for a host request.
    func prepare(_ request: ResourcePreparationRequest, priority: ResourcePreparationPriority) -> ResourcePreparationTicket {
        let ticket = ResourcePreparationTicket(priority: priority)
        start(ticket: ticket, textures: request.textures, meshes: request.meshes, pins: true, skipPending: false)
        return ticket
    }

    /// Starts an unpinned preparation for a resource a frame reached unprepared under
    /// ``UnpreparedResourcePolicy/deferWithPlaceholder``.
    private func prepareDeferred(_ item: MetalResourceCache.DeferredPreparation) {
        let ticket = ResourcePreparationTicket(priority: .normal)
        switch item {
        case .texture(let reference):
            start(ticket: ticket, textures: [reference], meshes: [], pins: false, skipPending: true)
        case .mesh(let mesh):
            start(ticket: ticket, textures: [], meshes: [mesh], pins: false, skipPending: true)
        }
    }

    /// Cancels every live job (renderer teardown).
    func cancelAll() {
        lock.lock()
        let tickets = liveJobs.values.map(\.ticket)
        lock.unlock()
        for ticket in tickets { ticket.cancel() }
    }

    private func start(
        ticket: ResourcePreparationTicket,
        textures: [TextureReference],
        meshes: [Mesh],
        pins: Bool,
        skipPending: Bool
    ) {
        // Static sources only: an animated reference prepares its frames, dynamic and external
        // textures are not cached by identity.
        var staticTextures: [TextureReference] = []
        for reference in textures {
            for frame in reference.residentFrames {
                switch frame.source {
                case .file, .generated: staticTextures.append(frame.unpinnedIdentity)
                case .dynamic, .external, .animated: continue
                }
            }
        }
        // The frame path never uploads a mesh without vertices, so neither does preparation.
        var meshesByKey: [RenderMeshResourceKey: Mesh] = [:]
        var meshKeys: [RenderMeshResourceKey] = []
        for mesh in meshes where !mesh.vertices.isEmpty {
            let key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
            if meshesByKey.updateValue(mesh, forKey: key) == nil { meshKeys.append(key) }
        }

        let pinID = pins ? ticket.id : nil
        let plan = cache.beginPreparation(pinID: pinID, textures: staticTextures, meshKeys: meshKeys,
                                          skipPending: skipPending)
        let job = Job(ticket: ticket, pinID: pinID, plan: plan,
                      meshes: plan.meshTokens.compactMap { meshesByKey[$0.key] })
        // liveJobs owns pending work. A settled ticket can still release its pin, but must
        // never keep the job, source meshes or staging allocations alive.
        ticket.setCancellationHandler { [weak cache, weak job] in
            let pending = job
            pending?.markCancelled()
            cache?.cancelPreparation(pinID: pinID, textureTokens: pending?.plan.textureTokens ?? [],
                                     meshTokens: pending?.plan.meshTokens ?? [])
        }
        guard !plan.isEmpty else {
            // Everything is already resident (pinned above): nothing to load.
            finish(job, outcome: MetalResourceCache.PublicationOutcome())
            return
        }

        lock.lock()
        liveJobs[ticket.id] = job
        let executor = self.executor
        lock.unlock()

        let priority = ticket.priority
        for (index, entry) in plan.textureTokens.enumerated() {
            executor.enqueue(priority: priority) { [weak self] in
                self?.decodeTexture(entry.reference, index: index, job: job)
            }
        }
        if !plan.meshTokens.isEmpty {
            executor.enqueue(priority: priority) { [weak self] in
                self?.stageMeshes(job: job)
            }
        }
    }

    // MARK: CPU stage

    private func decodeTexture(_ reference: TextureReference, index: Int, job: Job) {
        if !job.isCancelled {
            do {
                let loader = TextureLoader(device: device, conversionQueue: conversionQueue)
                job.setStagedTexture(try loader.loadStagingTexture(reference), at: index)
            } catch {
                Self.logger.debug("Staging decode failed: \(error)")
            }
        }
        if job.completeWorkItem() { upload(job) }
    }

    private func stageMeshes(job: Job) {
        if !job.isCancelled {
            for (index, mesh) in job.meshes.enumerated() {
                let vertices = makeStagingBuffer(mesh.deformedVertices)
                let indices = mesh.indices.isEmpty ? nil : makeStagingBuffer(mesh.indices)
                guard let vertices, mesh.indices.isEmpty || indices != nil else { continue }
                job.setStagedMesh(StagedMesh(vertices: vertices, indices: indices), at: index)
            }
        }
        if job.completeWorkItem() { upload(job) }
    }

    private func makeStagingBuffer<Element>(_ values: [Element]) -> MTLBuffer? {
        let length = values.count * MemoryLayout<Element>.stride
        guard length > 0 else { return nil }
        return values.withUnsafeBytes { bytes in
            bytes.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: length, options: .storageModeShared) }
        }
    }

    // MARK: GPU stage

    /// Encodes the staging → private copies of a job whose CPU work is done and commits them.
    private func upload(_ job: Job) {
        guard !job.isCancelled else {
            settle(job)
            return
        }
        let staged = job.stagedResources()
        var preparedTextures: [MetalResourceCache.PreparedTexture] = []
        var preparedMeshes: [MetalResourceCache.PreparedMesh] = []
        var failedTextures = job.plan.textureTokens.enumerated()
            .filter { staged.textures[$0.offset] == nil }.map(\.element)
        var failedMeshes = job.plan.meshTokens.enumerated()
            .filter { staged.meshes[$0.offset] == nil }.map(\.element)

        lock.lock()
        let gate = uploadGate
        lock.unlock()
        let commandBuffer = uploadQueue?.makeCommandBuffer()
        // A wait must be encoded before the blit encoder opens.
        if let gate { commandBuffer?.encodeWaitForEvent(gate.event, value: gate.value) }
        guard let commandBuffer, let blit = commandBuffer.makeBlitCommandEncoder() else {
            publish(job, textures: [], meshes: [], failedTextures: job.plan.textureTokens,
                    failedMeshes: job.plan.meshTokens)
            return
        }
        commandBuffer.label = "Resource preparation \(job.ticket.id)"

        for (index, entry) in job.plan.textureTokens.enumerated() {
            guard let source = staged.textures[index] else { continue }
            guard let destination = makePrivateCopyTarget(of: source) else {
                failedTextures.append(entry)
                continue
            }
            blit.copy(from: source, to: destination)
            preparedTextures.append(.init(reference: entry.reference, token: entry.token, texture: destination))
        }
        for (index, entry) in job.plan.meshTokens.enumerated() {
            guard let stagedMesh = staged.meshes[index] else { continue }
            let mesh = job.meshes[index]
            guard let vertexBuffer = device.makeBuffer(length: stagedMesh.vertices.length, options: .storageModePrivate) else {
                failedMeshes.append(entry)
                continue
            }
            var indexBuffer: MTLBuffer?
            if let stagedIndices = stagedMesh.indices {
                guard let buffer = device.makeBuffer(length: stagedIndices.length, options: .storageModePrivate) else {
                    failedMeshes.append(entry)
                    continue
                }
                blit.copy(from: stagedIndices, sourceOffset: 0, to: buffer, destinationOffset: 0,
                          size: stagedIndices.length)
                indexBuffer = buffer
            }
            blit.copy(from: stagedMesh.vertices, sourceOffset: 0, to: vertexBuffer, destinationOffset: 0,
                      size: stagedMesh.vertices.length)
            let buffers = GPUMeshBuffers(
                vertexBuffer: vertexBuffer,
                indexBuffer: indexBuffer,
                vertexCount: mesh.vertices.count,
                indexCount: mesh.indices.count,
                memoryByteCount: vertexBuffer.length + (indexBuffer?.length ?? 0),
                contentVersion: mesh.contentVersion,
                vertexContentVersion: mesh.vertexContentVersion,
                topologyContentVersion: mesh.topologyContentVersion)
            preparedMeshes.append(.init(key: entry.key, token: entry.token, buffers: buffers))
        }
        blit.endEncoding()
        // The staging copies stay alive until completion through this capture, then drop.
        let batch = UploadBatch(textures: preparedTextures, meshes: preparedMeshes, failedTextures: failedTextures,
                                failedMeshes: failedMeshes, staged: staged)
        commandBuffer.addCompletedHandler { [weak self, batch] completed in
            guard let self else {
                job.ticket.finish(.failure(CancellationError()))
                job.ticket.markWorkSettled()
                return
            }
            if completed.status == .completed {
                self.publish(job, textures: batch.textures, meshes: batch.meshes,
                             failedTextures: batch.failedTextures, failedMeshes: batch.failedMeshes)
            } else {
                Self.logger.error("Resource preparation upload failed: \(String(describing: completed.error))")
                self.publish(job, textures: [], meshes: [], failedTextures: job.plan.textureTokens,
                             failedMeshes: job.plan.meshTokens)
            }
            batch.releaseStaging()
        }
        commandBuffer.commit()
    }

    private func makePrivateCopyTarget(of source: MTLTexture) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = source.textureType
        descriptor.pixelFormat = source.pixelFormat
        descriptor.width = source.width
        descriptor.height = source.height
        descriptor.depth = source.depth
        descriptor.mipmapLevelCount = source.mipmapLevelCount
        descriptor.arrayLength = source.arrayLength
        descriptor.sampleCount = source.sampleCount
        descriptor.usage = source.usage
        // A generated asset's channel swizzle lives on the texture, not in its texels; dropping it
        // would sample a two-channel normal map or a swapped colour differently from a frame load.
        descriptor.swizzle = source.swizzle
        descriptor.storageMode = .private
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = source.label
        return texture
    }

    private func publish(
        _ job: Job,
        textures: [MetalResourceCache.PreparedTexture],
        meshes: [MetalResourceCache.PreparedMesh],
        failedTextures: [(reference: TextureReference, token: UUID)],
        failedMeshes: [(key: RenderMeshResourceKey, token: UUID)]
    ) {
        let outcome = cache.publishPreparation(textures: textures, meshes: meshes, failedTextures: failedTextures,
                                               failedMeshes: failedMeshes, epoch: job.plan.epoch)
        finish(job, outcome: outcome)
    }

    private func finish(_ job: Job, outcome: MetalResourceCache.PublicationOutcome) {
        if outcome.superseded {
            job.ticket.finish(.failure(ResourcePreparationError.superseded))
        } else if !outcome.failedTextures.isEmpty || outcome.failedMeshCount > 0 {
            job.ticket.finish(.failure(ResourcePreparationError.failed(
                textures: outcome.failedTextures, meshCount: outcome.failedMeshCount)))
        } else {
            job.ticket.finish(.success(()))
        }
        if let pinID = job.pinID, job.ticket.state != .cancelled {
            cache.finishPreparation(pinID: pinID)
        }
        settle(job)
    }

    private func settle(_ job: Job) {
        if let observeSettlement {
            let staged = job.stagedResources()
            var resources: [MTLResource] = staged.textures.compactMap { $0 }
            for case let mesh? in staged.meshes {
                resources.append(mesh.vertices)
                if let indices = mesh.indices { resources.append(indices) }
            }
            observeSettlement(job, job.ticket, resources)
        }
        lock.lock()
        liveJobs.removeValue(forKey: job.ticket.id)
        lock.unlock()
        job.ticket.markWorkSettled()
    }
}

/// Results of one upload command buffer, handed to its completion handler. Immutable except for the
/// staging copies, which the handler drops once the GPU has read them.
private final class UploadBatch: @unchecked Sendable {
    let textures: [MetalResourceCache.PreparedTexture]
    let meshes: [MetalResourceCache.PreparedMesh]
    let failedTextures: [(reference: TextureReference, token: UUID)]
    let failedMeshes: [(key: RenderMeshResourceKey, token: UUID)]
    private var staged: (textures: [MTLTexture?], meshes: [StagedMesh?])?

    init(textures: [MetalResourceCache.PreparedTexture], meshes: [MetalResourceCache.PreparedMesh],
         failedTextures: [(reference: TextureReference, token: UUID)],
         failedMeshes: [(key: RenderMeshResourceKey, token: UUID)],
         staged: (textures: [MTLTexture?], meshes: [StagedMesh?])) {
        self.textures = textures
        self.meshes = meshes
        self.failedTextures = failedTextures
        self.failedMeshes = failedMeshes
        self.staged = staged
    }

    /// Called once, from the completion handler.
    func releaseStaging() { staged = nil }
}

/// CPU-staged mesh buffers awaiting their private copy.
private struct StagedMesh {
    let vertices: MTLBuffer
    let indices: MTLBuffer?
}

/// Mutable state of one preparation job, shared by its executor items and its completion handler.
private final class Job: @unchecked Sendable {
    let ticket: ResourcePreparationTicket
    let pinID: UInt64?
    let plan: MetalResourceCache.PreparationPlan
    /// Mesh values in `plan.meshTokens` order.
    let meshes: [Mesh]

    private let lock = NSLock()
    private var cancelled = false
    private var remainingWorkItems: Int
    private var stagedTextures: [MTLTexture?]
    private var stagedMeshes: [StagedMesh?]

    init(ticket: ResourcePreparationTicket, pinID: UInt64?, plan: MetalResourceCache.PreparationPlan,
         meshes: [Mesh]) {
        self.ticket = ticket
        self.pinID = pinID
        self.plan = plan
        self.meshes = meshes
        remainingWorkItems = plan.textureTokens.count + (plan.meshTokens.isEmpty ? 0 : 1)
        stagedTextures = Array(repeating: nil, count: plan.textureTokens.count)
        stagedMeshes = Array(repeating: nil, count: plan.meshTokens.count)
    }

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func markCancelled() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    func setStagedTexture(_ texture: MTLTexture, at index: Int) {
        lock.lock()
        stagedTextures[index] = texture
        lock.unlock()
    }

    func setStagedMesh(_ mesh: StagedMesh, at index: Int) {
        lock.lock()
        stagedMeshes[index] = mesh
        lock.unlock()
    }

    /// Returns `true` for the item that finished the job's CPU work.
    func completeWorkItem() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        remainingWorkItems -= 1
        return remainingWorkItems == 0
    }

    func stagedResources() -> (textures: [MTLTexture?], meshes: [StagedMesh?]) {
        lock.lock()
        defer { lock.unlock() }
        return (stagedTextures, stagedMeshes)
    }
}
