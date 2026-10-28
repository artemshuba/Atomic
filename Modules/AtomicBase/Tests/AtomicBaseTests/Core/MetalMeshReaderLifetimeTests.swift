import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MetalMeshReaderLifetimeTests: XCTestCase {
    func testMeshBorrowedByPendingFrameMustNotChangeWhenOriginalSlotIsReused() throws {
        let device = try makeDevice()
        let cache = MetalResourceCache(device: device)
        let preparer = MetalFrameResourcePreparer(
            resourceCache: cache,
            selectionWirePass: MetalSelectionWirePass(device: device)
        )
        let collector = SceneRenderCollector()
        let (scene, camera) = try makeScene()
        let node = scene.addMesh(name: "Shared across frame slots", mesh: Primitives.cube(size: 1))
        let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let slots = MetalFramesInFlight(maxFramesInFlight: 3)

        func prepare(slot: Int) throws -> (GPUMeshBuffers, RendererStats) {
            let submission = collector.collect(scene: scene, camera: camera)
            let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
            var keys = Set<RenderMeshResourceKey>()
            var stats = RendererStats()
            let requests = preparer.prepareVisibleMeshes(
                submission: submission,
                snapshot: snapshot,
                culledObjectIDs: nil,
                requestedKeys: &keys,
                stats: &stats
            )
            cache.uploadBuffers(for: requests, frameSlot: slot, stats: &stats)
            let key = RenderMeshResourceKey(
                meshID: component.mesh.id,
                contentVersion: component.mesh.contentVersion
            )
            return (try XCTUnwrap(cache.cachedBuffers(for: key)), stats)
        }

        // The first GPU frame completed; its allocation remains current and reusable by static frames.
        let originalSlot = slots.beginFrame()
        XCTAssertEqual(originalSlot, 0)
        let (original, _) = try prepare(slot: originalSlot)
        slots.signalFrameCompleted(slot: originalSlot)

        // Two newer frames borrow the unchanged current allocation. They are still outstanding when
        // slot 0 becomes the next slot leased. No GPU timing is needed to prove byte aliasing here.
        let pendingSlot1 = slots.beginFrame()
        defer { slots.signalFrameCompleted(slot: pendingSlot1) }
        let (borrowed, unchangedStats) = try prepare(slot: pendingSlot1)
        XCTAssertEqual(unchangedStats.meshUploadCount, 0)
        XCTAssertTrue(original.vertexBuffer === borrowed.vertexBuffer)
        let pendingSlot2 = slots.beginFrame()
        defer { slots.signalFrameCompleted(slot: pendingSlot2) }
        _ = try prepare(slot: pendingSlot2)

        let originalPosition = borrowed.vertexBuffer.contents().load(as: Vertex.self).position
        let reusedSlot = slots.beginFrame()
        defer { slots.signalFrameCompleted(slot: reusedSlot) }
        XCTAssertEqual(reusedSlot, originalSlot)
        var changed = component.mesh
        changed.vertices[0].position = originalPosition + Vector3(0.125, 0, 0)
        component.mesh = changed
        let (updated, changedStats) = try prepare(slot: reusedSlot)
        XCTAssertEqual(changedStats.meshUploadCount, 1)
        XCTAssertEqual(
            updated.vertexBuffer.contents().load(as: Vertex.self).position,
            originalPosition + Vector3(0.125, 0, 0)
        )
        XCTAssertEqual(
            borrowed.vertexBuffer.contents().load(as: Vertex.self).position,
            originalPosition,
            "A pending frame in slot 1 still owns the previous revision; leasing slot 0 cannot authorize overwriting its bytes."
        )
    }

    func testTwoDelayedGPUReadersSurviveWrapGrowthPruneAndReset() throws {
        let device = try makeDevice()
        let cache = MetalResourceCache(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let gate = try XCTUnwrap(device.makeSharedEvent())
        let slots = MetalFramesInFlight()
        var commands: [MTLCommandBuffer] = []
        // Never leave a GPU queue parked at an event if an assertion/unwrap throws.
        defer {
            gate.signaledValue = 2
            commands.forEach { $0.waitUntilCompleted() }
        }
        var mesh = Primitives.cube()
        var stats = RendererStats()
        let originalSlot = slots.beginFrame()
        let oldKey = MetalMeshBufferUploadRequest(mesh: mesh).key
        _ = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: originalSlot, stats: &stats))
        slots.signalFrameCompleted(slot: originalSlot)
        let expectedVertices = mesh.vertices.withUnsafeBytes { Data($0) }
        let expectedIndices = mesh.indices.withUnsafeBytes { Data($0) }
        var reads: [(MTLBuffer, MTLBuffer)] = []
        for value in 1...2 {
            let slot = slots.beginFrame()
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            XCTAssertTrue(command.retainedReferences)
            command.encodeWaitForEvent(gate, value: UInt64(value))
            let read = try autoreleasepool {
                let buffers = try XCTUnwrap(cache.cachedBuffers(for: oldKey))
                return try encodeRead(buffers, command: command, device: device)
            }
            command.addCompletedHandler { _ in slots.signalFrameCompleted(slot: slot) }
            commands.append(command)
            reads.append(read)
            command.commit()
        }
        let wrapped = slots.beginFrame()
        XCTAssertEqual(wrapped, originalSlot)
        defer { slots.signalFrameCompleted(slot: wrapped) }
        // Grow both allocations under the same logical asset ID, then remove cache ownership.
        mesh.vertices = Array(repeating: mesh.vertices[0], count: 4096)
        mesh.indices = (0..<4095).map { UInt32($0) }
        let grown = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: wrapped, stats: &stats))
        XCTAssertEqual(grown.vertexBuffer.length, 4096 * MemoryLayout<Vertex>.stride)
        XCTAssertEqual(grown.indexBuffer?.length, 4095 * MemoryLayout<UInt32>.stride)
        cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [MetalMeshBufferUploadRequest(mesh: mesh).key])
        XCTAssertNil(cache.cachedBuffers(for: oldKey))
        XCTAssertEqual(cache.meshBufferCacheCount, 1)
        cache.clear()
        XCTAssertEqual(cache.meshBufferCacheCount, 0)
        XCTAssertEqual(cache.meshBufferMemoryByteCount, 0)
        XCTAssertNotEqual(commands[0].status, .completed)
        XCTAssertNotEqual(commands[1].status, .completed)

        gate.signaledValue = 1
        commands[0].waitUntilCompleted()
        assertCompleted(commands[0])
        assertBytes(reads[0], vertices: expectedVertices, indices: expectedIndices)
        XCTAssertNotEqual(commands[1].status, .completed, "The second independent reader is still gated")
        mesh.mutateVertices { $0[0].position.z += 7 }
        _ = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: wrapped, stats: &stats))
        cache.clear()
        gate.signaledValue = 2
        commands[1].waitUntilCompleted()
        assertCompleted(commands[1])
        assertBytes(reads[1], vertices: expectedVertices, indices: expectedIndices)
    }

    func testAllocationFailuresDoNotPublishPartialGenerationsAndRetrySucceeds() throws {
        let device = try makeDevice()
        // Fail either the new vertex allocation or the following index allocation.
        for failedCall in [3, 4] {
            let ledger = AllocationLedger(device: device, failingCalls: [failedCall])
            let cache = MetalResourceCache(device: device, meshBufferAllocator: ledger.allocate)
            var original = Primitives.cube()
            var stats = RendererStats()
            let first = try XCTUnwrap(cache.buffers(for: original, stats: &stats))
            let originalKey = MetalMeshBufferUploadRequest(mesh: original).key
            let originalBytes = Data(bytes: first.vertexBuffer.contents(), count: first.vertexBuffer.length)
            original.mutateVertices { $0[0].position.x += 5 }
            original.indices.reverse()
            let request = MetalMeshBufferUploadRequest(mesh: original)
            let uploads = stats.meshUploadCount
            let indexUploads = stats.meshIndexUploadCount
            try autoreleasepool {
                XCTAssertNil(cache.uploadBuffers(for: request, stats: &stats))
                XCTAssertFalse(cache.hasValidBuffers(for: request.key))
                XCTAssertEqual(cache.meshBufferCacheCount, 1)
                XCTAssertTrue(cache.cachedBuffers(for: originalKey)?.vertexBuffer === first.vertexBuffer)
                XCTAssertEqual(cache.meshBufferMemoryByteCount, first.memoryByteCount)
                XCTAssertEqual(stats.meshUploadCount, uploads)
                XCTAssertEqual(stats.meshIndexUploadCount, indexUploads)
                XCTAssertEqual(Data(bytes: first.vertexBuffer.contents(), count: first.vertexBuffer.length), originalBytes)
                // Retry must allocate and publish the complete requested generation.
                let retry = try XCTUnwrap(cache.uploadBuffers(for: request, stats: &stats))
                XCTAssertEqual(retry.vertexBuffer.contents().load(as: Vertex.self).position, original.vertices[0].position)
                let index = try XCTUnwrap(retry.indexBuffer)
                XCTAssertEqual(Data(bytes: index.contents(), count: index.length), original.indices.withUnsafeBytes { Data($0) })
                XCTAssertEqual(stats.meshUploadCount, uploads + 1)
                XCTAssertEqual(stats.meshIndexUploadCount, indexUploads + 1)
            }
            XCTAssertEqual(ledger.liveAllocationCount, 4, "Failed partial allocations must be released")
            cache.clear()
            XCTAssertEqual(cache.meshBufferCacheCount, 0)
            XCTAssertEqual(ledger.liveAllocationCount, 2, "Only the explicit original CPU owner remains")
        }
    }

    func testDiscardedUncommittedReaderReturnsItsSlotAndDoesNotHoldAllocations() throws {
        let device = try makeDevice()
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let ledger = AllocationLedger(device: device)
        let cache = MetalResourceCache(device: device, meshBufferAllocator: ledger.allocate)
        let slots = MetalFramesInFlight(maxFramesInFlight: 1)
        let slot = slots.beginFrame()
        try autoreleasepool {
            var stats = RendererStats()
            let buffers = try XCTUnwrap(cache.buffers(for: Primitives.cube(), frameSlot: slot, stats: &stats))
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            _ = try encodeRead(buffers, command: command, device: device)
            XCTAssertEqual(command.status, .notEnqueued)
            cache.clear()
            // Abandon before commit: there will be no completion callback to return this lease.
            slots.signalFrameCompleted(slot: slot)
        }
        XCTAssertEqual(ledger.liveAllocationCount, 0, "Application-visible allocations released with the discarded command")
        let reused = slots.beginFrame()
        XCTAssertEqual(reused, slot)
        slots.signalFrameCompleted(slot: reused)
    }

    func testRepeatedPendingBatchesBoundAllocationOwnershipAndReleaseAtDrain() throws {
        let device = try makeDevice()
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let ledger = AllocationLedger(device: device)
        let cache = MetalResourceCache(device: device, meshBufferAllocator: ledger.allocate)
        var mesh = Primitives.cube()
        let topologyBytes = mesh.indices.count * MemoryLayout<UInt32>.stride
        let vertexBytes = mesh.vertices.count * MemoryLayout<Vertex>.stride
        var stats = RendererStats()
        for batch in 0..<32 {
            try autoreleasepool {
                let gate = try XCTUnwrap(device.makeSharedEvent())
                var commands: [MTLCommandBuffer] = []
                var reads: [(MTLBuffer, MTLBuffer)] = []
                var expected: [Data] = []
                defer {
                    gate.signaledValue = 1
                    commands.forEach { $0.waitUntilCompleted() }
                }
                for slot in 0..<3 {
                    mesh.mutateVertices { $0[0].position.x = Float(batch * 3 + slot) }
                    expected.append(mesh.vertices.withUnsafeBytes { Data($0) })
                    let command = try XCTUnwrap(queue.makeCommandBuffer())
                    command.encodeWaitForEvent(gate, value: 1)
                    let read = try autoreleasepool {
                        let buffers = try XCTUnwrap(cache.buffers(for: mesh, frameSlot: slot, stats: &stats))
                        return try encodeRead(buffers, command: command, device: device)
                    }
                    reads.append(read)
                    commands.append(command)
                    command.commit()
                    cache.pruneMeshBufferCache(retaining: [mesh.id], generations: [MetalMeshBufferUploadRequest(mesh: mesh).key])
                    XCTAssertEqual(cache.meshBufferCacheCount, 1)
                    XCTAssertEqual(cache.meshBufferMemoryByteCount, vertexBytes + topologyBytes)
                }
                XCTAssertEqual(ledger.liveAllocationCount, 4, "Three pending immutable vertex generations share one topology")
                XCTAssertEqual(ledger.liveAllocationBytes, 3 * vertexBytes + topologyBytes)
                cache.clear()
                XCTAssertEqual(cache.meshBufferMemoryByteCount, 0)
                gate.signaledValue = 1
                for index in commands.indices {
                    commands[index].waitUntilCompleted()
                    assertCompleted(commands[index])
                    assertBytes(reads[index], vertices: expected[index], indices: mesh.indices.withUnsafeBytes { Data($0) })
                }
            }
            // Metal may retire its internal command/resource wrappers asynchronously after the
            // completion wait. Require eventual release, not destruction at this exact instant.
            let deadline = Date(timeIntervalSinceNow: 2)
            while ledger.liveAllocationCount != 0, Date() < deadline {
                Thread.sleep(forTimeInterval: 0.001)
            }
            XCTAssertEqual(ledger.liveAllocationCount, 0, "No application-visible mesh allocation survives settled batch \(batch)")
        }
        XCTAssertEqual(stats.meshUploadCount, 96)
        XCTAssertEqual(stats.meshIndexUploadCount, 32)
        XCTAssertEqual(ledger.highWaterAllocationCount, 4)
        print("[MESH-READERS] ownership: batches=32 pendingReaders=3 generations=96 indexUploads=32 "
              + "highWaterAllocations=\(ledger.highWaterAllocationCount) "
              + "highWaterLogicalBytes=\(3 * vertexBytes + topologyBytes) "
              + "settledLiveAllocations=\(ledger.liveAllocationCount)")
    }

    func testForwardPassMemoReleasesMeshesAfterEncodingEvenWhenEveryDrawIsExcluded() throws {
        let device = try makeDevice()
        let ledger = AllocationLedger(device: device)
        let cache = MetalResourceCache(device: device, meshBufferAllocator: ledger.allocate)
        let drawEncoder = MetalForwardDrawEncoder(
            device: device, materialBinder: MetalMaterialBinder(resourceCache: cache),
            resourceCache: cache, pipelines: MetalForwardPipelineStore(device: device), frameSlotCount: 3)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let (scene, camera) = try makeScene()
        let mesh = Primitives.cube()
        scene.addMesh(name: "Excluded", mesh: mesh)
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        XCTAssertEqual(snapshot.visibleItems.hot.count, 1)
        try autoreleasepool {
            var stats = RendererStats()
            _ = try XCTUnwrap(cache.buffers(for: mesh, stats: &stats))
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm, width: 4, height: 4, mipmapped: false)
            descriptor.usage = .renderTarget
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeRenderCommandEncoder(descriptor: pass))
            drawEncoder.drawRenderItemSnapshots(snapshot.visibleItems.hot, cold: snapshot.visibleItems.cold,
                encoder: encoder, stats: &stats, frameSlot: 0, instanceFrame: nil,
                excludedObjectIDs: Set(snapshot.visibleItems.hot.map(\.visibilityObjectID)))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            assertCompleted(command)
            XCTAssertEqual(stats.drawnMeshInstanceCount, 0)
            cache.clear()
        }
        withExtendedLifetime(drawEncoder) {
            XCTAssertEqual(ledger.liveAllocationCount, 0,
                "The reusable pass memo must not pin the previous scene after its cache is cleared")
        }
    }

    private func encodeRead(_ buffers: GPUMeshBuffers, command: MTLCommandBuffer,
                            device: MTLDevice) throws -> (MTLBuffer, MTLBuffer) {
        let index = try XCTUnwrap(buffers.indexBuffer)
        let vertices = try XCTUnwrap(device.makeBuffer(length: buffers.vertexBuffer.length, options: .storageModeShared))
        let indices = try XCTUnwrap(device.makeBuffer(length: index.length, options: .storageModeShared))
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: buffers.vertexBuffer, sourceOffset: 0, to: vertices, destinationOffset: 0, size: vertices.length)
        blit.copy(from: index, sourceOffset: 0, to: indices, destinationOffset: 0, size: indices.length)
        blit.endEncoding()
        return (vertices, indices)
    }

    private func assertBytes(_ read: (MTLBuffer, MTLBuffer), vertices: Data, indices: Data,
                             file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(Data(bytes: read.0.contents(), count: read.0.length), vertices, file: file, line: line)
        XCTAssertEqual(Data(bytes: read.1.contents(), count: read.1.length), indices, file: file, line: line)
    }

    private func assertCompleted(_ command: MTLCommandBuffer, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(command.status, .completed, file: file, line: line)
        XCTAssertNil(command.error, file: file, line: line)
    }

    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        return device
    }

    private func makeScene() throws -> (Scene, CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 60, far: 50)
        return (scene, try XCTUnwrap(cameraNode.getComponent(CameraComponent.self)))
    }
}

/// Tracks only application-visible MTLBuffer wrappers and their logical lengths. This is not
/// physical GPU residency; Metal/driver caches and readback allocations are deliberately excluded.
private final class AllocationLedger: @unchecked Sendable {
    private final class WeakBuffer {
        weak var value: MTLBuffer?
        init(_ value: MTLBuffer) { self.value = value }
    }
    private struct State {
        var calls = 0
        var buffers: [WeakBuffer] = []
        var highWater = 0
    }
    private let device: MTLDevice
    private let failingCalls: Set<Int>
    private let lock = NSLock()
    private var state = State()

    init(device: MTLDevice, failingCalls: Set<Int> = []) {
        self.device = device
        self.failingCalls = failingCalls
    }

    func allocate(_ bytes: UnsafeRawPointer, _ length: Int) -> MTLBuffer? {
        lock.lock()
        defer { lock.unlock() }
        state.calls += 1
        guard !failingCalls.contains(state.calls),
              let buffer = device.makeBuffer(bytes: bytes, length: length, options: .storageModeShared) else { return nil }
        state.buffers.removeAll { $0.value == nil }
        state.buffers.append(WeakBuffer(buffer))
        state.highWater = max(state.highWater, state.buffers.count)
        return buffer
    }

    var liveAllocationCount: Int {
        lock.lock(); defer { lock.unlock() }
        return state.buffers.filter { $0.value != nil }.count
    }
    var liveAllocationBytes: Int {
        lock.lock(); defer { lock.unlock() }
        return state.buffers.reduce(0) { $0 + ($1.value?.length ?? 0) }
    }
    var highWaterAllocationCount: Int {
        lock.lock(); defer { lock.unlock() }
        return state.highWater
    }
}
