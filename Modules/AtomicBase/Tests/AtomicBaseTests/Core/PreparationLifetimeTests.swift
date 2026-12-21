import AtomicStreamGrid
import Metal
import Synchronization
import XCTest
@testable import AtomicBase

/// Cache entries and live-job counts cannot detect an orphaned ticket or shared staging storage.
@MainActor
final class PreparationLifetimeTests: XCTestCase {
    private final class Probe: Sendable {
        private struct References: @unchecked Sendable {
            weak var job: AnyObject?
            weak var ticket: ResourcePreparationTicket?
            let staging: [Resource]
        }

        private final class Resource {
            weak var value: MTLResource?
            let bytes: Int

            init(_ value: MTLResource) {
                self.value = value
                bytes = value.allocatedSize
            }
        }

        private let observed = Mutex<References?>(nil)

        func record(_ job: AnyObject, ticket: ResourcePreparationTicket, staging: [MTLResource]) {
            observed.withLock {
                $0 = References(job: job, ticket: ticket, staging: staging.map(Resource.init))
            }
        }

        var stagedBytes: Int { observed.withLock { $0?.staging.reduce(0) { $0 + $1.bytes } ?? -1 } }
        var retainedBytes: Int {
            observed.withLock { $0?.staging.reduce(0) { $0 + ($1.value == nil ? 0 : $1.bytes) } ?? -1 }
        }
        var hasJob: Bool { observed.withLock { $0?.job != nil } }
        var hasTicket: Bool { observed.withLock { $0?.ticket != nil } }

        /// GPU completion can wake the test before the callback and its autorelease pool unwind.
        func checkReleased(keepingTicket: Bool = false, file: StaticString = #filePath, line: UInt = #line) async throws {
            let deadline = ContinuousClock.now + .seconds(2)
            while hasJob || retainedBytes != 0 || (!keepingTicket && hasTicket) {
                if ContinuousClock.now >= deadline { break }
                try await Task.sleep(for: .milliseconds(5))
            }
            XCTAssertFalse(hasJob, file: file, line: line)
            XCTAssertEqual(retainedBytes, 0, "staged \(stagedBytes) bytes", file: file, line: line)
            XCTAssertEqual(hasTicket, keepingTicket, file: file, line: line)
        }
    }

    private struct Fixture {
        let grid: StreamGrid
        let cache: MetalResourceCache
        let executor = ManualResourcePreparationExecutor()
        let probe = Probe()
        let preparer: MetalResourcePreparer
        let request: ResourcePreparationRequest

        @MainActor
        init() throws {
            grid = try StressSceneFactory.streamGrid(scale: .ci)
            request = ResourcePreparationRequest(subtree: grid.cell(.init(column: 1, row: 1)).root)
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            cache = MetalResourceCache(device: device)
            preparer = MetalResourcePreparer(device: device, cache: cache, executor: executor,
                                              observeSettlement: probe.record)
        }

        func prune() {
            var stats = RendererStats()
            cache.pruneTextureResourceCache(retaining: [], stats: &stats)
            cache.pruneMeshBufferCache(retaining: [])
        }
    }

    func testSuccessWithoutCancelReleasesStagingEvenWithMoreWorkQueued() async throws {
        let f = try Fixture()
        var ticket: ResourcePreparationTicket? = f.preparer.prepare(f.request, priority: .normal)
        let backlog = f.request.textures.count + 2
        for _ in 0..<backlog { f.executor.enqueue(priority: .normal) {} }
        for _ in 0...f.request.textures.count { XCTAssertTrue(f.executor.runNext()) }
        try await ticket?.value
        await f.preparer.waitUntilIdle()
        XCTAssertEqual(f.executor.pendingCount, backlog)
        XCTAssertGreaterThan(f.probe.stagedBytes, 0)
        ticket = nil
        try await f.probe.checkReleased()
        XCTAssertEqual(f.cache.preparationStateCounts.pins, 1)
        f.cache.handOffPreparationPins(activeTextureReferences: Set(f.request.textures),
                                       activeMeshIDs: Set(f.request.meshes.map(\.id)), activeMeshGenerations: nil)
        f.prune()
        XCTAssertEqual(f.cache.preparationStateCounts.pins, 0)
        XCTAssertEqual(f.cache.meshBufferMemoryByteCount, 0)
        XCTAssertFalse(f.request.textures.contains(where: f.cache.hasCachedTexture))
    }

    func testCancelledQueuedRequestWithdrawsTokensAndReleasesUnstartedWork() async throws {
        let f = try Fixture()
        var ticket: ResourcePreparationTicket? = f.preparer.prepare(f.request, priority: .normal)
        ticket?.cancel()
        ticket = nil
        let counts = f.cache.preparationStateCounts
        XCTAssertEqual([counts.pins, counts.pendingTextures, counts.pendingMeshes], [0, 0, 0])
        f.executor.runAll()
        await f.preparer.waitUntilIdle()
        XCTAssertEqual(f.probe.stagedBytes, 0)
        try await f.probe.checkReleased()
    }

    func testLateCancelAndCacheHitReleaseOnlyTheirOwnPin() async throws {
        let f = try Fixture()
        var first: ResourcePreparationTicket? = f.preparer.prepare(f.request, priority: .normal)
        f.executor.runAll()
        try await first?.value
        await f.preparer.waitUntilIdle()
        try await f.probe.checkReleased(keepingTicket: true)
        var hit: ResourcePreparationTicket? = f.preparer.prepare(f.request, priority: .normal)
        XCTAssertEqual(hit?.state, .prepared)
        XCTAssertEqual(f.probe.stagedBytes, 0)
        try await f.probe.checkReleased(keepingTicket: true)
        first?.cancel()
        first = nil
        f.prune()
        XCTAssertEqual(f.cache.preparationStateCounts.pins, 1)
        XCTAssertTrue(f.request.textures.allSatisfy(f.cache.hasCachedTexture))
        XCTAssertEqual(f.cache.meshBufferCacheCount, f.request.meshes.count)
        _ = f.cache.consumePreparationPruneRequest()
        hit?.cancel()
        hit?.cancel()
        XCTAssertEqual(hit?.state, .prepared)
        hit = nil
        try await f.probe.checkReleased()
        XCTAssertTrue(f.cache.consumePreparationPruneRequest())
        f.prune()
        XCTAssertEqual(f.cache.preparationStateCounts.pins, 0)
        XCTAssertEqual(f.cache.meshBufferMemoryByteCount, 0)
        XCTAssertFalse(f.request.textures.contains(where: f.cache.hasCachedTexture))
    }

    func testPartialFailureReleasesStagingAndSupportsLateCancellation() async throws {
        let f = try Fixture()
        var request = f.request
        request.textures.append(TextureReference(url: URL(fileURLWithPath: "/nonexistent/atomic-lifetime.png")))
        var ticket: ResourcePreparationTicket? = f.preparer.prepare(request, priority: .normal)
        f.executor.runAll()
        await f.preparer.waitUntilIdle()
        XCTAssertEqual(ticket?.state, .failed)
        XCTAssertGreaterThan(f.probe.stagedBytes, 0)
        try await f.probe.checkReleased(keepingTicket: true)
        ticket?.cancel()
        ticket = nil
        try await f.probe.checkReleased()
        XCTAssertEqual(f.cache.preparationStateCounts.pins, 0)
    }

    func testCancelledUploadReleasesStagingAndCannotPublish() async throws {
        let f = try Fixture()
        let gate = try XCTUnwrap(MTLCreateSystemDefaultDevice()?.makeSharedEvent())
        f.preparer.setUploadGate(gate, value: 1)
        var ticket: ResourcePreparationTicket? = f.preparer.prepare(f.request, priority: .normal)
        f.executor.runAll()
        ticket?.cancel()
        ticket = nil
        gate.signaledValue = 1
        await f.preparer.waitUntilIdle()
        XCTAssertGreaterThan(f.probe.stagedBytes, 0)
        try await f.probe.checkReleased()
        XCTAssertEqual(f.cache.meshBufferCacheCount, 0)
        XCTAssertFalse(f.request.textures.contains(where: f.cache.hasCachedTexture))
    }

    func testInternalDeferredRequestReleasesItsTicketAndStaging() async throws {
        let f = try Fixture()
        f.cache.unpreparedResourcePolicy = .deferWithPlaceholder
        let mesh = try XCTUnwrap(f.request.meshes.first)
        let key = RenderMeshResourceKey(meshID: mesh.id, contentVersion: mesh.contentVersion)
        XCTAssertTrue(f.cache.defersUnpreparedMesh(mesh, key: key, material: nil))
        XCTAssertEqual(f.executor.runAll(), 1)
        await f.preparer.waitUntilIdle()
        XCTAssertGreaterThan(f.probe.stagedBytes, 0)
        try await f.probe.checkReleased()
        XCTAssertEqual(f.cache.preparationStateCounts.pins, 0)
        XCTAssertEqual(f.cache.meshBufferCacheCount, 1)
        f.prune()
        XCTAssertEqual(f.cache.meshBufferMemoryByteCount, 0)
    }
}
