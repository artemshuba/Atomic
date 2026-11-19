import AtomicStreamGrid
import Metal
import XCTest
@testable import AtomicBase

/// Off-frame resource preparation:
/// `prepareResources(for:priority:)` tickets, ABA-safe publication on GPU completion, preparation pins,
/// and `unpreparedResourcePolicy`. Uses the reduced `streamGrid`, whose textures are real PNG files.
/// Decode runs on a manual executor, so every scenario is deterministic.
@MainActor
final class OffFrameResourcePreparationTests: XCTestCase {
    private static let imageSize = CGSize(width: 96, height: 96)

    // MARK: Helpers

    private func makeRenderer(_ executor: ManualResourcePreparationExecutor? = nil) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        if let executor { renderer.setResourcePreparationExecutor(executor) }
        return renderer
    }

    /// Cells of a 3×3 block around `center`, camera straight above with the block in view.
    private func block(around center: StreamGridCellID, in grid: StreamGrid) -> [StreamGridCell] {
        let cells = (-1...1).flatMap { dz in
            (-1...1).map { dx in grid.cell(StreamGridCellID(column: center.column + dx, row: center.row + dz)) }
        }
        let middle = grid.cell(center).center
        grid.camera.position = middle + Vector3(0, 140, 0)
        grid.camera.lookAt(target: middle, up: Vector3(0, 0, -1))
        return cells
    }

    private func render(_ grid: StreamGrid, with renderer: MetalRenderer) async throws -> (RenderedImage, RendererStats) {
        let rendered = await renderer.renderImage(scene: grid.scene, camera: grid.camera,
                                                  size: Self.imageSize, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        return (image, renderer.lastOffscreenRasterStats)
    }

    private func request(for cells: [StreamGridCell]) -> ResourcePreparationRequest {
        var request = ResourcePreparationRequest()
        for cell in cells { request.add(subtree: cell.root) }
        return request
    }

    private func assertPixelEqual(_ actual: RenderedImage, _ expected: RenderedImage, _ message: String,
                                  file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.width, expected.width, message, file: file, line: line)
        XCTAssertEqual(actual.height, expected.height, message, file: file, line: line)
        let differing = zip(actual.rgba8Pixels, expected.rgba8Pixels).enumerated().filter { $0.element.0 != $0.element.1 }
        if let first = differing.first {
            let pixel = first.offset / 4
            XCTFail("\(message): \(differing.count) bytes differ, first at pixel (\(pixel % actual.width), "
                    + "\(pixel / actual.width)) \(first.element.0) vs \(first.element.1)", file: file, line: line)
        }
    }

    /// Runs every queued decode item, then waits for every committed upload to complete.
    private func drain(_ executor: ManualResourcePreparationExecutor, _ renderer: MetalRenderer) async {
        while executor.runAll() > 0 {}
        await renderer.waitForResourcePreparationIdle()
    }

    // MARK: Pure

    func testRequestFromSubtreeNamesExactlyWhatTheFrameBinds() throws {
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 2, row: 3))
        let request = ResourcePreparationRequest(subtree: cell.root)
        XCTAssertEqual(request.textures.count, StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(Set(request.textures), Set(cell.textures))
        XCTAssertEqual(request.meshes.count, grid.configuration.meshesPerCell)
        XCTAssertEqual(request.meshes.first?.id, cell.meshes.first?.id, "depth-first in child order: ground first")
        XCTAssertEqual(Set(request.meshes.map(\.id)), Set(cell.meshes.map(\.id)))
        XCTAssertFalse(request.isEmpty)
        XCTAssertTrue(ResourcePreparationRequest().isEmpty)
    }

    func testPendingPublicationRegistryLetsOnlyTheNewestTokenPublish() {
        var registry = PendingPublicationRegistry<String>()
        let older = registry.begin("k")
        let newer = registry.begin("k")
        XCTAssertFalse(registry.isCurrent("k", token: older), "a newer request supersedes the older one")
        XCTAssertTrue(registry.isCurrent("k", token: newer))
        registry.end("k", token: older)
        XCTAssertTrue(registry.isCurrent("k", token: newer), "ending a stale token keeps the newer one")
        registry.withdraw("k", token: newer)
        XCTAssertFalse(registry.isPending("k"))
        let cleared = registry.begin("k")
        registry.removeAll()
        XCTAssertFalse(registry.isCurrent("k", token: cleared), "clearing the cache supersedes everything")
        XCTAssertEqual(registry.count, 0)
    }

    func testManualExecutorRunsHigherPriorityFirstAndFIFOWithinAPriority() {
        let executor = ManualResourcePreparationExecutor()
        let order = OrderRecorder()
        executor.enqueue(priority: .low) { order.append("low") }
        executor.enqueue(priority: .normal) { order.append("normal-1") }
        executor.enqueue(priority: .high) { order.append("high") }
        executor.enqueue(priority: .normal) { order.append("normal-2") }
        XCTAssertEqual(executor.pendingCount, 4)
        XCTAssertEqual(executor.runAll(), 4)
        XCTAssertEqual(order.values, ["high", "normal-1", "normal-2", "low"])
        XCTAssertFalse(executor.runNext())
    }

    func testBoundedExecutorNeverExceedsItsConcurrency() async {
        let executor = BoundedResourcePreparationExecutor(maxConcurrentJobs: 2)
        let gauge = ConcurrencyGauge()
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            let remaining = Countdown(16) { done.resume() }
            for _ in 0..<16 {
                executor.enqueue(priority: .normal) {
                    gauge.enter()
                    Thread.sleep(forTimeInterval: 0.005)
                    gauge.leave()
                    remaining.tick()
                }
            }
        }
        XCTAssertEqual(gauge.peak, 2)
    }

    func testTicketCancelResumesWaitersAndIgnoresALateFinish() async {
        let ticket = ResourcePreparationTicket(priority: .normal)
        let cancelledHandler = expectation(description: "cancellation handler")
        ticket.setCancellationHandler { cancelledHandler.fulfill() }
        let waiter = Task { try await ticket.value }
        await Task.yield()
        ticket.cancel()
        ticket.finish(.success(()))
        XCTAssertEqual(ticket.state, .cancelled, "a finish after cancel does not resurrect the ticket")
        do {
            try await waiter.value
            XCTFail("a cancelled ticket must throw")
        } catch {
            XCTAssertTrue(error is CancellationError)
        }
        await fulfillment(of: [cancelledHandler], timeout: 1)
        let prepared = ResourcePreparationTicket.alreadyPrepared(priority: .high)
        XCTAssertEqual(prepared.state, .prepared)
        try? await prepared.value
    }

    // MARK: Prepare, publish, hand off

    func testPreparedCellAttachesWithoutFramePathWorkAndSurvivesPrunesUntilAttached() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        _ = block(around: cell.id, in: grid)
        let (_, empty) = try await render(grid, with: renderer)
        let baseline = renderer.resourceCacheEntryCounts

        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(subtree: cell.root), priority: .normal)
        XCTAssertEqual(ticket.state, .preparing)
        XCTAssertEqual(executor.pendingCount, StreamGridConfiguration.texturesPerCell + 1,
                       "one decode item per texture plus one staging item for the cell's meshes")
        XCTAssertFalse(renderer.isTextureResident(cell.textures[0]), "nothing publishes before the GPU copy completes")
        await drain(executor, renderer)
        try await ticket.value
        XCTAssertEqual(ticket.state, .prepared)
        XCTAssertTrue(cell.textures.allSatisfy { renderer.isTextureResident($0) })

        // A frame that does not reference the cell yet prunes (its scene is unchanged, but preparation
        // published) and must keep the pinned resources.
        let (_, unattached) = try await render(grid, with: renderer)
        XCTAssertEqual(unattached.preparedTexturePublicationCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(unattached.preparedMeshPublicationCount, grid.configuration.meshesPerCell)
        XCTAssertGreaterThanOrEqual(unattached.preparedUploadByteCount,
                                    cell.meshByteCount + StreamGridConfiguration.texturesPerCell * 64 * 64 * 4)
        XCTAssertEqual(unattached.framePathUploadByteCount, 0)
        XCTAssertTrue(cell.textures.allSatisfy { renderer.isTextureResident($0) }, "the pin survives the prune")
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, baseline.textures + StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations,
                       baseline.meshGenerations + grid.configuration.meshesPerCell)

        grid.world.addChild(cell.root)
        let (_, attached) = try await render(grid, with: renderer)
        XCTAssertEqual(attached.synchronousTextureLoadCount, 0, "prepared textures do not load in the frame")
        XCTAssertEqual(attached.framePathUploadByteCount, 0, "prepared meshes do not upload in the frame")
        XCTAssertEqual(attached.meshUploadCount, 0)
        XCTAssertEqual(attached.preparedTexturePublicationCount, 0, "publications are counted once")
        XCTAssertEqual(renderer.resourcePreparationDiagnostics.pins, 0, "the attach frame hands the pin to the scene")

        // Owned by the scene now: detaching releases everything back to the empty-world baseline,
        // and cancelling the finished ticket afterwards changes nothing.
        cell.root.removeFromParent()
        ticket.cancel()
        let (_, detached) = try await render(grid, with: renderer)
        XCTAssertEqual(detached.textureResourceMemoryByteCount, empty.textureResourceMemoryByteCount)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, baseline.textures)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, baseline.meshGenerations)
        XCTAssertEqual(ticket.state, .prepared, "cancel after finish keeps the outcome")
    }

    func testReturningCellIsPreparedAgainAndCountedAsARedecodeOffTheFramePath() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        _ = block(around: cell.id, in: grid)
        grid.world.addChild(cell.root)
        _ = try await render(grid, with: renderer)   // synchronous first load (default policy)
        cell.root.removeFromParent()
        _ = try await render(grid, with: renderer)   // released

        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(subtree: cell.root), priority: .high)
        await drain(executor, renderer)
        try await ticket.value
        grid.world.addChild(cell.root)
        let (_, returned) = try await render(grid, with: renderer)
        XCTAssertEqual(returned.synchronousTextureLoadCount, 0)
        XCTAssertEqual(returned.framePathUploadByteCount, 0)
        XCTAssertEqual(returned.textureRedecodeCount, StreamGridConfiguration.texturesPerCell,
                       "moving the decode off the frame does not hide the re-decode")
        XCTAssertEqual(returned.meshBufferReuploadCount, grid.configuration.meshesPerCell)
    }

    // MARK: Pixel parity

    func testSettledFramesArePixelEqualToSynchronouslyLoadedCells() async throws {
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cells = block(around: StreamGridCellID(column: 3, row: 4), in: grid)

        // Reference: today's path, every resource loaded synchronously by the frame.
        let synchronous = try makeRenderer()
        defer { synchronous.teardown() }
        for cell in cells { grid.world.addChild(cell.root) }
        let (reference, referenceStats) = try await render(grid, with: synchronous)
        XCTAssertEqual(referenceStats.synchronousTextureLoadCount, cells.count * StreamGridConfiguration.texturesPerCell)
        for cell in cells { cell.root.removeFromParent() }

        // Prepare-then-attach.
        let executor = ManualResourcePreparationExecutor()
        let prepared = try makeRenderer(executor)
        defer { prepared.teardown() }
        let ticket = prepared.prepareResources(for: request(for: cells), priority: .normal)
        await drain(executor, prepared)
        try await ticket.value
        for cell in cells { grid.world.addChild(cell.root) }
        let (preparedImage, preparedStats) = try await render(grid, with: prepared)
        XCTAssertEqual(preparedStats.synchronousTextureLoadCount, 0)
        XCTAssertEqual(preparedStats.framePathUploadByteCount, 0)
        assertPixelEqual(preparedImage, reference, "prepare-then-attach")

        // Deferred: attach unprepared; frames draw without the unprepared content until it settles.
        let deferredExecutor = ManualResourcePreparationExecutor()
        let deferred = try makeRenderer(deferredExecutor)
        defer { deferred.teardown() }
        deferred.unpreparedResourcePolicy = .deferWithPlaceholder
        let (_, first) = try await render(grid, with: deferred)
        XCTAssertEqual(first.synchronousTextureLoadCount, 0, "deferred resources never load in the frame")
        XCTAssertEqual(first.framePathUploadByteCount, 0)
        XCTAssertEqual(first.meshUploadCount, 0)
        XCTAssertEqual(first.deferredMeshCount, cells.count * grid.configuration.meshesPerCell,
                       "every unprepared mesh is skipped and requested once")
        var settled: (RenderedImage, RendererStats)?
        for _ in 0..<4 {
            await drain(deferredExecutor, deferred)
            let frame = try await render(grid, with: deferred)
            XCTAssertEqual(frame.1.synchronousTextureLoadCount, 0)
            XCTAssertEqual(frame.1.framePathUploadByteCount, 0)
            if frame.1.deferredMeshCount == 0, frame.1.deferredTextureCount == 0 { settled = frame; break }
        }
        let (deferredImage, deferredStats) = try XCTUnwrap(settled, "the deferred frames settle")
        XCTAssertEqual(deferredStats.deferredTextureCount, 0)
        assertPixelEqual(deferredImage, reference, "deferWithPlaceholder, settled")
    }

    func testDeferredPolicyBindsThePlaceholderForAnUnpreparedTextureOfAResidentMesh() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        renderer.unpreparedResourcePolicy = .deferWithPlaceholder
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        _ = block(around: cell.id, in: grid)
        // Only the meshes are prepared: the frame reaches the material's textures unprepared.
        let meshes = renderer.prepareResources(for: ResourcePreparationRequest(meshes: cell.meshes), priority: .normal)
        await drain(executor, renderer)
        try await meshes.value
        grid.world.addChild(cell.root)

        let (_, first) = try await render(grid, with: renderer)
        XCTAssertEqual(first.deferredMeshCount, 0, "the meshes are resident and draw")
        XCTAssertGreaterThanOrEqual(first.deferredTextureCount, StreamGridConfiguration.texturesPerCell,
                                    "their unprepared textures bind the placeholder")
        XCTAssertEqual(first.synchronousTextureLoadCount, 0, "and are not loaded in the frame")
        XCTAssertEqual(first.framePathUploadByteCount, 0)
        XCTAssertEqual(executor.pendingCount, StreamGridConfiguration.texturesPerCell, "one deferred request per texture")

        await drain(executor, renderer)
        let (_, settled) = try await render(grid, with: renderer)
        XCTAssertEqual(settled.deferredTextureCount, 0)
        XCTAssertEqual(settled.preparedTexturePublicationCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertTrue(cell.textures.allSatisfy { renderer.isTextureResident($0) })
        meshes.cancel()
    }

    // MARK: ABA safety

    func testCancelledTicketWhoseUploadCompletesLaterNeverPublishes() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        _ = block(around: cell.id, in: grid)
        _ = try await render(grid, with: renderer)
        let baseline = renderer.resourceCacheEntryCounts
        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        renderer.setResourcePreparationUploadGate(gate, value: 1)

        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(subtree: cell.root), priority: .normal)
        XCTAssertEqual(executor.runAll(), StreamGridConfiguration.texturesPerCell + 1)
        XCTAssertEqual(renderer.resourcePreparationDiagnostics.liveJobs, 1, "the upload is committed and held on the GPU")
        ticket.cancel()
        gate.signaledValue = 1
        await ticket.waitUntilWorkSettled()

        XCTAssertEqual(ticket.state, .cancelled)
        XCTAssertFalse(cell.textures.contains { renderer.isTextureResident($0) },
                       "the completed upload of a cancelled ticket is rejected, not published")
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, baseline.textures)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, baseline.meshGenerations)
        let (_, next) = try await render(grid, with: renderer)
        XCTAssertEqual(next.preparedPublicationRejectedCount,
                       StreamGridConfiguration.texturesPerCell + grid.configuration.meshesPerCell)
        XCTAssertEqual(next.preparedTexturePublicationCount, 0)
        let diagnostics = renderer.resourcePreparationDiagnostics
        XCTAssertEqual([diagnostics.pins, diagnostics.pendingTextures, diagnostics.pendingMeshes, diagnostics.liveJobs],
                       [0, 0, 0, 0])
        do {
            try await ticket.value
            XCTFail("a cancelled ticket throws")
        } catch {
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testSupersededRequestDoesNotPublishOverTheNewerOne() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        _ = block(around: cell.id, in: grid)
        _ = try await render(grid, with: renderer)
        let baseline = renderer.resourceCacheEntryCounts
        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        renderer.setResourcePreparationUploadGate(gate, value: 1)

        let older = renderer.prepareResources(for: ResourcePreparationRequest(subtree: cell.root), priority: .normal)
        executor.runAll()
        let newer = renderer.prepareResources(for: ResourcePreparationRequest(subtree: cell.root), priority: .normal)
        executor.runAll()
        XCTAssertEqual(renderer.resourcePreparationDiagnostics.liveJobs, 2)
        gate.signaledValue = 1
        await drain(executor, renderer)
        try await older.value
        try await newer.value

        let (_, next) = try await render(grid, with: renderer)
        let perCell = StreamGridConfiguration.texturesPerCell + grid.configuration.meshesPerCell
        XCTAssertEqual(next.preparedPublicationRejectedCount, perCell, "the older request's results are rejected")
        XCTAssertEqual(next.preparedTexturePublicationCount, StreamGridConfiguration.texturesPerCell,
                       "only the newest request publishes")
        XCTAssertEqual(next.preparedMeshPublicationCount, grid.configuration.meshesPerCell)

        older.cancel()
        _ = try await render(grid, with: renderer)
        XCTAssertTrue(cell.textures.allSatisfy { renderer.isTextureResident($0) }, "the newer ticket still pins them")
        newer.cancel()
        _ = try await render(grid, with: renderer)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, baseline.textures)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, baseline.meshGenerations)
    }

    func testClearResourceCacheSupersedesAnInFlightTicket() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        renderer.setResourcePreparationUploadGate(gate, value: 1)

        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(subtree: cell.root), priority: .normal)
        executor.runAll()
        renderer.clearResourceCache()
        gate.signaledValue = 1
        do {
            try await ticket.value
            XCTFail("a ticket in flight across clearResourceCache() is superseded")
        } catch {
            XCTAssertEqual(error as? ResourcePreparationError, .superseded)
        }
        XCTAssertFalse(cell.textures.contains { renderer.isTextureResident($0) }, "a late result cannot refill the cache")
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, 0)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, 0)
    }

    func testMissingTextureFailsTheTicketAndPublishesTheRest() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        let missing = TextureReference(url: URL(fileURLWithPath: "/nonexistent/atomic-missing.png"))
        let ticket = renderer.prepareResources(
            for: ResourcePreparationRequest(textures: cell.textures + [missing], meshes: cell.meshes), priority: .normal)
        await drain(executor, renderer)
        do {
            try await ticket.value
            XCTFail("a missing file fails the ticket")
        } catch {
            XCTAssertEqual(error as? ResourcePreparationError, .failed(textures: [missing], meshCount: 0))
        }
        XCTAssertEqual(ticket.state, .failed)
        XCTAssertTrue(cell.textures.allSatisfy { renderer.isTextureResident($0) }, "the other resources publish")
        XCTAssertFalse(renderer.isTextureResident(missing))
        ticket.cancel()
    }

    /// A generated asset's channel swizzle is part of the texture, not its texels: the off-frame copy
    /// into private storage must carry it, or it samples unlike the same asset loaded in the frame.
    func testPreparedGeneratedTextureKeepsItsChannelSwizzle() async throws {
        let executor = ManualResourcePreparationExecutor()
        let renderer = try makeRenderer(executor)
        defer { renderer.teardown() }
        let swizzle = TextureChannelSwizzle(red: .green, green: .red, blue: .zero, alpha: .one)
        let asset = TextureAsset(width: 4, height: 4, pixelFormat: .rgba8Unorm,
                                 bytes: Array(repeating: [40, 200, 90, 255], count: 16).flatMap { $0 },
                                 channelSwizzle: swizzle)
        let reference = TextureReference.generated(asset, colorEncoding: .linear)

        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(textures: [reference], meshes: []),
                                               priority: .normal)
        await drain(executor, renderer)
        try await ticket.value
        let prepared = try XCTUnwrap(renderer.residentTexture(reference))
        let expected = TextureLoader.metalSwizzle(swizzle)
        XCTAssertEqual(prepared.storageMode, .private)
        XCTAssertEqual(prepared.swizzle.red, expected.red)
        XCTAssertEqual(prepared.swizzle.green, expected.green)
        XCTAssertEqual(prepared.swizzle.blue, expected.blue)
        XCTAssertEqual(prepared.swizzle.alpha, expected.alpha)
        XCTAssertEqual(prepared.swizzle.red, .green, "red reads the source's green channel")
        ticket.cancel()
    }
}

// MARK: - Small concurrency helpers

private final class OrderRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func append(_ value: String) { lock.lock(); storage.append(value); lock.unlock() }
    var values: [String] { lock.lock(); defer { lock.unlock() }; return storage }
}

private final class ConcurrencyGauge: @unchecked Sendable {
    private let lock = NSLock()
    private var current = 0
    private(set) var peak = 0
    func enter() { lock.lock(); current += 1; peak = max(peak, current); lock.unlock() }
    func leave() { lock.lock(); current -= 1; lock.unlock() }
}

private final class Countdown: @unchecked Sendable {
    private let lock = NSLock()
    private var remaining: Int
    private let onZero: @Sendable () -> Void
    init(_ count: Int, onZero: @escaping @Sendable () -> Void) {
        remaining = count
        self.onZero = onZero
    }
    func tick() {
        lock.lock()
        remaining -= 1
        let fire = remaining == 0
        lock.unlock()
        if fire { onZero() }
    }
}
