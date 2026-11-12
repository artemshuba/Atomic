import AppKit
import AtomicStreamGrid
import MetalKit
import XCTest
@testable import AtomicBase

/// Off-frame preparation measured with the world-streaming referee:
/// the prepared driver walks `StressSceneFactory.streamGrid` along the same camera path as
/// `StreamGridNaiveDriverTests`, through the **live** frame path, but prepares every cell off the frame
/// with `prepareResources(for:priority:)` and attaches it only when its ticket is prepared.
///
/// Compared with the naive driver, per frame: 0 synchronous texture loads, 0 frame-path upload bytes, 0 mesh uploads.
/// Unchanged: one full index rebuild per structural tick and a re-decode for every
/// returning cell, now counted off the frame path.
///
/// Decode runs on a manual executor drained each tick, so every wanted cell attaches on the tick it
/// becomes wanted, exactly like the naive driver, and the counters are comparable tick for tick.
/// Under `ATOMIC_PERF_REPORT=1` the full grid runs at 1440p on the production (bounded, background)
/// executor and prints the per-leg table; record timing only from a Release build.
@MainActor
final class StreamGridPreparedDriverTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    private var perfReportEnabled: Bool {
        ProcessInfo.processInfo.environment["ATOMIC_PERF_REPORT"] == "1"
    }

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    private func makeHostedView(size: CGSize) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(origin: .zero, size: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = size
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private struct LiveHarness {
        let grid: StreamGrid
        let renderer: MetalRenderer
        let view: MTKView
        let driver: DrawDriver
    }

    private func makeHarness(scale: StressSceneFactory.Scale, size: CGSize) throws -> LiveHarness {
        let grid = try StressSceneFactory.streamGrid(scale: scale)
        let view = try makeHostedView(size: size)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        grid.camera.getComponent(CameraComponent.self)?.setAspect(
            width: Float(view.drawableSize.width), height: Float(view.drawableSize.height))
        let driver = DrawDriver()
        view.delegate = driver
        return LiveHarness(grid: grid, renderer: renderer, view: view, driver: driver)
    }

    /// Renders exactly one real frame (completion awaited) and returns its published stats.
    private func renderFrame(_ harness: LiveHarness) async -> RendererStats {
        let frameDone = expectation(description: "frame completion")
        harness.driver.onDraw = { [weak renderer = harness.renderer, scene = harness.grid.scene] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
        }
        harness.view.draw()
        await fulfillment(of: [frameDone], timeout: 120)
        return harness.renderer.stats
    }

    /// Drains the manual executor and every committed upload, then awaits the driver's open tickets.
    private func settlePreparation(_ streaming: PreparedStreamingDriver, executor: ManualResourcePreparationExecutor?,
                                   renderer: MetalRenderer) async {
        if let executor { while executor.runAll() > 0 {} }
        for ticket in streaming.pendingTickets { try? await ticket.value }
        await renderer.waitForResourcePreparationIdle()
    }

    // MARK: Whole path

    func testPrepareThenAttachOverTheWholePathDoesNoFramePathLoadsOrUploads() async throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let harness = try makeHarness(scale: scale, size: perfReportEnabled ? CGSize(width: 2560, height: 1440)
                                                                            : CGSize(width: 320, height: 180))
        let renderer = harness.renderer, grid = harness.grid
        defer { renderer.teardown() }
        let executor: ManualResourcePreparationExecutor? = perfReportEnabled ? nil : ManualResourcePreparationExecutor()
        if let executor { renderer.setResourcePreparationExecutor(executor) }
        let configuration = grid.configuration
        let path = StreamGridCameraPath(configuration: configuration)
        let streaming = PreparedStreamingDriver(grid: grid, renderer: renderer)

        for _ in 0..<3 { _ = await renderFrame(harness) }
        let empty = await renderFrame(harness)
        XCTAssertEqual(empty.frameStatus, .rendered)
        let emptyEntries = renderer.resourceCacheEntryCounts

        var record = StreamingRunRecord()
        var preparedTextures = 0, preparedMeshes = 0, preparedBytes = 0
        let preparationClock = ContinuousClock()
        var preparationWait = Duration.zero
        for tick in 0..<path.tickCount {
            let sample = path.sample(at: tick)
            path.apply(sample, to: grid.camera)
            var combined = streaming.update(cameraPosition: sample.focus)
            let waitStart = preparationClock.now
            await settlePreparation(streaming, executor: executor, renderer: renderer)
            preparationWait += preparationClock.now - waitStart
            combined.merge(streaming.attachReadyCells())
            let stats = await renderFrame(harness)
            record[sample.leg].record(combined.structural)
            record[sample.leg].record(stats)
            preparedTextures += stats.preparedTexturePublicationCount
            preparedMeshes += stats.preparedMeshPublicationCount
            preparedBytes += stats.preparedUploadByteCount

            let context = "tick \(tick) (\(sample.leg.rawValue)): +\(combined.attached.count) −\(combined.detached.count)"
            XCTAssertEqual(stats.frameStatus, .rendered, context)
            XCTAssertTrue(combined.preparationFailed.isEmpty, context)
            XCTAssertEqual(combined.attached, combined.preparationStarted,
                           "every wanted cell is prepared and attached within its tick — \(context)")
            // First use no longer happens in the frame path.
            XCTAssertEqual(stats.synchronousTextureLoadCount, 0, context)
            XCTAssertEqual(stats.synchronousTextureLoadMilliseconds, 0, context)
            XCTAssertEqual(stats.framePathUploadByteCount, 0, context)
            XCTAssertEqual(stats.meshUploadCount, 0, context)
            // The work moved off the frame: published since the previous frame, attributed to this one.
            XCTAssertEqual(stats.preparedTexturePublicationCount,
                           StreamGridConfiguration.texturesPerCell * combined.attached.count, context)
            XCTAssertEqual(stats.preparedMeshPublicationCount, configuration.meshesPerCell * combined.attached.count, context)
            XCTAssertEqual(stats.preparedPublicationRejectedCount, 0, context)
            // Unchanged by off-frame preparation.
            XCTAssertEqual(stats.indexRebuildCount, combined.isStructuralChange ? 1 : 0, context)
            XCTAssertEqual(stats.textureRedecodeCount,
                           StreamGridConfiguration.texturesPerCell * combined.reattached.count, context)
            XCTAssertEqual(stats.meshBufferReuploadCount, configuration.meshesPerCell * combined.reattached.count, context)
            XCTAssertEqual(renderer.resourcePreparationDiagnostics.pins, 0, "attach frames hand every pin over — \(context)")
        }

        let back = record[.teleportBack]
        XCTAssertGreaterThan(record[.returnRun].reattachedCells, 0)
        XCTAssertEqual(back.attachedCells, back.reattachedCells)
        XCTAssertEqual(record.total.synchronousTextureLoads, 0)
        XCTAssertEqual(record.total.framePathUploadBytes, 0)
        XCTAssertEqual(record.total.indexRebuilds, record.total.structuralTicks)

        streaming.reset()
        let drained = await renderFrame(harness)
        XCTAssertEqual(drained.textureResourceMemoryByteCount, empty.textureResourceMemoryByteCount)
        XCTAssertEqual(drained.meshBufferMemoryByteCount, empty.meshBufferMemoryByteCount)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, emptyEntries.textures)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, emptyEntries.meshGenerations)

        let header = "streamGrid prepared driver (\(configuration.columns)x\(configuration.rows) cells, "
            + "\(configuration.textureSize)² textures, load radius \(Int(configuration.loadRadius)) m, "
            + "\(Int(harness.view.drawableSize.width))x\(Int(harness.view.drawableSize.height)), "
            + (executor == nil ? "background executor" : "manual executor") + ")"
        let off = String(format: "off-frame: %d textures + %d meshes published, %.2f MiB, main-actor wait for preparation %.1f ms",
                         preparedTextures, preparedMeshes, Double(preparedBytes) / 1_048_576,
                         preparationWait / .milliseconds(1))
        print("[STREAMING-PREPARED] \(header)\n\(record.report)\n\(off)")
    }

    // MARK: Teleport / cancel storm

    func testTeleportCancelStormLeavesNoStalePublicationAndCacheCountsReturnToBaseline() async throws {
        let harness = try makeHarness(scale: .ci, size: CGSize(width: 160, height: 90))
        let renderer = harness.renderer, grid = harness.grid
        defer { renderer.teardown() }
        let executor = ManualResourcePreparationExecutor()
        renderer.setResourcePreparationExecutor(executor)
        let streaming = PreparedStreamingDriver(grid: grid, renderer: renderer)
        let configuration = grid.configuration
        let path = StreamGridCameraPath(configuration: configuration)
        path.apply(path.sample(at: 0), to: grid.camera)

        for _ in 0..<2 { _ = await renderFrame(harness) }
        let baseline = await renderFrame(harness)
        let baselineEntries = renderer.resourceCacheEntryCounts

        // Four far-apart focus points; every teleport cancels the previous ring at whatever stage its
        // preparation reached: still queued, decoded but not uploaded, or uploaded and published.
        let size = configuration.cellSize
        let corners = [Vector3(1, 0, 1), Vector3(Float(configuration.columns) - 1, 0, Float(configuration.rows) - 1),
                       Vector3(Float(configuration.columns) - 1, 0, 1), Vector3(1, 0, Float(configuration.rows) - 1)]
            .map { $0 * size }
        var cancelled = 0, attached = 0, rejected = 0
        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        var gateValue: UInt64 = 0
        var held: [(cell: StreamGridCell, ticket: ResourcePreparationTicket)] = []
        for step in 0..<24 {
            let update = streaming.update(cameraPosition: corners[step % corners.count])
            cancelled += update.preparationCancelled.count
            attached += update.attached.count
            if step % 4 == 1 {
                // The previous step's ring was uploaded but held on the GPU; this teleport cancelled
                // it. Releasing the uploads now must not publish any of them.
                gate.signaledValue = gateValue
                renderer.setResourcePreparationUploadGate(nil)
                for entry in held {
                    await entry.ticket.waitUntilWorkSettled()
                    XCTAssertEqual(entry.ticket.state, .cancelled, "step \(step): cell \(entry.cell.id)")
                    // Checked before any frame prunes: a stale publication would be resident here.
                    XCTAssertFalse(entry.cell.textures.contains { renderer.isTextureResident($0) },
                                   "step \(step): cancelled cell \(entry.cell.id) published after its cancel")
                }
                held = []
            }
            // Advance a varying, deterministic share of the queued decode items; every third step
            // drains everything and waits for the committed uploads, so some rings finish and attach;
            // every fourth commits every upload but holds it on the GPU until the next teleport.
            // (Idle can only be awaited once the manual executor ran every queued item.)
            if step % 4 == 0 {
                gateValue += 1
                renderer.setResourcePreparationUploadGate(gate, value: gateValue)
                while executor.runAll() > 0 {}
                held = grid.cells.compactMap { cell in
                    streaming.states[cell.id] == .preparing ? streaming.ticket(for: cell.id).map { (cell, $0) } : nil
                }
                XCTAssertFalse(held.isEmpty, "step \(step): a ring is held on the GPU")
            } else if step % 3 == 2 {
                while executor.runAll() > 0 {}
                await renderer.waitForResourcePreparationIdle()
            } else {
                for _ in 0..<(step * 7 % 11) { executor.runNext() }
            }
            attached += streaming.attachReadyCells().attached.count
            let stats = await renderFrame(harness)
            rejected += stats.preparedPublicationRejectedCount
            XCTAssertEqual(stats.synchronousTextureLoadCount, 0, "step \(step): only prepared cells attach")
            XCTAssertEqual(stats.framePathUploadByteCount, 0, "step \(step)")
        }
        XCTAssertGreaterThan(cancelled, 0, "the storm cancels preparations")
        XCTAssertGreaterThan(attached, 0, "and some cells do attach between teleports")
        XCTAssertGreaterThan(rejected, 0, "uploads that completed after their cancel were rejected")

        // Finish whatever is still in flight, then require that exactly the attached cells are resident:
        // nothing a cancelled ticket loaded was published or survived the next prune.
        while executor.runAll() > 0 {}
        await renderer.waitForResourcePreparationIdle()
        let settled = await renderFrame(harness)
        rejected += settled.preparedPublicationRejectedCount
        let attachedIDs = Set(streaming.attachedCells)
        for cell in grid.cells where !attachedIDs.contains(cell.id) && streaming.states[cell.id] != .preparing {
            XCTAssertFalse(cell.textures.contains { renderer.isTextureResident($0) },
                           "cell \(cell.id) is not attached, so none of its textures may be resident")
        }
        print("[STREAMING-PREPARED] storm: \(cancelled) cancelled, \(attached) attached, \(rejected) completed uploads rejected")

        streaming.reset()
        while executor.runAll() > 0 {}
        await renderer.waitForResourcePreparationIdle()
        _ = await renderFrame(harness)
        let drained = await renderFrame(harness)
        XCTAssertEqual(drained.textureResourceMemoryByteCount, baseline.textureResourceMemoryByteCount)
        XCTAssertEqual(drained.meshBufferMemoryByteCount, baseline.meshBufferMemoryByteCount)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.textures, baselineEntries.textures)
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, baselineEntries.meshGenerations)
        let diagnostics = renderer.resourcePreparationDiagnostics
        XCTAssertEqual([diagnostics.pins, diagnostics.pendingTextures, diagnostics.pendingMeshes, diagnostics.liveJobs],
                       [0, 0, 0, 0], "no pin, pending publication or job outlives the storm")
    }
}
