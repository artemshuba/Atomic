import AppKit
import AtomicStreamGrid
import MetalKit
import XCTest
@testable import AtomicBase

/// The "before" numbers of world streaming:
/// the naive driver walks `StressSceneFactory.streamGrid` along its camera path through the
/// **live** frame path, attaching and detaching cells by distance on the main actor.
///
/// The assertions pin today's defects exactly, per frame, so each later slice proves itself by
/// flipping them:
///   - every attached cell's textures load synchronously inside the frame that first draws it
///     (off-frame preparation makes this 0);
///   - every tick that attaches or detaches a cell rebuilds the whole render index;
///   - every cell that returns after being released is decoded and uploaded again, on the return run
///     and after the teleport back.
///
/// Under `ATOMIC_PERF_REPORT=1` the full-size grid runs at 1440p and the per-leg table is printed;
/// record timing only from a Release build.
@MainActor
final class StreamGridNaiveDriverTests: XCTestCase {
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

    /// Renders exactly one real frame (completion awaited) and returns its published stats.
    private func renderFrame(renderer: MetalRenderer, scene: Scene, view: MTKView, driver: DrawDriver) -> RendererStats {
        let frameDone = expectation(description: "frame completion")
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
        }
        view.draw()
        wait(for: [frameDone], timeout: 120)
        return renderer.stats
    }

    func testNaiveDriverLoadsInTheFrameRebuildsPerAttachAndRedecodesOnReturn() throws {
        let scale: StressSceneFactory.Scale = perfReportEnabled ? .full : .ci
        let grid = try StressSceneFactory.streamGrid(scale: scale)
        let configuration = grid.configuration
        let path = StreamGridCameraPath(configuration: configuration)
        let streaming = NaiveStreamingDriver(grid: grid)

        let view = try makeHostedView(size: perfReportEnabled ? CGSize(width: 2560, height: 1440)
                                                              : CGSize(width: 320, height: 180))
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        // A bare renderer host owns the projection layout (RenderLoop would set it).
        grid.camera.getComponent(CameraComponent.self)?.setAspect(
            width: Float(view.drawableSize.width), height: Float(view.drawableSize.height))
        let driver = DrawDriver()
        view.delegate = driver
        defer { renderer.teardown() }

        // Warm pipelines, IBL and shadow targets on the empty world so cell costs stand alone.
        for _ in 0..<3 { _ = renderFrame(renderer: renderer, scene: grid.scene, view: view, driver: driver) }
        let empty = renderFrame(renderer: renderer, scene: grid.scene, view: view, driver: driver)
        XCTAssertEqual(empty.frameStatus, .rendered)
        XCTAssertEqual(empty.synchronousTextureLoadCount, 0)

        var record = StreamingRunRecord()
        for tick in 0..<path.tickCount {
            let sample = path.sample(at: tick)
            path.apply(sample, to: grid.camera)
            let update = streaming.update(cameraPosition: sample.focus)
            let stats = renderFrame(renderer: renderer, scene: grid.scene, view: view, driver: driver)
            record[sample.leg].record(update)
            record[sample.leg].record(stats)

            let context = "tick \(tick) (\(sample.leg.rawValue)): +\(update.attached.count) −\(update.detached.count)"
            XCTAssertEqual(stats.frameStatus, .rendered, context)
            // Defect 1: first use happens in the frame path. Every attached cell is in view, so its
            // textures load during this frame's encoding and its meshes upload with it.
            XCTAssertEqual(stats.synchronousTextureLoadCount,
                           StreamGridConfiguration.texturesPerCell * update.attached.count, context)
            XCTAssertEqual(stats.meshUploadCount, configuration.meshesPerCell * update.attached.count, context)
            let attachedMeshBytes = update.attached.reduce(0) { $0 + grid.cell($1).meshByteCount }
            if update.attached.isEmpty {
                XCTAssertEqual(stats.framePathUploadByteCount, 0, context)
                XCTAssertEqual(stats.synchronousTextureLoadMilliseconds, 0, context)
            } else {
                XCTAssertGreaterThan(stats.framePathUploadByteCount, attachedMeshBytes, context)
                XCTAssertGreaterThan(stats.synchronousTextureLoadMilliseconds, 0, context)
            }
            // Defect 2: a structural edit rebuilds the whole index, however small the change.
            XCTAssertEqual(stats.indexRebuildCount, update.isStructuralChange ? 1 : 0, context)
            // Defect 3: residency equals scene membership, so a returning cell is decoded again.
            XCTAssertEqual(stats.textureRedecodeCount,
                           StreamGridConfiguration.texturesPerCell * update.reattached.count, context)
            XCTAssertEqual(stats.meshBufferReuploadCount,
                           configuration.meshesPerCell * update.reattached.count, context)
        }

        // The path exercises what it promises: releases behind the outbound run, returns on the way
        // back, a ring of first loads at the far corner, and a full ring of returns after the teleport.
        let outbound = record[.outbound], returnRun = record[.returnRun]
        let away = record[.teleportAway], back = record[.teleportBack]
        XCTAssertGreaterThan(outbound.detachedCells, 0, "the outbound run releases cells behind it")
        XCTAssertEqual(outbound.reattachedCells, 0, "nothing returns on the outbound run")
        XCTAssertGreaterThan(returnRun.reattachedCells, 0, "the return run passes over released cells")
        XCTAssertEqual(returnRun.textureRedecodes, StreamGridConfiguration.texturesPerCell * returnRun.reattachedCells)
        XCTAssertEqual(away.reattachedCells, 0, "the far corner was never loaded before")
        XCTAssertGreaterThan(away.attachedCells, 0)
        XCTAssertEqual(back.attachedCells, back.reattachedCells, "every cell around the return point comes back")
        XCTAssertEqual(back.textureRedecodes, StreamGridConfiguration.texturesPerCell * back.attachedCells)
        XCTAssertEqual(record.total.indexRebuilds, record.total.structuralTicks)

        // Resident bytes follow scene membership: the empty-world baseline is back once all detach.
        streaming.reset()
        let drained = renderFrame(renderer: renderer, scene: grid.scene, view: view, driver: driver)
        XCTAssertEqual(drained.textureResourceMemoryByteCount, empty.textureResourceMemoryByteCount)
        XCTAssertEqual(drained.meshBufferMemoryByteCount, empty.meshBufferMemoryByteCount)

        let header = "streamGrid naive driver (\(configuration.columns)x\(configuration.rows) cells, "
            + "\(configuration.textureSize)² textures, load radius \(Int(configuration.loadRadius)) m, "
            + "\(Int(view.drawableSize.width))x\(Int(view.drawableSize.height)))"
        print("[STREAMING-NAIVE] \(header)\n\(record.report)")
    }
}
