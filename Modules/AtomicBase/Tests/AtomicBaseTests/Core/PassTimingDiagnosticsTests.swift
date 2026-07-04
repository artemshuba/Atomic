import AppKit
import Metal
import MetalKit
import XCTest
@testable import AtomicBase

/// Per-pass GPU timing diagnostics for realtime raster frames
/// (``RendererStats/passTimingsMilliseconds`` + the ``Renderer/collectsPassTimings`` opt-in).
///
/// The deterministic checks (shape, defaults, opt-in plumbing, byte-identity of the default-off stats)
/// run everywhere. The live-frame check that buckets populate and sum near the whole-frame GPU time is
/// **device-gated**: it needs a real Metal device with timestamp counter sampling at a stage boundary
/// (skips cleanly on CI without a GPU or on hardware that lacks counter support).
@MainActor
final class PassTimingDiagnosticsTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    // Matches the `LiveRenderPathSmokeTests` / `RasterSampleCountAndScaleTests` hosted-view idiom; the
    // main-actor-isolation warning on this nonisolated `tearDown` is a pre-existing test-target pattern
    // (the `--clean` gate builds the library only, not the tests, so it is not gated on).
    override func tearDown() {
        window?.contentView = nil
        window = nil
        super.tearDown()
    }

    // MARK: - Shape + defaults (deterministic, no GPU work required beyond a device to build)

    func testRendererPassTimingShape() {
        let bucket = RendererPassTiming(name: "forward", gpuMilliseconds: 3.5)
        XCTAssertEqual(bucket.name, "forward")
        XCTAssertEqual(bucket.gpuMilliseconds, 3.5, accuracy: 1e-9)
        XCTAssertEqual(bucket, RendererPassTiming(name: "forward", gpuMilliseconds: 3.5))
        XCTAssertNotEqual(bucket, RendererPassTiming(name: "post", gpuMilliseconds: 3.5))
    }

    func testRendererStatsDefaultsToEmptyPassTimings() {
        XCTAssertEqual(RendererStats().passTimingsMilliseconds, [])
    }

    func testRenderConfigurationDefaultsPassTimingsOff() {
        XCTAssertFalse(RenderConfiguration().collectsPassTimings)
        XCTAssertTrue(RenderConfiguration(collectsPassTimings: true).collectsPassTimings)
    }

    // MARK: - Opt-in flag plumbing

    func testCollectsPassTimingsDefaultsOffAndRoundTrips() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        XCTAssertFalse(renderer.collectsPassTimings, "default off")
        renderer.collectsPassTimings = true
        XCTAssertTrue(renderer.collectsPassTimings)
        renderer.collectsPassTimings = false
        XCTAssertFalse(renderer.collectsPassTimings)
    }

    func testConfigurationSeedsCollectsPassTimings() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer(configuration: RenderConfiguration(collectsPassTimings: true))
        XCTAssertTrue(renderer.collectsPassTimings, "init from configuration")
    }

    /// A renderer that relies on the protocol defaults (no counter-sampling path) reports collection off
    /// and empty pass timings, so hosts can read the surface uniformly across backends.
    func testProtocolDefaultCollectsPassTimingsIsNoOp() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let stub = try MinimalStubRenderer()
        XCTAssertFalse(stub.collectsPassTimings, "default protocol getter is off")
        stub.collectsPassTimings = true // no-op setter
        XCTAssertFalse(stub.collectsPassTimings)
        XCTAssertEqual(stub.stats.passTimingsMilliseconds, [], "default stats have no pass timings")
    }

    // MARK: - Default-off byte-identity of the published stats

    /// With collection off (the default), a live raster frame must publish an empty pass-timing list —
    /// byte-identical to a renderer without this feature — regardless of device counter support.
    func testDefaultOffPublishesNoPassTimings() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        // Two frames so the one-frame-late timing (if any were ever sampled) would surface.
        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.passTimingsMilliseconds, [], "collection off must publish no pass timings")
    }

    // MARK: - Device-gated: buckets populate, names match executed passes, sum ≈ whole-frame GPU time

    func testCollectedPassTimingsPopulateAndSumNearWholeFrame() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        try XCTSkipUnless(
            MetalPassTimingSampler.make(device: device) != nil,
            "device does not support GPU-timestamp counter sampling at a stage boundary")

        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        // Render several frames so the one-frame-late buckets settle and the completion handler has
        // resolved a full frame's samples.
        var stats = RendererStats()
        for _ in 0..<6 {
            stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        XCTAssertEqual(stats.frameStatus, .rendered)

        let timings = stats.passTimingsMilliseconds
        XCTAssertFalse(timings.isEmpty, "opted-in supported device must populate per-pass buckets")

        // Bucket names must be render-graph pass names — the static scene always executes shadows +
        // forward, and the frame ends on the editor-chrome pass writing the drawable.
        let names = Set(timings.map(\.name))
        XCTAssertTrue(names.contains("shadows"), "executed passes include shadows; got \(names)")
        XCTAssertTrue(names.contains("forward"), "executed passes include forward; got \(names)")
        XCTAssertTrue(names.contains("editorChrome"), "the frame ends on editorChrome; got \(names)")

        for bucket in timings {
            XCTAssertGreaterThanOrEqual(bucket.gpuMilliseconds, 0, "\(bucket.name) must be non-negative")
        }

        // The buckets abut, so their sum is the GPU span from the first pass's start to the last pass's
        // end — at most the whole-frame GPU time, and close to it (only command-buffer setup/teardown
        // outside the sampled span is excluded). Assert the sum is bounded above by the whole frame with
        // a small tolerance for timer granularity, and is a meaningful fraction of it.
        let sumMilliseconds = timings.reduce(0) { $0 + $1.gpuMilliseconds }
        let wholeFrameMilliseconds = stats.gpuFrameTimeSeconds * 1000
        XCTAssertGreaterThan(wholeFrameMilliseconds, 0, "whole-frame GPU time should be measured")
        XCTAssertLessThanOrEqual(
            sumMilliseconds, wholeFrameMilliseconds + 0.5,
            "pass-timing sum (\(sumMilliseconds) ms) must not exceed whole-frame GPU time "
                + "(\(wholeFrameMilliseconds) ms) beyond timer tolerance")
        XCTAssertGreaterThan(
            sumMilliseconds, wholeFrameMilliseconds * 0.5,
            "pass-timing sum (\(sumMilliseconds) ms) should account for most of the whole-frame GPU time "
                + "(\(wholeFrameMilliseconds) ms)")
    }

    // MARK: - Helpers

    private func makeHostedView(width: CGFloat = 256, height: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: width, height: height)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: width, height: height)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private func makeStaticScene() -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.06, 0.06, 0.07))
        ))
        _ = scene.addCamera(position: Vector3(0, 1.5, 6), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        for index in 0..<3 {
            let material = BasicMaterial(color: Vector3(0.6, 0.5, 0.4))
            material.roughness = 0.3
            scene.addMesh(
                name: "Mesh\(index)",
                mesh: index.isMultiple(of: 2) ? Primitives.sphere(radius: 0.45) : Primitives.cube(size: 0.8),
                material: material,
                position: Vector3(Float(index) * 1.2 - 1.2, 0.4, 0)
            )
        }
        return scene
    }

    @discardableResult
    private func renderFrame(
        renderer: MetalRenderer,
        scene: Scene,
        view: MTKView,
        driver: DrawDriver,
        timeout: TimeInterval = 15
    ) -> RendererStats {
        let frameDone = expectation(description: "frame completion")
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { frameDone.fulfill() }
        }
        view.draw()
        wait(for: [frameDone], timeout: timeout)
        return renderer.stats
    }
}

/// Minimal `Renderer` conformance relying on the protocol defaults (no counter-sampling path), mirroring
/// the core requirement set. Used to prove the ``Renderer/collectsPassTimings`` default is a no-op.
@MainActor
private final class MinimalStubRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    init() throws { device = try XCTUnwrap(MTLCreateSystemDefaultDevice()) }
    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func clearResourceCache() {}
    func render(scene: Scene) {}
    func render(scene: Scene, cameraOverride: Node?) {}
    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping () -> Void) { completion() }
}
