import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Host control of the two realtime-raster fill-cost multipliers:
/// ``MetalRenderer/rasterSampleCount`` (MSAA) and ``MetalRenderer/rasterResolutionScale`` (render scale).
///
/// Both apply to the **live raster path only**; the offscreen still (`renderImage`) path keeps its own
/// full-resolution + supersampled config. Live-path behavior is exercised against a real (unshown)
/// `MTKView` drawable, the same shape `LiveRenderPathSmokeTests` uses, because the render-graph scene+post
/// pipeline (and its render-scale upscale) is only reachable with an attached view — not through
/// `renderImage`.
@MainActor
final class RasterSampleCountAndScaleTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    // Matches the `LiveRenderPathSmokeTests` hosted-view idiom. `async` so the override inherits the
    // class's `@MainActor` isolation and can touch the main-actor-isolated `window`.
    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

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
            renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
        }
        view.draw()
        wait(for: [frameDone], timeout: timeout)
        return renderer.stats
    }

    // MARK: - rasterSampleCount clamping (pure, no view)

    func testRasterSampleCountClampsToSupportedSet() throws {
        let renderer = try makeRenderer()
        let device = renderer.device
        // Default is the largest supported of {1, 2, 4} (4 on Apple silicon).
        let expectedDefault = [4, 2, 1].first { device.supportsTextureSampleCount($0) } ?? 1
        XCTAssertEqual(renderer.rasterSampleCount, expectedDefault)

        // Requesting an unsupported/out-of-range value clamps down to the nearest supported value.
        renderer.rasterSampleCount = 3
        XCTAssertEqual(renderer.rasterSampleCount, device.supportsTextureSampleCount(2) ? 2 : 1,
                       "3× is unsupported and must clamp down to 2× (or 1×)")
        renderer.rasterSampleCount = 8
        XCTAssertEqual(renderer.rasterSampleCount, expectedDefault, "8× must clamp down to the max supported")
        renderer.rasterSampleCount = 0
        XCTAssertEqual(renderer.rasterSampleCount, 1, "sub-1 must clamp to 1× (MSAA off)")
        renderer.rasterSampleCount = 2
        XCTAssertEqual(renderer.rasterSampleCount, device.supportsTextureSampleCount(2) ? 2 : 1)
        renderer.rasterSampleCount = 1
        XCTAssertEqual(renderer.rasterSampleCount, 1)
    }

    func testRasterResolutionScaleClampsToRange() throws {
        let renderer = try makeRenderer()
        XCTAssertEqual(renderer.rasterResolutionScale, 1, "default is full resolution")
        renderer.rasterResolutionScale = 0.25
        XCTAssertEqual(renderer.rasterResolutionScale, 0.5, accuracy: 1e-6, "below 0.5 clamps to 0.5")
        renderer.rasterResolutionScale = 2
        XCTAssertEqual(renderer.rasterResolutionScale, 1, accuracy: 1e-6, "above 1 clamps to 1")
        renderer.rasterResolutionScale = 0.75
        XCTAssertEqual(renderer.rasterResolutionScale, 0.75, accuracy: 1e-6)
    }

    // MARK: - rasterSampleCount reconfigures live and reports the active count

    func testRasterSampleCountReconfiguresLiveAndRendersValidFrame() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        let device = renderer.device
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        // Exercise every supported value in {1, 2, 4}; each must reconfigure live and render a valid
        // frame whose reported active sample count matches the (clamped) request.
        for requested in [1, 2, 4] {
            renderer.rasterSampleCount = requested
            let expected = [4, 2, 1].first { $0 <= requested && device.supportsTextureSampleCount($0) } ?? 1
            XCTAssertEqual(renderer.rasterSampleCount, expected, "clamp mismatch for \(requested)×")

            // Two frames so the reconfigure settles (view.sampleCount / rebuilt pipelines / resolved depth).
            _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "\(expected)× frame status: \(stats.frameStatus)")
            XCTAssertTrue(stats.didRenderFrame)
            XCTAssertGreaterThan(stats.drawCallCount, 0)
            XCTAssertEqual(stats.rasterSampleCount, expected, "reported active sample count for \(expected)×")
            XCTAssertEqual(view.sampleCount, expected, "attached view sample count for \(expected)×")
        }
    }

    // MARK: - rasterResolutionScale renders reduced then upscales to the full drawable

    func testRasterResolutionScaleRendersReducedAndFillsDrawable() throws {
        let drawableSide = 300
        let view = try makeHostedView(width: CGFloat(drawableSide), height: CGFloat(drawableSide))
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        // Force the HDR scene-color path so the render-scale target has somewhere to land before upscale.
        renderer.bloom.isEnabled = true
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        // Full scale: scene+post render at the full drawable size.
        renderer.rasterResolutionScale = 1
        var stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.rasterRenderWidth, drawableSide, "full scale must render at drawable width")
        XCTAssertEqual(stats.rasterRenderHeight, drawableSide, "full scale must render at drawable height")

        // Half scale: the scene+post passes render at scale × native; the upscale still writes the whole
        // full-resolution drawable (the frame renders successfully — the composite covers the drawable).
        renderer.rasterResolutionScale = 0.5
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered, "half-scale frame status: \(stats.frameStatus)")
        XCTAssertTrue(stats.didRenderFrame)
        XCTAssertGreaterThan(stats.drawCallCount, 0)
        let expectedReduced = Int((Float(drawableSide) * 0.5).rounded())
        XCTAssertEqual(stats.rasterRenderWidth, expectedReduced, "half-scale reduced render width")
        XCTAssertEqual(stats.rasterRenderHeight, expectedReduced, "half-scale reduced render height")
        XCTAssertLessThan(stats.rasterRenderWidth, drawableSide, "the scene must render below the drawable size")

        // 0.75 scale: another reduced size, still a valid frame.
        renderer.rasterResolutionScale = 0.75
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.rasterRenderWidth, Int((Float(drawableSide) * 0.75).rounded()))

        // Back to full scale on the same renderer: reduced targets released, native rendering resumes.
        renderer.rasterResolutionScale = 1
        stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertEqual(stats.rasterRenderWidth, drawableSide)
    }

    // MARK: - render scale with editor chrome active (full-res chrome over reduced scene)

    /// With render scale AND editor chrome (viewport grid + selection outlines) active, the chrome must
    /// draw at full drawable resolution over the upscaled scene. That needs a full-size chrome depth — a
    /// reduced-size depth would trip Metal's attachment-size validation. Exercises the chrome-depth
    /// pre-pass; a size mismatch would fail the frame (or Metal validation would abort).
    func testRasterResolutionScaleWithEditorChromeRendersFrame() throws {
        let view = try makeHostedView(width: 260, height: 260)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.bloom.isEnabled = true
        renderer.viewportGrid = RendererViewportGridSettings()
        let scene = makeStaticScene()
        if let mesh0 = scene.root.children.first(where: { $0.name == "Mesh0" }) {
            renderer.objectOutlines = RendererObjectOutlineSettings(targetIDs: [RendererObjectID(node: mesh0)])
        }
        let driver = DrawDriver()
        view.delegate = driver

        renderer.rasterResolutionScale = 0.5
        for frame in 0..<3 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "scale+chrome frame \(frame): \(stats.frameStatus)")
            XCTAssertEqual(stats.rasterRenderWidth, 130, "scene renders reduced")
        }

        // And with MSAA on top of scale + chrome.
        renderer.rasterSampleCount = 4
        for frame in 0..<2 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "scale+chrome+MSAA frame \(frame): \(stats.frameStatus)")
        }
    }

    /// The full-size depth under the chrome redraws the scene; a frame does it only for chrome the scene
    /// can hide, and not for chrome drawn on top.
    func testRasterResolutionScaleRedrawsTheSceneOnlyForDepthTestedChrome() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.bloom.isEnabled = true
        renderer.rasterResolutionScale = 0.5
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()
        let mesh = try XCTUnwrap(scene.root.children.first { $0.name == "Mesh0" })
        func drawCalls(_ mode: RendererObjectOcclusionMode) -> Int {
            renderer.objectOutlines = RendererObjectOutlineSettings(
                targetIDs: [RendererObjectID(node: mesh)], occlusionMode: mode)
            // The first frame with new chrome prepares its resources.
            renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            return renderFrame(renderer: renderer, scene: scene, view: view, driver: driver).drawCallCount
        }

        let onTop = drawCalls(.visibleThroughScene)
        let hidden = drawCalls(.depthTested)

        XCTAssertGreaterThan(hidden, onTop, "a depth-tested outline needs the scene's depth")
    }

    // MARK: - render scale composes with MSAA

    func testRasterResolutionScaleWithMSAARendersFrame() throws {
        let view = try makeHostedView(width: 240, height: 240)
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.bloom.isEnabled = true
        renderer.rasterSampleCount = 4
        renderer.rasterResolutionScale = 0.5
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()

        for frame in 0..<3 {
            let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
            XCTAssertEqual(stats.frameStatus, .rendered, "MSAA+scale frame \(frame): \(stats.frameStatus)")
            XCTAssertEqual(stats.rasterRenderWidth, 120)
            XCTAssertEqual(stats.rasterSampleCount, renderer.rasterSampleCount)
        }
    }

    // MARK: - Offscreen still path is unaffected by the live knobs

    func testOffscreenStillUnaffectedByLiveRasterKnobs() async throws {
        let device = MTLCreateSystemDefaultDevice()
        try XCTSkipIf(device == nil, "Metal device unavailable")
        let (scene, camera) = makeStillScene()
        let size = CGSize(width: 200, height: 150)

        // Baseline still with default live knobs.
        let baselineRenderer = try MetalRenderer()
        let __pt56 = await baselineRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let baseline = try XCTUnwrap(__pt56)

        // Same still with the live raster knobs pushed to their extremes. The still path uses its own
        // single-sample, full-resolution config, so its pixels must be byte-identical.
        let scaledRenderer = try MetalRenderer()
        scaledRenderer.rasterSampleCount = 1
        scaledRenderer.rasterResolutionScale = 0.5
        let __pt57 = await scaledRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let scaled = try XCTUnwrap(__pt57)

        XCTAssertEqual(scaled.width, baseline.width)
        XCTAssertEqual(scaled.height, baseline.height)
        XCTAssertEqual(scaled.rgba8Pixels, baseline.rgba8Pixels,
                       "offscreen still must be byte-identical regardless of live rasterSampleCount/Scale")

        // And via the configuration path (init-time knobs) too.
        let configuredRenderer = try MetalRenderer(configuration: RenderConfiguration(
            rasterSampleCount: 1, rasterResolutionScale: 0.5))
        let __pt58 = await configuredRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let configured = try XCTUnwrap(__pt58)
        XCTAssertEqual(configured.rgba8Pixels, baseline.rgba8Pixels,
                       "configuration-set knobs must not change the still path either")
    }

    // MARK: - Helpers

    // MARK: - Adaptive resolution

    /// A view whose GPU was late draws its movement smaller, and the first frame at rest in full again.
    func testAMovingViewIsDrawnSmallerAndAViewAtRestInFull() throws {
        let view = try makeHostedView()
        let renderer = try makeRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        XCTAssertFalse(renderer.adaptsRasterResolution, "off by default")
        renderer.adaptsRasterResolution = true
        renderer.resolutionMeter = RasterResolutionMeter(level: 2)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeStaticScene()
        let camera = try XCTUnwrap(scene.activeCamera)

        let first = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(first.rasterRenderWidth, 256, "a view that has not moved")

        camera.position = camera.position + Vector3(0.1, 0, 0)
        let moving = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(moving.frameStatus, .rendered)
        XCTAssertEqual(moving.rasterRenderWidth, 179)
        XCTAssertTrue(renderer.wantsContinuousRendering, "a frame in full is still to come")

        RunLoop.main.run(until: Date().addingTimeInterval(CameraMotion.restDelay * 2))
        let resting = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(resting.rasterRenderWidth, 256)
    }

    private func makeRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        return try MetalRenderer()
    }

    private func makeStillScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.06, 0.06, 0.07))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.5, 5), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addMesh(
            name: "Sphere",
            mesh: Primitives.sphere(radius: 0.5),
            material: BasicMaterial(color: Vector3(0.7, 0.5, 0.4)),
            position: Vector3(0, 0.4, 0)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
            position: Vector3(0, -0.1, 0),
            scale: Vector3(8, 0.1, 8),
            castsShadows: false
        )
        return (scene, camera)
    }
}
