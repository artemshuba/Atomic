import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Coverage for the debug buffer visualizations (Render Lab slice 0a): the four
/// ``RendererDebugViewMode`` cases that present an intermediate render target instead of the
/// composited image.
///
/// The contract worth defending is the distinction these modes introduced. A *shading* debug view
/// (albedo, normals, …) replaces forward shading, and the renderer deliberately switches temporal and
/// post features off for it. A *buffer* visualization must do the opposite: the frame has to render
/// its normal shaded pipeline, because that pipeline is what produces the buffer being inspected — a
/// velocity view that switched temporal AA off would have nothing to show. The other half of the
/// contract is honesty: selecting a buffer whose feature is off must be *reported* as unavailable,
/// never silently fall back to the composited image, which is indistinguishable from a black buffer.
@MainActor
final class DebugBufferViewTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    // MARK: - Mode classification (no GPU)

    func testExactlyTheIntermediateTargetsAreBufferVisualizations() {
        let bufferViews = RendererDebugViewMode.allCases.filter(\.isBufferVisualization)
        XCTAssertEqual(Set(bufferViews), [.velocity, .screenSpaceGI, .screenSpaceReflections, .rayTracedShadowMask])
        // Every shading mode — including `.shaded` itself — stays out of the buffer set.
        XCTAssertFalse(RendererDebugViewMode.shaded.isBufferVisualization)
        XCTAssertFalse(RendererDebugViewMode.albedo.isBufferVisualization)
    }

    func testShadedPipelineCoversPlainShadingAndBufferViewsOnly() {
        XCTAssertTrue(RendererDebugViewMode.shaded.usesShadedPipeline)
        for mode in RendererDebugViewMode.allCases where mode.isBufferVisualization {
            XCTAssertTrue(mode.usesShadedPipeline, "\(mode) must keep the shaded pipeline that fills it")
        }
        for mode in [RendererDebugViewMode.albedo, .normals, .uv, .lightingOnly, .shadows,
                     .roughness, .metallic, .specular, .ambientOcclusion] {
            XCTAssertFalse(mode.usesShadedPipeline, "\(mode) replaces forward shading")
        }
    }

    // MARK: - Live frames

    /// The gate this slice changed: temporal AA used to be disabled for *any* non-`.shaded` mode, which
    /// would have left the velocity view permanently empty.
    func testVelocityViewKeepsTemporalAntiAliasingActive() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeScene()

        renderer.debugViewMode = .velocity
        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertTrue(stats.usedTemporalAntiAliasing)
        XCTAssertNil(stats.unavailableDebugBufferView, "the velocity target exists, so the view must present")
    }

    /// The historical behaviour the change must not disturb: a shading debug view still turns the
    /// temporal chain off.
    func testShadingDebugViewStillDisablesTemporalAntiAliasing() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeScene()

        renderer.debugViewMode = .albedo
        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertFalse(stats.usedTemporalAntiAliasing)
        XCTAssertNil(stats.unavailableDebugBufferView, "a shading mode requests no buffer")
    }

    func testBufferViewOfADisabledFeatureIsReportedUnavailable() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeScene()

        // SSGI is off by default, so its injection texture is never produced.
        renderer.debugViewMode = .screenSpaceGI
        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.unavailableDebugBufferView, .screenSpaceGI)
        XCTAssertEqual(stats.frameStatus, .rendered, "an unavailable view must not fail the frame")
    }

    func testShadowMaskViewIsUnavailableWithoutRayTracedLights() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeScene()

        // Every light in the fixture authors `.shadowMap`, so no mask is traced.
        renderer.debugViewMode = .rayTracedShadowMask
        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(stats.unavailableDebugBufferView, .rayTracedShadowMask)
    }

    /// The override from the first half of this slice reaches the mask view: forcing `.rayTraced`
    /// makes a scene authored entirely with shadow maps produce one.
    func testForcedRayTracedShadowsMakeTheMaskViewAvailable() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        guard renderer.device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeScene()

        renderer.debugViewMode = .rayTracedShadowMask
        renderer.shadowTechniqueOverride = .rayTraced
        _ = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let stats = renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertNil(stats.unavailableDebugBufferView)
    }

    // MARK: - Helpers

    private func makeHostedView(size: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size, height: size)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    /// A shadow-casting scene: geometry the velocity target can move and a caster the shadow path
    /// has to resolve.
    private func makeScene() -> Scene {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 1.4, 4), lookAt: .zero, fov: 55)
        scene.addLight(type: .directional, intensity: 2, castsShadows: true, rotation: Vector3(-0.9, 0.4, 0))
        scene.addMesh(name: "Caster", mesh: Primitives.sphere(radius: 0.8),
                      material: BasicMaterial(color: Vector3(0.7, 0.6, 0.5)))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
                      position: Vector3(0, -0.9, 0), scale: Vector3(8, 0.1, 8), castsShadows: false)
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
            renderer?.render(scene: scene, cameraOverride: nil) { _ in
                frameDone.fulfill()
            }
        }
        view.draw()
        wait(for: [frameDone], timeout: timeout)
        return renderer.stats
    }
}
