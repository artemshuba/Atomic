import AppKit
import MetalKit
import Synchronization
import XCTest
@testable import AtomicBase

/// A renderer builds its pipelines in the background: the main actor goes on, frames meanwhile are skipped,
/// and what it draws afterwards is what a renderer that built them at once draws.
@MainActor
final class RendererPreparationTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private static let size = CGSize(width: 96, height: 96)

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    private static func scene() -> (scene: Scene, camera: Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0.1, 0.2, 0.3)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(1.5, 1.5, 4), lookAt: .zero)
        scene.activeCamera = camera
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(0.7, 0.4, 0.2)))
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addLight(name: "Point", type: .point, range: 10, castsShadows: true, position: Vector3(1, 3, 1))
        return (scene, camera)
    }

    private func hostedView() throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let view = MTKView(frame: CGRect(origin: .zero, size: Self.size), device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = Self.size
        let host = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private func frame(_ renderer: MetalRenderer, _ scene: Scene, in view: MTKView, _ driver: DrawDriver) async -> RenderFrameOutcome? {
        var outcome: RenderFrameOutcome?
        let done = expectation(description: "frame")
        driver.onDraw = { renderer.render(scene: scene, cameraOverride: nil) { outcome = $0; done.fulfill() } }
        view.draw()
        await fulfillment(of: [done], timeout: 15)
        return outcome
    }

    func testAPreparedRendererDrawsWhatAnotherDoes() async throws {
        let subject = Self.scene()
        let plain = try MetalRenderer()
        defer { plain.teardown() }
        let expected = await plain.renderImage(scene: subject.scene, camera: subject.camera, size: Self.size, supersampleFactor: 2)

        let prepared = try MetalRenderer()
        defer { prepared.teardown() }
        XCTAssertFalse(prepared.isPrepared)
        try await prepared.prepare(forView: true)
        XCTAssertTrue(prepared.isPrepared)
        let image = await prepared.renderImage(scene: subject.scene, camera: subject.camera, size: Self.size, supersampleFactor: 2)
        XCTAssertEqual(try XCTUnwrap(image).rgba8Pixels, try XCTUnwrap(expected).rgba8Pixels)
        try await prepared.prepare()
    }

    /// Attached while it prepares, a renderer skips frames and then draws them; scenes, shaders and
    /// settings may change meanwhile.
    func testAttachingWhilePreparing() async throws {
        let subject = Self.scene()
        let view = try hostedView()
        let driver = DrawDriver()
        view.delegate = driver
        let renderer = try MetalRenderer(configuration: RenderConfiguration(rasterSampleCount: 2))
        defer { driver.onDraw = nil; renderer.teardown() }

        let preparation = Task { try await renderer.prepare(forView: true) }
        await Task.yield()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        if !renderer.isPrepared {
            let skipped = await frame(renderer, subject.scene, in: view, driver)
            XCTAssertEqual(skipped, .skipped)
        }
        renderer.clearResourceCache()
        renderer.shadowSettings = RendererShadowSettings()
        renderer.rasterSampleCount = 4

        try await preparation.value
        let presented = await frame(renderer, subject.scene, in: view, driver)
        XCTAssertEqual(presented, .presented)
        XCTAssertEqual(renderer.stats.frameStatus, .rendered)
        XCTAssertEqual(renderer.stats.rasterSampleCount, 4)
    }

    /// Whatever needs the pipelines at once waits for them.
    func testAStillWhilePreparingWaits() async throws {
        let subject = Self.scene()
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let preparation = Task { try await renderer.prepare() }
        await Task.yield()
        let image = await renderer.renderImage(scene: subject.scene, camera: subject.camera, size: Self.size, supersampleFactor: 1)
        XCTAssertNotNil(image)
        try await preparation.value
    }

    func testTearingDownWhilePreparingEndsIt() async throws {
        let renderer = try MetalRenderer()
        let preparation = Task { try await renderer.prepare(forView: true) }
        await Task.yield()
        renderer.teardown()
        do {
            try await preparation.value
            XCTFail("a torn-down renderer is not prepared")
        } catch {
            XCTAssertFalse(renderer.isPrepared)
        }
    }

    // MARK: - The build

    func testABuildRunsEveryStepThenTheLast() async throws {
        let done = Mutex(0)
        let atLast = Mutex(-1)
        let build = MetalPipelineBuild(steps: (0..<50).map { _ in { done.withLock { $0 += 1 } } },
                                       lastStep: { atLast.withLock { $0 = done.withLock { $0 } } })
        XCTAssertFalse(build.isFinished)
        build.start(qos: .userInitiated)
        await build.wait()
        XCTAssertTrue(build.isFinished)
        XCTAssertEqual(atLast.withLock { $0 }, 50)
        XCTAssertNil(build.error)
        // Waiting again, either way, returns at once.
        await build.wait()
        build.finishNow()
    }

    func testASynchronousCallerBuildsItself() {
        let threads = Mutex(Set<Bool>())
        let build = MetalPipelineBuild(steps: (0..<3).map { _ in { _ = threads.withLock { $0.insert(Thread.isMainThread) } } },
                                       lastStep: {})
        build.finishNow()
        XCTAssertTrue(build.isFinished)
        XCTAssertEqual(threads.withLock { $0 }, [true])
    }

    func testAFailedStepIsReportedAndTheLastIsLeftOut() async {
        struct Failure: Error {}
        let ranLast = Mutex(false)
        let build = MetalPipelineBuild(steps: [{ throw Failure() }, {}], lastStep: { ranLast.withLock { $0 = true } })
        build.start(qos: .utility)
        await build.wait()
        XCTAssertTrue(build.error is Failure)
        XCTAssertFalse(ranLast.withLock { $0 })
    }
}
