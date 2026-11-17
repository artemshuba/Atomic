import MetalKit
import XCTest
@testable import AtomicBase

/// Live frame pipelining (`MetalRenderer.overlapsFrameCaptureWithEncoding`):
/// a frame requested while the previous one still encodes is captured at once, then admitted after
/// that encoding and its main completion, instead of being dropped.
@MainActor
final class FramePipelineTests: XCTestCase {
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

    private func makeHostedView(size: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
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

    /// Enough meshes that a frame's encoding is still running when the next draw arrives.
    private func makeScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.1, 0.1, 0.12))
        ))
        let camera = scene.addCamera(position: Vector3(0, 4, 14), lookAt: Vector3(0, 0, 0), fov: 55)
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 2, castsShadows: true,
                                 position: Vector3(5, 10, 4))
        sun.lookAt(target: .zero)
        for index in 0..<200 {
            let material = BasicMaterial(color: Vector3(0.5 + 0.002 * Float(index), 0.4, 0.3))
            let node = scene.addMesh(name: "Mesh\(index)", mesh: Primitives.sphere(radius: 0.3), material: material)
            node.position = Vector3(Float(index % 20) - 10, 0.3, Float(index / 20) - 5)
        }
        return (scene, camera)
    }

    private struct Burst {
        var outcomes: [RenderFrameOutcome] = []
        var rows: [RendererStats] = []
    }

    /// The first published row of each frame (a frame may publish again when its GPU work completes).
    private static func frames(_ rows: [RendererStats]) -> [RendererStats] {
        var seen = Set<UInt64>()
        return rows.filter { seen.insert($0.frameIndex).inserted }
    }

    private func burst(_ count: Int, renderer: MetalRenderer, scene: Scene, view: MTKView,
                       driver: DrawDriver) -> Burst {
        var result = Burst()
        renderer.statisticsHandler = { result.rows.append($0) }
        let done = expectation(description: "burst completions")
        done.expectedFulfillmentCount = count
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { outcome in
                result.outcomes.append(outcome)
                done.fulfill()
            }
        }
        for _ in 0..<count { view.draw() }
        wait(for: [done], timeout: 30)
        renderer.statisticsHandler = nil
        return result
    }

    func testBusyWorkerRequestsArePipelinedInsteadOfDropped() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        XCTAssertTrue(renderer.overlapsFrameCaptureWithEncoding, "on by default")
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, _) = makeScene()

        let result = burst(10, renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertFalse(result.outcomes.contains(.coalesced), "no request is dropped: \(result.outcomes)")
        XCTAssertEqual(result.outcomes.filter { $0 == .presented }.count, 10)
        let frames = Self.frames(result.rows)
        XCTAssertEqual(frames.count, 10, "every frame publishes its statistics")
        XCTAssertEqual(frames.map(\.frameIndex), frames.map(\.frameIndex).sorted(),
                       "frames complete in submission order")
        let pipelined = frames.filter(\.pipelinedFrameCapture)
        XCTAssertFalse(pipelined.isEmpty, "requests made while the worker encodes are captured ahead")
        XCTAssertTrue(pipelined.allSatisfy { $0.cpuPipelineWaitTimeSeconds >= 0 })
        XCTAssertTrue(frames.allSatisfy { $0.frameStatus == .rendered })
        XCTAssertEqual(renderer.retakenAheadCaptureCount, 0, "nothing changes between capture and admission")
    }

    func testDisabledPipeliningCoalescesBusyRequests() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.overlapsFrameCaptureWithEncoding = false
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, _) = makeScene()

        let result = burst(10, renderer: renderer, scene: scene, view: view, driver: driver)

        XCTAssertEqual(result.outcomes.count, 10, "every request still completes")
        XCTAssertTrue(result.rows.allSatisfy { !$0.pipelinedFrameCapture })
        XCTAssertTrue(result.outcomes.contains(.coalesced), "busy requests are dropped as before")
    }

    func testAheadCaptureIsRetakenWhenThePreviousFramesCompletionChangesTheScene() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let (scene, camera) = makeScene()

        // The previous frame's statistics publish from its main completion, which a pipelined frame
        // runs after capturing: moving the camera there makes the ahead capture stale.
        var rows: [RendererStats] = []
        renderer.statisticsHandler = { stats in
            rows.append(stats)
            if rows.count == 1 { camera.position = camera.position + Vector3(0.5, 0, 0) }
        }
        let done = expectation(description: "two frames")
        done.expectedFulfillmentCount = 2
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in done.fulfill() }
        }
        view.draw()
        view.draw()
        wait(for: [done], timeout: 30)
        renderer.statisticsHandler = nil

        let frames = Self.frames(rows)
        XCTAssertEqual(frames.count, 2)
        XCTAssertEqual(renderer.retakenAheadCaptureCount, 1, "the second frame was captured ahead, then retaken")
        XCTAssertFalse(frames[1].pipelinedFrameCapture,
                       "a capture the completion invalidated is retaken, so the frame shows the moved camera")
        XCTAssertEqual(frames[1].frameStatus, .rendered)
    }
}
