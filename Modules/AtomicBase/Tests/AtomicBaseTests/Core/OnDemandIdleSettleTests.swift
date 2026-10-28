import MetalKit
import XCTest
@testable import AtomicBase

/// Regression coverage for on-demand rendering: with the async render worker on (the default), an
/// `.onDemand` realtime viewport must settle to zero frames on a static scene instead of rendering
/// forever. The bug was `MetalRenderer.wantsContinuousRendering` returning `true` purely because an
/// async worker frame was in flight, which re-armed `RenderLoop`'s continuous-render window on every
/// completion — a self-perpetuating loop that never idled.
@MainActor
final class OnDemandIdleSettleTests: XCTestCase {
    // MARK: - Renderer idle signal (the true root cause)

    /// The renderer must NOT report `wantsContinuousRendering` from within the async worker completion
    /// (the exact moment `RenderLoop.tick` evaluates it, while the just-run frame is still marked in
    /// flight). Realtime mode with a static scene is genuinely idle.
    // debugWantsContinuousRenderingWhileAsyncFrameInFlight() is a DEBUG-only test seam on MetalRenderer.
    #if DEBUG
    func testRealtimeRendererDoesNotWantContinuousRenderingWhileAsyncWorkerFrameInFlight() throws {
        let renderer = try makeRealtimeRenderer()
        let snapshot = try makeStaticSnapshot()

        // Sampled inside the worker completion, which runs on main while `hasAsyncFrameInFlight`
        // is still true (its flag is cleared only after the completion returns).
        let wantsContinuous = renderer.debugWantsContinuousRenderingWhileAsyncFrameInFlight(snapshot: snapshot)

        XCTAssertEqual(
            wantsContinuous,
            false,
            "an in-flight async worker frame must not, by itself, keep an idle realtime viewport rendering"
        )
    }
    #endif

    // MARK: - Render-loop settle (what the on-demand host observes)

    /// Drives the render loop the way an `.onDemand` host does — repeated ticks with no scene/camera/
    /// input change — through a spy that mirrors the real worker: it defers each render completion and
    /// reports `hasAsyncFrameInFlight == true` at the instant the completion runs. After the initial
    /// wake frames, a static scene must stop re-arming continuous rendering (0 new frames).
    func testOnDemandLoopSettlesToZeroFramesWithAsyncWorkerOnStaticScene() throws {
        let renderer = try AsyncWorkerLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.setScene(Scene())

        var continuousRequestCount = 0
        renderLoop.continuousRenderingRequestHandler = { _ in continuousRequestCount += 1 }
        var frameRenderedCount = 0
        let subscription = renderLoop.frameRendered.addObserver { _ in frameRenderedCount += 1 }

        // Pump several idle ticks, draining each deferred async completion as the host run loop would.
        for _ in 0..<8 {
            renderLoop.tick(1.0 / 60.0)
            renderer.drainPendingCompletion()
        }

        XCTAssertEqual(
            continuousRequestCount,
            0,
            "a static on-demand scene must never re-arm continuous rendering just because the async worker ran"
        )
        XCTAssertEqual(frameRenderedCount, 8, "each idle tick still produces exactly one frame, then would pause")
        withExtendedLifetime(subscription) {}
    }

    // MARK: - Interaction and pending work still drive frames

    /// A genuine wake signal — the renderer reporting `wantsContinuousRendering` (progressive PT
    /// convergence) or `hasPendingRenderResources` (a resource load) — must still re-arm the window,
    /// proving the fix only drops the stale in-flight term, not legitimate keepalives.
    func testGenuinePendingWorkStillReArmsContinuousRendering() throws {
        let renderer = try AsyncWorkerLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.setScene(Scene())
        var continuousRequestCount = 0
        renderLoop.continuousRenderingRequestHandler = { _ in continuousRequestCount += 1 }

        // PT convergence keepalive.
        renderer.wantsContinuousRendering = true
        renderLoop.tick(1.0 / 60.0)
        renderer.drainPendingCompletion()
        XCTAssertEqual(continuousRequestCount, 1)

        // Converged: idle again.
        renderer.wantsContinuousRendering = false
        renderLoop.tick(1.0 / 60.0)
        renderer.drainPendingCompletion()
        XCTAssertEqual(continuousRequestCount, 1)

        // A pending resource load re-arms even in realtime.
        renderer.hasPendingRenderResources = true
        renderLoop.tick(1.0 / 60.0)
        renderer.drainPendingCompletion()
        XCTAssertEqual(continuousRequestCount, 2)
    }

    /// A host-driven wake (input/camera/scene edit) requests a redraw through `requestRender`,
    /// independent of `wantsContinuousRendering`, so interaction always drives frames.
    func testInteractionRequestRenderWakesAnIdleLoop() throws {
        let renderer = try AsyncWorkerLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        var renderRequestCount = 0
        renderLoop.renderRequestHandler = { renderRequestCount += 1 }

        renderLoop.setScene(Scene())              // scene set → redraw
        renderLoop.requestRender()                // simulated input/camera change
        XCTAssertGreaterThanOrEqual(renderRequestCount, 2)
    }

    // MARK: - Helpers

    private func makeRealtimeRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer(configuration: RenderConfiguration(renderMode: .realtime))
        XCTAssertTrue(renderer.usesAsyncRenderWorker, "the worker is the default and the case under test")
        return renderer
    }

    private func makeStaticSnapshot() throws -> RenderFrameSnapshot {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Idle Cube", mesh: Primitives.cube(), material: BasicMaterial())
        return RenderFrameSnapshot.make(scene: scene, camera: camera)
    }
}

/// Spy renderer that mirrors the async render worker's completion semantics: `render` defers its
/// completion and, while that completion is running, reports `hasAsyncFrameInFlight == true` — the
/// stale-true signal that used to leak into `wantsContinuousRendering`. The loop must still settle.
@MainActor
private final class AsyncWorkerLoopSpyRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    var hasPendingRenderResources = false
    /// Genuine keepalive (e.g. PT convergence). The fix means this — not an in-flight frame — is the
    /// only thing the renderer reports as wanting continuous rendering.
    var wantsContinuousRendering = false

    private var pendingCompletion: (@MainActor () -> Void)?
    private(set) var isAsyncFrameInFlight = false

    init() throws {
        device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func clearResourceCache() {}
    func render(scene: Scene) {}
    func render(scene: Scene, cameraOverride: Node?) {}

    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping () -> Void) {
        // Model the worker: a frame is now in flight and stays so until its completion drains.
        isAsyncFrameInFlight = true
        pendingCompletion = completion
    }

    /// Runs the deferred completion on main with the frame still marked in flight (matching
    /// `MetalRenderWorker`'s `didFinishOnMain` deferring the flag clear until after the completion).
    func drainPendingCompletion() {
        guard let completion = pendingCompletion else { return }
        pendingCompletion = nil
        completion()               // RenderLoop evaluates the idle condition here…
        isAsyncFrameInFlight = false // …and only now does the worker clear the in-flight flag.
    }
}
