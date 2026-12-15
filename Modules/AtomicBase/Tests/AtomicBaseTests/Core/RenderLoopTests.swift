import MetalKit
import XCTest
@testable import AtomicBase

final class RenderLoopTests: XCTestCase {
    @MainActor
    func testInvalidTickDeltasDoNotPoisonLaterSimulation() throws {
        let renderer = try RenderLoopSpyRenderer()
        let loop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        loop.setScene(scene)
        for delta: Float in [.nan, -.infinity, -1] { loop.tick(delta) }
        loop.tick(loop.fixedDelta)
        XCTAssertEqual(component.updateDeltas, [loop.fixedDelta])
    }

    @MainActor
    func testNaNFixedDeltaPreservesLastValidStep() throws {
        let loop = RenderLoop(renderer: try RenderLoopSpyRenderer())
        loop.fixedDelta = 1 / 120
        loop.fixedDelta = .nan
        XCTAssertEqual(loop.fixedDelta, 1 / 120)
    }

    @MainActor
    func testInvalidHeadlessStepsDoNotAdvanceSceneOrComponents() throws {
        let loop = RenderLoop(renderer: try RenderLoopSpyRenderer())
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        loop.setScene(scene)
        for delta: Float in [.nan, .infinity, -.infinity, -1, 0] {
            loop.step(fixedDeltaTime: delta)
        }
        XCTAssertEqual(component.updateDeltas, [])
        loop.step(fixedDeltaTime: 1 / 60)
        XCTAssertEqual(component.updateDeltas, [1 / 60])
    }

    /// Samples the exact state handed to Renderer. This uses synthetic time and proves sampling
    /// quantization, not display cadence, frame pacing or GPU throughput.
    @MainActor
    func testFixedStepMovementSamplingEnvelope() throws {
        var rows: [[String: Any]] = []
        for refresh in [60, 90, 120, 144] {
            for rate in [60, refresh, 240] {
                for jitter in [false, true] {
                    let renderer = try RenderLoopSpyRenderer()
                    let loop = RenderLoop(renderer: renderer)
                    loop.fixedDelta = 1 / Float(rate)
                    let scene = Scene()
                    let mover = Node()
                    mover.addComponent(ConstantVelocitySamplingComponent())
                    scene.root.addChild(mover)
                    renderer.sampledNode = mover
                    loop.setScene(scene)
                    var elapsed = 0.0
                    var lags: [Double] = []
                    for frame in 0..<600 {
                        let factor: Float = jitter ? (frame.isMultiple(of: 2) ? 0.97 : 1.03) : 1
                        let delta = factor / Float(refresh)
                        elapsed += Double(delta)
                        loop.tick(delta)
                        let position = try XCTUnwrap(renderer.sampledPositions.last)
                        let lag = elapsed - Double(position)
                        XCTAssertGreaterThanOrEqual(lag, -0.0002)
                        XCTAssertLessThanOrEqual(lag, Double(loop.fixedDelta) + 0.0002)
                        lags.append(lag)
                    }
                    let positions = renderer.sampledPositions
                    let increments = zip(positions.dropFirst(), positions).map { $0 - $1 }
                    if !jitter && rate == refresh {
                        for delta in increments { XCTAssertEqual(delta, loop.fixedDelta, accuracy: 0.000002) }
                    }
                    if !jitter && refresh == 120 && rate == 60 {
                        XCTAssertEqual(increments.filter { $0 == 0 }.count, 299)
                    }
                    rows.append(["refresh_hz":refresh,"fixed_hz":rate,"jittered_input":jitter,
                                 "rendered_positions":positions,"simulation_lag_seconds":lags])
                }
            }
        }
        if let prefix = ProcessInfo.processInfo.environment["ATOMIC_RUNTIME_LIMITS_OUTPUT"] {
            try JSONSerialization.data(withJSONObject: ["measurement":"synthetic_movement", "samples":rows],
                                       options: [.prettyPrinted, .sortedKeys])
                .write(to: URL(fileURLWithPath: "\(prefix)-synthetic_movement.json"))
        }
    }

    @MainActor
    func testTickWithoutSceneDoesNotRender() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)

        renderLoop.tick(1.0 / 60.0)

        XCTAssertEqual(renderer.renderCallCount, 0)
    }

    @MainActor
    func testTickUpdatesSceneWithFixedStepBeforeRendering() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        renderLoop.tick(1.0 / 60.0)

        XCTAssertEqual(component.updateDeltas, [1.0 / 60.0])
        XCTAssertEqual(renderer.renderCallCount, 1)
        XCTAssertTrue(renderer.renderedScenes.first === scene)
    }

    @MainActor
    func testTickKeepsRenderingWhileRendererWantsContinuousThenStopsWhenConverged() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        renderLoop.setScene(scene)
        var continuousRequestCount = 0
        renderLoop.continuousRenderingRequestHandler = { _ in continuousRequestCount += 1 }

        // Still converging: each tick re-arms the continuous window.
        renderer.wantsContinuousRendering = true
        renderLoop.tick(1.0 / 60.0)
        renderLoop.tick(1.0 / 60.0)
        XCTAssertEqual(continuousRequestCount, 2)

        // Converged: an unchanged static frame must not re-arm continuous rendering.
        renderer.wantsContinuousRendering = false
        renderLoop.tick(1.0 / 60.0)
        XCTAssertEqual(continuousRequestCount, 2)
    }

    @MainActor
    func testKeepsSteppingContinuouslyReArmsEveryTickUntilCleared() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        renderLoop.setScene(scene)
        var continuousRequestCount = 0
        renderLoop.continuousRenderingRequestHandler = { _ in continuousRequestCount += 1 }

        // A host keeping a run playing (the editor while a physics simulation plays): every tick re-arms
        // the continuous window, so the loop can't stall waiting on a delayed/dropped render-mode change
        // to the view — the Pause->Resume "sim doesn't resume" failure.
        renderLoop.keepsSteppingContinuously = true
        renderLoop.tick(1.0 / 60.0)
        renderLoop.tick(1.0 / 60.0)
        XCTAssertEqual(continuousRequestCount, 2)

        // Cleared on pause/stop: the loop stops re-arming so the viewport can idle on-demand again.
        renderLoop.keepsSteppingContinuously = false
        renderLoop.tick(1.0 / 60.0)
        XCTAssertEqual(continuousRequestCount, 2)
    }

    @MainActor
    func testTickAccumulatesSubFixedDeltasButStillRendersEveryCall() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        renderLoop.tick(1.0 / 120.0)
        renderLoop.tick(1.0 / 120.0)

        XCTAssertEqual(component.updateDeltas, [1.0 / 60.0])
        XCTAssertEqual(renderer.renderCallCount, 2)
    }

    @MainActor
    func testUpdatingOncePerFrameAdvancesEveryFrameByItsOwnTime() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)
        XCTAssertFalse(renderLoop.updatesOncePerFrame)
        renderLoop.updatesOncePerFrame = true

        for delta: Float in [0.0082, 0.0085, 0.004, 1, 0, .nan] { renderLoop.tick(delta) }

        XCTAssertEqual(component.updateDeltas, [0.0082, 0.0085, 0.004, 0.1])
        XCTAssertEqual(renderer.renderCallCount, 6)
    }

    @MainActor
    func testLargeTickDeltaIsClampedBeforeFixedUpdates() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        renderLoop.tick(1.0)

        XCTAssertEqual(component.updateDeltas.count, 6)
        XCTAssertEqual(renderer.renderCallCount, 1)
    }

    @MainActor
    func testDefaultFixedDeltaIsUnchangedSixtyHertz() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)

        XCTAssertEqual(renderLoop.fixedDelta, 1.0 / 60.0)
        XCTAssertEqual(RenderLoop.defaultFixedDelta, 1.0 / 60.0)
    }

    @MainActor
    func testCustomFixedDeltaProducesExpectedStepCountForElapsedTime() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let step: Float = 1.0 / 30.0
        renderLoop.fixedDelta = step
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        // 90 ms elapsed (below `maxFrameDelta`) at a 1/30 s step drains exactly 2 whole steps
        // and carries the remainder; a third tick of one step then fires exactly one more.
        renderLoop.tick(0.09)
        XCTAssertEqual(component.updateDeltas, [step, step])

        renderLoop.tick(step)
        XCTAssertEqual(component.updateDeltas, [step, step, step])
        XCTAssertEqual(renderer.renderCallCount, 2)
    }

    @MainActor
    func testFixedDeltaClampsToDocumentedRange() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)

        renderLoop.fixedDelta = 0
        XCTAssertEqual(renderLoop.fixedDelta, RenderLoop.minimumFixedDelta)

        renderLoop.fixedDelta = 10
        XCTAssertEqual(renderLoop.fixedDelta, RenderLoop.maximumFixedDelta)
    }

    @MainActor
    func testChangingFixedDeltaMidRunDoesNotCauseCatchUpBurst() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        // Prime the accumulator with a sub-step remainder at the default 60 Hz step.
        renderLoop.tick(1.0 / 120.0)
        XCTAssertTrue(component.updateDeltas.isEmpty)

        // Halve the rate mid-run. The carried remainder must not be re-quantized or replayed:
        // switching the step must not synthesize a step that the elapsed time did not earn.
        renderLoop.fixedDelta = 1.0 / 30.0
        renderLoop.tick(0) // no new elapsed time

        XCTAssertTrue(component.updateDeltas.isEmpty, "Mid-run rate change must not burst catch-up steps")
    }

    @MainActor
    func testAccumulatorRemainderIsCarriedAcrossTicksNotDiscarded() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        // Each tick is 0.9 of a fixed step. After the first no step fires (0.9 < 1);
        // the 0.9 remainder is carried so the second tick (0.9 + 0.9 = 1.8) fires exactly
        // one step and carries 0.8 forward — proving the remainder is not discarded.
        let ninetyPercentStep: Float = (1.0 / 60.0) * 0.9
        renderLoop.tick(ninetyPercentStep)
        XCTAssertTrue(component.updateDeltas.isEmpty)

        renderLoop.tick(ninetyPercentStep)
        XCTAssertEqual(component.updateDeltas, [1.0 / 60.0])

        // A third identical tick (0.8 + 0.9 = 1.7) again fires exactly one step.
        renderLoop.tick(ninetyPercentStep)
        XCTAssertEqual(component.updateDeltas, [1.0 / 60.0, 1.0 / 60.0])
    }

    @MainActor
    func testSetSceneClearsRendererCacheAndAppliesStoredDrawableSizeToCamera() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.updateDrawableSize(to: CGSize(width: 1920, height: 1080))

        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        renderLoop.setScene(scene)

        XCTAssertEqual(renderer.clearResourceCacheCallCount, 1)
        XCTAssertEqual(camera.aspect, 1920.0 / 1080.0, accuracy: 0.001)
    }

    @MainActor
    func testViewStateChangesRequestRenderForOnDemandViews() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        var renderRequestCount = 0
        renderLoop.renderRequestHandler = {
            renderRequestCount += 1
        }

        renderLoop.updateDrawableSize(to: CGSize(width: 320, height: 180))
        XCTAssertEqual(renderRequestCount, 1)

        renderLoop.setScene(Scene())
        XCTAssertEqual(renderRequestCount, 3)

        renderLoop.renderCameraOverride = Node(name: "Viewport Camera")
        XCTAssertEqual(renderRequestCount, 4)

        renderLoop.viewportSafeAreaInsets = ViewportSafeAreaInsets(top: 10)
        XCTAssertEqual(renderRequestCount, 5)
    }

    @MainActor
    func testContinuousRenderingRequestForwardsDuration() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        var requestedDurations: [TimeInterval] = []
        renderLoop.continuousRenderingRequestHandler = { duration in
            requestedDurations.append(duration)
        }

        renderLoop.requestContinuousRendering(for: 1.25)
        renderLoop.requestContinuousRendering(for: -1)

        XCTAssertEqual(requestedDurations, [1.25, 0])
    }

    @MainActor
    func testPendingRendererResourcesRequestContinuousRenderingAfterTick() throws {
        let renderer = try RenderLoopSpyRenderer()
        renderer.hasPendingRenderResources = true
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.setScene(Scene())
        var requestedDurations: [TimeInterval] = []
        renderLoop.continuousRenderingRequestHandler = { duration in
            requestedDurations.append(duration)
        }

        renderLoop.tick(1.0 / 60.0)

        XCTAssertEqual(requestedDurations, [RenderLoop.defaultContinuousRenderDuration])
    }

    @MainActor
    func testTickPublishesFrameRenderedAfterRendererCompletion() throws {
        let renderer = try RenderLoopSpyRenderer()
        renderer.defersRenderCompletion = true
        renderer.hasPendingRenderResources = true
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.setScene(Scene())
        var frameRenderedCount = 0
        let subscription = renderLoop.frameRendered.addObserver { _ in frameRenderedCount += 1 }
        var requestedDurations: [TimeInterval] = []
        renderLoop.continuousRenderingRequestHandler = { duration in
            requestedDurations.append(duration)
        }

        renderLoop.tick(1.0 / 60.0)

        XCTAssertEqual(renderer.renderCallCount, 1)
        XCTAssertEqual(renderer.pendingRenderCompletionCount, 1)
        XCTAssertEqual(frameRenderedCount, 0)
        XCTAssertTrue(requestedDurations.isEmpty)

        renderer.completePendingRender()

        XCTAssertEqual(frameRenderedCount, 1)

        // Coalesced and skipped ticks are not presented frames: the observer must not fire for
        // them, or the viewport FPS readout reports the display-link rate instead of the real
        // frame rate (120 instead of 30 FPS).
        renderer.hasPendingRenderResources = false   // keep the continuous-render expectation exact
        renderer.nextFrameOutcome = .coalesced
        renderLoop.tick(1.0 / 60.0)
        renderer.completePendingRender()
        XCTAssertEqual(frameRenderedCount, 1, "a coalesced tick must not count as a presented frame")
        renderer.nextFrameOutcome = .failed(RenderFailure(stage: "GPU", message: "Injected failure"))
        renderLoop.tick(1 / 60)
        renderer.completePendingRender()
        XCTAssertEqual(frameRenderedCount, 1, "a failed GPU command must not notify frameRendered")
        renderer.nextFrameOutcome = .skipped
        renderLoop.tick(1.0 / 60.0)
        renderer.completePendingRender()
        XCTAssertEqual(frameRenderedCount, 1, "a skipped tick must not count as a presented frame")
        renderer.nextFrameOutcome = .presented
        renderLoop.tick(1.0 / 60.0)
        renderer.completePendingRender()
        XCTAssertEqual(frameRenderedCount, 2)
        XCTAssertEqual(requestedDurations, [RenderLoop.defaultContinuousRenderDuration])
        withExtendedLifetime(subscription) {}
    }

    /// An on-demand host draws only when asked. A tick coalesced behind a frame still encoding used to
    /// be lost, so a change made meanwhile waited for the next camera move; it is replayed once the
    /// frame in flight completes.
    @MainActor
    func testACoalescedTickIsReplayedWhenTheFrameInFlightCompletes() throws {
        let renderer = try RenderLoopSpyRenderer()
        renderer.defersRenderCompletion = true
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.setScene(Scene())
        var renderRequestCount = 0
        renderLoop.renderRequestHandler = { renderRequestCount += 1 }

        renderLoop.tick(1.0 / 60.0)
        renderer.defersRenderCompletion = false
        renderer.nextFrameOutcome = .coalesced
        renderLoop.tick(1.0 / 60.0)
        XCTAssertEqual(renderRequestCount, 0, "nothing to replay while the first frame is in flight")

        renderer.completePendingRender()
        XCTAssertEqual(renderRequestCount, 1, "the coalesced tick is asked for again")

        renderer.nextFrameOutcome = .presented
        renderLoop.tick(1.0 / 60.0)
        XCTAssertEqual(renderRequestCount, 1, "and only once")
    }

    @MainActor
    func testRenderCameraOverrideRendersAndUpdatesOutsideSceneGraph() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        renderLoop.updateDrawableSize(to: CGSize(width: 1600, height: 900))

        let scene = Scene()
        let cameraNode = Node(name: "Viewport Camera")
        let cameraUpdate = UpdateSpyComponent()
        cameraNode.addComponent(CameraComponent())
        cameraNode.addComponent(cameraUpdate)
        renderLoop.renderCameraOverride = cameraNode
        renderLoop.setScene(scene)

        renderLoop.tick(1.0 / 60.0)

        XCTAssertNil(scene.activeCamera)
        XCTAssertNil(cameraNode.parent)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        XCTAssertEqual(camera.aspect, 1600.0 / 900.0, accuracy: 0.001)
        XCTAssertEqual(cameraUpdate.updateDeltas, [1.0 / 60.0])
        let renderedCameraOverride = try XCTUnwrap(renderer.renderedCameraOverrides.first ?? nil)
        XCTAssertTrue(renderedCameraOverride === cameraNode)
    }

    @MainActor
    func testStepAdvancesSceneOneFixedStepWithoutRendering() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        renderLoop.step(fixedDeltaTime: 1.0 / 60.0)

        XCTAssertEqual(component.updateDeltas, [1.0 / 60.0])
        XCTAssertEqual(renderer.renderCallCount, 0, "step must not submit a render frame")
    }

    @MainActor
    func testStepUsesExactDeltaWithNoAccumulatorQuantization() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let component = UpdateSpyComponent()
        scene.root.addComponent(component)
        renderLoop.setScene(scene)

        // Unlike tick(), each step advances exactly the given delta — deterministic, no draining
        // and no sub-step remainder carried across calls.
        renderLoop.step(fixedDeltaTime: 1.0 / 120.0)
        renderLoop.step(fixedDeltaTime: 1.0 / 120.0)

        XCTAssertEqual(component.updateDeltas, [1.0 / 120.0, 1.0 / 120.0])
    }

    @MainActor
    func testStepAdvancesRenderCameraOverrideBySameFixedDelta() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let sceneUpdate = UpdateSpyComponent()
        scene.root.addComponent(sceneUpdate)
        let cameraNode = Node(name: "Viewport Camera")
        let cameraUpdate = UpdateSpyComponent()
        cameraNode.addComponent(CameraComponent())
        cameraNode.addComponent(cameraUpdate)
        renderLoop.renderCameraOverride = cameraNode
        renderLoop.setScene(scene)

        renderLoop.step(fixedDeltaTime: 1.0 / 60.0)

        // Deterministic drive: scene and override advance by the identical step (contrast the
        // real-frame-delta override update in the tick() path below).
        XCTAssertEqual(sceneUpdate.updateDeltas, [1.0 / 60.0])
        XCTAssertEqual(cameraUpdate.updateDeltas, [1.0 / 60.0])
        XCTAssertEqual(renderer.renderCallCount, 0)
    }

    @MainActor
    func testStepWithoutSceneIsNoOp() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)

        renderLoop.step(fixedDeltaTime: 1.0 / 60.0)

        XCTAssertEqual(renderer.renderCallCount, 0)
    }

    @MainActor
    func testRenderCameraOverrideUpdatesEveryRenderTickInsteadOfFixedStepOnly() throws {
        let renderer = try RenderLoopSpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)

        let scene = Scene()
        let sceneUpdate = UpdateSpyComponent()
        scene.root.addComponent(sceneUpdate)

        let cameraNode = Node(name: "Viewport Camera")
        let cameraUpdate = UpdateSpyComponent()
        cameraNode.addComponent(CameraComponent())
        cameraNode.addComponent(cameraUpdate)
        renderLoop.renderCameraOverride = cameraNode
        renderLoop.setScene(scene)

        renderLoop.tick(1.0 / 120.0)
        renderLoop.tick(1.0 / 120.0)

        XCTAssertEqual(sceneUpdate.updateDeltas, [1.0 / 60.0])
        XCTAssertEqual(cameraUpdate.updateDeltas, [1.0 / 120.0, 1.0 / 120.0])
        XCTAssertEqual(renderer.renderCallCount, 2)
    }
}

@MainActor
private final class RenderLoopSpyRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    weak var sampledNode: Node?
    var sampledPositions: [Float] = []
    var hasPendingRenderResources = false
    var wantsContinuousRendering = false
    var defersRenderCompletion = false
    private(set) var clearResourceCacheCallCount = 0
    private(set) var renderedScenes: [Scene] = []
    private(set) var renderedCameraOverrides: [Node?] = []
    private var pendingRenderCompletions: [@MainActor () -> Void] = []

    var renderCallCount: Int {
        renderedScenes.count
    }

    var pendingRenderCompletionCount: Int {
        pendingRenderCompletions.count
    }

    init() throws {
        device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    }

    func attachTo(view: MTKView) throws {}

    func updateDrawableSize(to size: CGSize) {}

    func clearResourceCache() {
        clearResourceCacheCallCount += 1
    }

    func render(scene: Scene) {
        renderedScenes.append(scene)
        renderedCameraOverrides.append(nil)
    }

    func render(scene: Scene, cameraOverride: Node?) {
        if let sampledNode { sampledPositions.append(sampledNode.worldPosition.x) }
        renderedScenes.append(scene)
        renderedCameraOverrides.append(cameraOverride)
    }

    /// Outcome the stub reports for each completed frame (tests flip it to `.coalesced`).
    var nextFrameOutcome: RenderFrameOutcome = .presented

    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping (RenderFrameOutcome) -> Void) {
        render(scene: scene, cameraOverride: cameraOverride)
        let outcome = nextFrameOutcome
        if defersRenderCompletion {
            pendingRenderCompletions.append { completion(outcome) }
        } else {
            completion(outcome)
        }
    }

    func completePendingRender() {
        precondition(!pendingRenderCompletions.isEmpty)
        let completion = pendingRenderCompletions.removeFirst()
        completion()
    }
}

@MainActor
private final class UpdateSpyComponent: Component {
    weak var node: Node?
    private(set) var updateDeltas: [Float] = []

    func update(deltaTime: Float) {
        updateDeltas.append(deltaTime)
    }
}

@MainActor
private final class ConstantVelocitySamplingComponent: Component {
    weak var node: Node?
    func update(deltaTime: Float) { node?.position.x += deltaTime }
}
