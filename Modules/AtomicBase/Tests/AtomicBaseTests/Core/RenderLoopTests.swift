import MetalKit
import XCTest
@testable import AtomicBase

final class RenderLoopTests: XCTestCase {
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
        XCTAssertEqual(requestedDurations, [RenderLoop.defaultContinuousRenderDuration])
        withExtendedLifetime(subscription) {}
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
        renderedScenes.append(scene)
        renderedCameraOverrides.append(cameraOverride)
    }

    func render(scene: Scene, cameraOverride: Node?, completion: @MainActor @escaping () -> Void) {
        render(scene: scene, cameraOverride: cameraOverride)
        if defersRenderCompletion {
            pendingRenderCompletions.append(completion)
        } else {
            completion()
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
