import MetalKit
import XCTest
@testable import AtomicBase

final class RenderBackendConstructionTests: XCTestCase {
    @MainActor
    func testSceneRuntimeConstructsOnceThroughBackendFactoryAndPublishesNeutralIdentity() throws {
        let renderer = try BackendStubRenderer()
        let state = BackendFactoryState(renderer: renderer)
        let factory = RecordingBackendFactory(state: state)
        let configuration = RenderConfiguration(
            clearColor: LinearRGBA(red: 0.1, green: 0.2, blue: 0.3),
            rasterSampleCount: 2
        )

        let runtime = try SceneRuntime(
            backendFactory: factory,
            configuration: configuration,
            sceneBuilder: { _ in Scene() }
        )

        XCTAssertEqual(state.makeCallCount, 1)
        XCTAssertEqual(state.receivedRasterSampleCount, 2)
        XCTAssertEqual(runtime.backendID, factory.id)
        XCTAssertEqual(runtime.rendererCapabilities, state.capabilities)
        XCTAssertTrue(runtime.renderer === renderer)
        XCTAssertNotNil(runtime.renderLoop.scene)

        runtime.teardown()
        runtime.teardown()

        XCTAssertNil(runtime.renderLoop.scene)
        XCTAssertEqual(state.backendTeardownCount, 1)
        XCTAssertEqual(renderer.teardownCallCount, 1)
    }

    @MainActor
    func testDefaultRuntimeSelectsMetalAndReportsDeviceCapabilities() throws {
        let runtime = try SceneRuntime()
        defer { runtime.teardown() }

        XCTAssertEqual(runtime.backendID, RenderBackendID(rawValue: "metal"))
        XCTAssertTrue(runtime.renderer is MetalRenderer)
        XCTAssertTrue(runtime.rendererCapabilities.supportedSampleCounts.contains(1))
        XCTAssertTrue(
            runtime.rendererCapabilities.supportedSampleCounts.contains(runtime.renderer.rasterSampleCount)
        )
        let metalRenderer = try XCTUnwrap(runtime.renderer as? MetalRenderer)
        XCTAssertEqual(
            runtime.rendererCapabilities.supportsRayTracing,
            metalRenderer.device.supportsRaytracing
        )
    }
}

@MainActor
private final class BackendFactoryState {
    let renderer: BackendStubRenderer
    let capabilities = RendererCapabilities(
        supportedSampleCounts: [1, 2],
        maximumTextureDimension2D: 4_096
    )
    var makeCallCount = 0
    var receivedRasterSampleCount: Int?
    var backendTeardownCount = 0

    init(renderer: BackendStubRenderer) {
        self.renderer = renderer
    }
}

private struct RecordingBackendFactory: RenderBackendFactory, @unchecked Sendable {
    let state: BackendFactoryState
    let id = RenderBackendID(rawValue: "recording")

    @MainActor
    func makeBackend(configuration: RenderConfiguration) throws -> any RenderBackend {
        state.makeCallCount += 1
        state.receivedRasterSampleCount = configuration.rasterSampleCount
        return RecordingBackend(state: state, id: id)
    }
}

@MainActor
private final class RecordingBackend: RenderBackend {
    let state: BackendFactoryState
    let id: RenderBackendID
    var capabilities: RendererCapabilities { state.capabilities }
    var compatibilityRenderer: any Renderer { state.renderer }
    private var isTornDown = false

    init(state: BackendFactoryState, id: RenderBackendID) {
        self.state = state
        self.id = id
    }

    func teardown() {
        guard !isTornDown else { return }
        isTornDown = true
        state.backendTeardownCount += 1
        state.renderer.teardown()
    }
}

@MainActor
private final class BackendStubRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    private(set) var teardownCallCount = 0

    init() throws {
        device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func clearResourceCache() {}
    func render(scene: Scene) {}

    func teardown() {
        teardownCallCount += 1
    }
}
