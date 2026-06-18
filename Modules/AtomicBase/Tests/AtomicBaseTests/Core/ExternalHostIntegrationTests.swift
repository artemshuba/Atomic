import MetalKit
import SwiftUI
import XCTest
import AtomicBase

final class ExternalHostIntegrationTests: XCTestCase {
    @MainActor
    func testSwiftUIHostCanBuildAndTickMinimalRuntimeThroughPublicAPI() throws {
        let renderer = try HostRenderer()
        let runtime = try SceneRuntime(renderer: renderer) { _ in
            let scene = AtomicBase.Scene()
            scene.addCamera(position: Vector3(0, 2, 5), lookAt: Vector3(0, 0, 0))
            scene.addLight(type: .directional, rotation: Vector3(-0.6, -0.7, 0))
            scene.addMesh(
                name: "Cube",
                mesh: Primitives.cube(),
                material: BasicMaterial(color: Vector3(0.8, 0.2, 0.2))
            )
            return scene
        }

        _ = SceneView(runtime: runtime)
        _ = SceneView(runtime: runtime, renderingMode: .onDemand)

        runtime.renderLoop.tick(1.0 / 60.0)

        XCTAssertTrue(runtime.renderer === renderer)
        XCTAssertNotNil(runtime.renderLoop.scene?.activeCamera?.getComponent(CameraComponent.self))
        XCTAssertEqual(renderer.renderedScene?.root.children.count, 3)
        XCTAssertEqual(renderer.clearResourceCacheCallCount, 1)
        XCTAssertEqual(renderer.renderCallCount, 1)
    }
}

@MainActor
private final class HostRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    private(set) var clearResourceCacheCallCount = 0
    private(set) var renderCallCount = 0
    private(set) var renderedScene: AtomicBase.Scene?

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device is unavailable on this host.")
        }
        self.device = device
    }

    func attachTo(view: MTKView) throws {}

    func updateDrawableSize(to size: CGSize) {}

    func clearResourceCache() {
        clearResourceCacheCallCount += 1
    }

    func render(scene: AtomicBase.Scene) {
        renderCallCount += 1
        renderedScene = scene
    }
}
