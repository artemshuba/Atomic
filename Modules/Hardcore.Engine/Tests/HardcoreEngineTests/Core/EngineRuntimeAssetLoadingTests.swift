import MetalKit
import XCTest
@testable import HardcoreEngine

@MainActor
final class EngineRuntimeAssetLoadingTests: XCTestCase {
    func testRuntimeLoadsFixtureMeshAssetAndAddsItToScene() async throws {
        let fixtureURL = try XCTUnwrap(
            Bundle.module.url(
                forResource: "triangle",
                withExtension: "hmesh"
            )
        )
        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let resources = AssetRegistry(loaders: [EngineMeshAssetLoader()])
        let runtime = try EngineRuntime(renderer: renderer, resources: resources)

        let meshAsset = try await runtime.loadMeshAsset(at: fixtureURL)
        let scene = Scene()
        let node = scene.addMesh(name: "Fixture Triangle", meshAsset: meshAsset)

        runtime.setScene(scene)

        XCTAssertEqual(meshAsset.vertices.count, 3)
        XCTAssertEqual(meshAsset.indices, [0, 1, 2])
        XCTAssertTrue(scene.root.children.contains { $0 === node })

        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))
        XCTAssertEqual(meshComponent.mesh.vertices.count, 3)
        XCTAssertEqual(meshComponent.mesh.indices, [0, 1, 2])
    }
}

@MainActor
private final class RuntimeAssetLoadingStubRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func render(scene: Scene) {}
}
