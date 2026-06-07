import MetalKit
import XCTest
@testable import AtomicFoundation

@MainActor
final class EngineMeshAssetLoaderTests: XCTestCase {
    func testLoadsHmeshFileThroughAssetRegistry() async throws {
        let url = try writeTemporaryMeshFile(
            name: "triangle.hmesh",
            contents: """
            {
              "vertices": [
                { "position": [0, 1, 0], "color": [1, 0, 0], "normal": [0, 0, 1], "uv": [0.5, 1] },
                { "position": [-1, -1, 0] },
                { "position": [1, -1, 0], "color": [0, 0, 1] }
              ],
              "indices": [0, 1, 2]
            }
            """
        )

        let registry = AssetRegistry()
        registry.register(EngineMeshAssetLoader())

        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(url: url, requestedKind: .mesh)

        let asset = try await registry.load(request, context: context)

        guard case .mesh(let mesh) = asset else {
            return XCTFail("Expected mesh asset")
        }

        XCTAssertEqual(mesh.vertices.count, 3)
        XCTAssertEqual(mesh.indices, [0, 1, 2])
        XCTAssertEqual(mesh.vertices[0].position.y, 1)
        XCTAssertEqual(mesh.vertices[0].uv.x, 0.5)
        XCTAssertEqual(mesh.vertices[1].color.x, 1)
        XCTAssertEqual(mesh.vertices[1].normal.y, 1)
    }

    func testRejectsIndexOutsideVertexRange() async throws {
        let url = try writeTemporaryMeshFile(
            name: "invalid.hmesh",
            contents: """
            {
              "vertices": [
                { "position": [0, 0, 0] }
              ],
              "indices": [0, 1]
            }
            """
        )

        let registry = AssetRegistry()
        registry.register(EngineMeshAssetLoader())

        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(url: url, requestedKind: .mesh)

        do {
            _ = try await registry.load(request, context: context)
            XCTFail("Expected invalid index error")
        } catch let error as EngineMeshAssetLoaderError {
            XCTAssertEqual(error, .indexOutOfBounds(index: 1, vertexCount: 1))
        }
    }

    private func writeTemporaryMeshFile(name: String, contents: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let url = directory.appendingPathComponent(name)
        try Data(contents.utf8).write(to: url)
        return url
    }
}

@MainActor
private final class MeshLoaderStubRenderer: Renderer {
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
