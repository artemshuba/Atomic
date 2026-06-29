import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class AtomicMeshAssetLoaderTests: XCTestCase {
    func testLoadsHmeshFileThroughAssetRegistry() async throws {
        let url = try writeTemporaryMeshFile(
            name: "triangle.amesh",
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
        registry.register(AtomicMeshAssetLoader())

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

    func testLoadsSecondUVSetForLightmaps() async throws {
        let url = try writeTemporaryMeshFile(
            name: "lightmapped.amesh",
            contents: """
            {
              "vertices": [
                { "position": [0, 1, 0], "uv": [0.5, 1], "uv1": [0.25, 0.75] },
                { "position": [-1, -1, 0] },
                { "position": [1, -1, 0] }
              ],
              "indices": [0, 1, 2]
            }
            """
        )

        let registry = AssetRegistry()
        registry.register(AtomicMeshAssetLoader())
        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let asset = try await registry.load(AssetLoadRequest(url: url, requestedKind: .mesh), context: context)

        guard case .mesh(let mesh) = asset else {
            return XCTFail("Expected mesh asset")
        }
        XCTAssertEqual(mesh.vertices[0].uv1.x, 0.25, accuracy: 0.0001)
        XCTAssertEqual(mesh.vertices[0].uv1.y, 0.75, accuracy: 0.0001)
        XCTAssertEqual(mesh.vertices[1].uv1, .zero, "a vertex without uv1 defaults to zero (backward compatible)")
    }

    func testPersistedMeshIdentitySurvivesReload() async throws {
        let persistedID = UUID()
        let url = try writeTemporaryMeshFile(
            name: "stable-identity.amesh",
            contents: """
            {
              "id": "\(persistedID.uuidString)",
              "vertices": [
                { "position": [0, 1, 0] },
                { "position": [-1, -1, 0] },
                { "position": [1, -1, 0] }
              ],
              "indices": [0, 1, 2]
            }
            """
        )

        let registry = AssetRegistry()
        registry.register(AtomicMeshAssetLoader())
        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)

        // Two cache-bypassing loads must produce the same persisted identity.
        let first = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh, cachePolicy: .reloadIgnoringCache),
            context: context
        )
        let second = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh, cachePolicy: .reloadIgnoringCache),
            context: context
        )

        guard case .mesh(let firstMesh) = first, case .mesh(let secondMesh) = second else {
            return XCTFail("Expected mesh assets")
        }
        XCTAssertEqual(firstMesh.id, persistedID)
        XCTAssertEqual(secondMesh.id, persistedID)
    }

    func testMeshFileWithoutIdentityGetsFreshIdentityPerLoad() async throws {
        let url = try writeTemporaryMeshFile(
            name: "legacy-identity.amesh",
            contents: """
            {
              "vertices": [
                { "position": [0, 1, 0] }
              ]
            }
            """
        )

        let registry = AssetRegistry()
        registry.register(AtomicMeshAssetLoader())
        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)

        let first = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh, cachePolicy: .reloadIgnoringCache),
            context: context
        )
        let second = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh, cachePolicy: .reloadIgnoringCache),
            context: context
        )

        guard case .mesh(let firstMesh) = first, case .mesh(let secondMesh) = second else {
            return XCTFail("Expected mesh assets")
        }
        XCTAssertNotEqual(firstMesh.id, secondMesh.id)
    }

    func testRejectsIndexOutsideVertexRange() async throws {
        let url = try writeTemporaryMeshFile(
            name: "invalid.amesh",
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
        registry.register(AtomicMeshAssetLoader())

        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(url: url, requestedKind: .mesh)

        do {
            _ = try await registry.load(request, context: context)
            XCTFail("Expected invalid index error")
        } catch let error as AtomicMeshAssetLoaderError {
            XCTAssertEqual(error, .indexOutOfBounds(index: 1, vertexCount: 1))
        }
    }

    func testDecodesUInt32IndexValues() async throws {
        let url = try writeTemporaryMeshFile(
            name: "wide-index.amesh",
            contents: """
            {
              "vertices": [
                { "position": [0, 0, 0] }
              ],
              "indices": [65536]
            }
            """
        )

        let registry = AssetRegistry()
        registry.register(AtomicMeshAssetLoader())

        let renderer = try XCTUnwrap(MeshLoaderStubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(url: url, requestedKind: .mesh)

        do {
            _ = try await registry.load(request, context: context)
            XCTFail("Expected invalid index error")
        } catch let error as AtomicMeshAssetLoaderError {
            XCTAssertEqual(error, .indexOutOfBounds(index: 65536, vertexCount: 1))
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
