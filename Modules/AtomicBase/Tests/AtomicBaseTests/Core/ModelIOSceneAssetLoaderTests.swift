import ModelIO
import XCTest
@testable import AtomicBase

@MainActor
final class ModelIOSceneAssetLoaderTests: XCTestCase {
    func testDefaultLoaderAdvertisesModelIOSceneExtensions() {
        let loader = ModelIOSceneAssetLoader()

        XCTAssertTrue(loader.supportedFileExtensions.isSuperset(of: [
            "usdz",
            "usd",
            "usda",
            "usdc",
            "obj",
            "abc",
            "ply",
            "stl"
        ]))
        XCTAssertTrue(loader.canLoad(AssetLoadRequest(url: URL(fileURLWithPath: "/tmp/model.usdz"))))
        XCTAssertTrue(loader.canLoad(AssetLoadRequest(url: URL(fileURLWithPath: "/tmp/model.obj"))))
    }

    func testAssetRegistryRoutesUSDScenesToLoader() {
        let loader = ModelIOSceneAssetLoader()
        let registry = AssetRegistry(loaders: [loader])
        let request = AssetLoadRequest(url: URL(fileURLWithPath: "/tmp/model.usdz"), requestedKind: .scene)

        XCTAssertTrue(registry.loader(for: request) === loader)
    }

    func testBuildProductLoaderImportsOBJSceneProduct() async throws {
        let directory = try makeTemporaryDirectory()
        let objURL = directory.appendingPathComponent("triangle.obj")
        try Data(Self.triangleOBJ.utf8).write(to: objURL)
        let loader = ModelIOSceneBuildProductLoader(supportedFileExtensions: ["obj"])
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)

        let product = try await loader.loadSceneBuildProduct(
            SceneBuildProductLoadRequest(url: objURL),
            reporter: reporter
        )
        stream.continuation.finish()
        var progress: [SceneBuildProgress] = []
        for await update in stream.stream {
            progress.append(update)
        }

        XCTAssertEqual(product.sourceURL, objURL)
        XCTAssertTrue(product.issues.isEmpty)
        XCTAssertTrue(progress.map(\.phase).contains(.importingAssets))
        let scene = Scene()
        scene.commitSceneBuildProduct(product)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.count, 1)
    }

    func testLoadsUSDSceneAssetAndCanAddToScene() throws {
        let loader = ModelIOSceneAssetLoader()
        let asset = makeInMemoryModelIOAsset()
        let sourceURL = URL(fileURLWithPath: "/tmp/modelio_fixture.usdz")

        let sceneAsset = try loader.makeSceneAsset(from: asset, sourceURL: sourceURL)

        XCTAssertEqual(sceneAsset.nodes.count, 1)
        let nodeAsset = try XCTUnwrap(sceneAsset.nodes.first)
        XCTAssertEqual(nodeAsset.name, "Fixture Box")
        XCTAssertEqual(nodeAsset.position.x, 1, accuracy: 0.001)
        XCTAssertEqual(nodeAsset.position.y, 2, accuracy: 0.001)
        XCTAssertEqual(nodeAsset.position.z, 3, accuracy: 0.001)

        let mesh = try XCTUnwrap(nodeAsset.mesh)
        XCTAssertEqual(mesh.vertices.count, 24)
        XCTAssertEqual(mesh.indices.count, 36)

        guard case .basic(let material) = try XCTUnwrap(nodeAsset.material) else {
            return XCTFail("Expected ModelIO color material to import as a basic material")
        }
        XCTAssertEqual(material.color.x, 0.2, accuracy: 0.01)
        XCTAssertEqual(material.color.y, 0.3, accuracy: 0.01)
        XCTAssertEqual(material.color.z, 0.8, accuracy: 0.01)
        XCTAssertEqual(material.roughness, 0.65, accuracy: 0.001)
        XCTAssertEqual(material.clearcoat, 0.4, accuracy: 0.001)
        XCTAssertEqual(material.clearcoatRoughness, 0.25, accuracy: 0.001)
        XCTAssertEqual(material.sheen, 0.35, accuracy: 0.001)
        XCTAssertEqual(material.sheenTint.x, 0.6, accuracy: 0.001)
        XCTAssertEqual(material.sheenTint.y, 0.65, accuracy: 0.001)
        XCTAssertEqual(material.sheenTint.z, 0.9, accuracy: 0.001)
        XCTAssertEqual(material.anisotropy, 0.7, accuracy: 0.001)
        XCTAssertEqual(material.anisotropyRotation, Float.pi * 0.5, accuracy: 0.001)
        XCTAssertEqual(material.transmission, 0.75, accuracy: 0.001)
        XCTAssertEqual(material.ior, 1.33, accuracy: 0.001)
        XCTAssertEqual(material.subsurface, 0.25, accuracy: 0.001)

        let scene = Scene()
        let nodes = scene.addSceneAsset(sceneAsset)
        XCTAssertEqual(nodes.count, 1)
        let component = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self))
        XCTAssertEqual(component.mesh.vertices.count, 24)
        XCTAssertEqual(component.mesh.indices.count, 36)
    }

    func testStableMeshIdentityAcrossRepeatedLoads() throws {
        let loader = ModelIOSceneAssetLoader()
        let asset = makeInMemoryModelIOAsset()
        let sourceURL = URL(fileURLWithPath: "/tmp/modelio_fixture.usdz")

        let first = try loader.makeSceneAsset(from: asset, sourceURL: sourceURL)
        let second = try loader.makeSceneAsset(from: asset, sourceURL: sourceURL)

        XCTAssertEqual(first.nodes.first?.mesh?.id, second.nodes.first?.mesh?.id)
    }

    func testInvalidUSDZReportsActionableError() throws {
        let directory = try makeTemporaryDirectory()
        let invalidURL = directory.appendingPathComponent("broken.usdz")
        try Data("not a usdz package".utf8).write(to: invalidURL)
        let loader = ModelIOSceneAssetLoader()

        do {
            _ = try loader.loadSceneAsset(at: invalidURL)
            XCTFail("Expected invalid USDZ to fail")
        } catch {
            let description = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            XCTAssertTrue(description.contains("broken.usdz"), description)
            XCTAssertFalse(description.isEmpty)
        }
    }

    private func makeInMemoryModelIOAsset() -> MDLAsset {
        let allocator = MDLMeshBufferDataAllocator()
        let mesh = MDLMesh(
            boxWithExtent: SIMD3<Float>(1, 1, 1),
            segments: SIMD3<UInt32>(1, 1, 1),
            inwardNormals: false,
            geometryType: .triangles,
            allocator: allocator
        )
        mesh.name = "Fixture Box"
        let transform = MDLTransform()
        transform.translation = SIMD3<Float>(1, 2, 3)
        mesh.transform = transform

        let material = MDLMaterial(name: "Fixture Blue", scatteringFunction: MDLScatteringFunction())
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        let baseColor = CGColor(colorSpace: colorSpace, components: [0.2, 0.3, 0.8, 1])!
        material.setProperty(MDLMaterialProperty(
            name: "baseColor",
            semantic: .baseColor,
            color: baseColor
        ))
        material.setProperty(MDLMaterialProperty(name: "roughness", semantic: .roughness, float: 0.65))
        material.setProperty(MDLMaterialProperty(name: "clearcoat", semantic: .clearcoat, float: 0.4))
        material.setProperty(MDLMaterialProperty(name: "clearcoatGloss", semantic: .clearcoatGloss, float: 0.75))
        material.setProperty(MDLMaterialProperty(name: "sheen", semantic: .sheen, float: 0.35))
        material.setProperty(MDLMaterialProperty(name: "sheenTint", semantic: .sheenTint, float: 0.5))
        material.setProperty(MDLMaterialProperty(name: "anisotropic", semantic: .anisotropic, float: 0.7))
        material.setProperty(MDLMaterialProperty(name: "anisotropicRotation", semantic: .anisotropicRotation, float: 0.25))
        material.setProperty(MDLMaterialProperty(name: "opacity", semantic: .opacity, float: 0.25))
        material.setProperty(MDLMaterialProperty(name: "ior", semantic: .materialIndexOfRefraction, float: 1.33))
        material.setProperty(MDLMaterialProperty(name: "subsurface", semantic: .subsurface, float: 0.25))
        for case let submesh as MDLSubmesh in mesh.submeshes ?? [] {
            submesh.material = material
        }

        let asset = MDLAsset(bufferAllocator: allocator)
        asset.add(mesh)
        return asset
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = URL(fileURLWithPath: "/private/tmp", isDirectory: true)
            .appendingPathComponent("ModelIOSceneAssetLoaderTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private static let triangleOBJ = """
    o Triangle
    v 0 0 0
    v 1 0 0
    v 0 1 0
    vt 0 0
    vt 1 0
    vt 0 1
    vn 0 0 1
    f 1/1/1 2/2/1 3/3/1
    """
}
