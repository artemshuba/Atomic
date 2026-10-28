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

    /// ModelIO reports USD `inputs:file` references as strings it has already resolved against the
    /// layer (absolute paths or `file:` URLs); only genuinely relative strings anchor at the model's
    /// folder. Appending an absolute path to the folder produced `<folder>/Users/...` and lost textures.
    func testStringTextureReferencesResolveAbsoluteAndRelativePaths() throws {
        let loader = ModelIOSceneAssetLoader()
        let asset = makeBoxAsset { material in
            material.setProperty(MDLMaterialProperty(
                name: "baseColor", semantic: .baseColor, string: "/abs/textures/albedo.png"
            ))
            material.setProperty(MDLMaterialProperty(
                name: "normal", semantic: .tangentSpaceNormal, string: "textures/normal.png"
            ))
            material.setProperty(MDLMaterialProperty(
                name: "roughness", semantic: .roughness, string: "file:///abs/textures/roughness.png"
            ))
        }
        let sourceURL = URL(fileURLWithPath: "/tmp/models/fixture.usdc")

        let sceneAsset = try loader.makeSceneAsset(from: asset, sourceURL: sourceURL)

        guard case .textured(let material) = try XCTUnwrap(sceneAsset.nodes.first?.material) else {
            return XCTFail("Expected string texture references to import as a textured material")
        }
        XCTAssertEqual(
            material.diffuseTexture,
            TextureReference.file(URL(fileURLWithPath: "/abs/textures/albedo.png"), colorEncoding: .sRGB)
        )
        XCTAssertEqual(
            material.normalTexture,
            TextureReference.file(URL(fileURLWithPath: "/tmp/models/textures/normal.png"), colorEncoding: .linear)
        )
        XCTAssertEqual(
            material.roughnessTexture,
            TextureReference.file(URL(fileURLWithPath: "/abs/textures/roughness.png"), colorEncoding: .linear)
        )
    }

    /// A metallic-roughness image reported for both the roughness and the metallic semantic is the
    /// packed G/B layout whose channel selection ModelIO dropped; it must be imported through the ORM
    /// slot (with occlusion strength off, since R is not an authored AO map) rather than sampled as
    /// two `.r` grayscale maps. Distinct files keep the separate slots.
    func testSharedMetallicRoughnessTextureImportsAsPackedORM() throws {
        let loader = ModelIOSceneAssetLoader()
        let sourceURL = URL(fileURLWithPath: "/tmp/models/fixture.usdc")

        let packed = makeBoxAsset { material in
            material.setProperty(MDLMaterialProperty(name: "roughness", semantic: .roughness, string: "/abs/textures/mr.png"))
            material.setProperty(MDLMaterialProperty(name: "metallic", semantic: .metallic, string: "/abs/textures/mr.png"))
        }
        guard case .textured(let orm) = try XCTUnwrap(
            try loader.makeSceneAsset(from: packed, sourceURL: sourceURL).nodes.first?.material
        ) else {
            return XCTFail("Expected a textured material")
        }
        XCTAssertEqual(
            orm.occlusionRoughnessMetallicTexture,
            TextureReference.file(URL(fileURLWithPath: "/abs/textures/mr.png"), colorEncoding: .linear)
        )
        XCTAssertNil(orm.roughnessTexture)
        XCTAssertNil(orm.metallicTexture)
        XCTAssertEqual(orm.textureFactors.ambientOcclusionStrength, 0)

        let separate = makeBoxAsset { material in
            material.setProperty(MDLMaterialProperty(name: "roughness", semantic: .roughness, string: "/abs/textures/roughness.png"))
            material.setProperty(MDLMaterialProperty(name: "metallic", semantic: .metallic, string: "/abs/textures/metallic.png"))
        }
        guard case .textured(let split) = try XCTUnwrap(
            try loader.makeSceneAsset(from: separate, sourceURL: sourceURL).nodes.first?.material
        ) else {
            return XCTFail("Expected a textured material")
        }
        XCTAssertNil(split.occlusionRoughnessMetallicTexture)
        XCTAssertNotNil(split.roughnessTexture)
        XCTAssertNotNil(split.metallicTexture)
        XCTAssertEqual(split.textureFactors.ambientOcclusionStrength, 1)
    }

    /// ModelIO materialises `.specular` as a `.float` `0` on every USD material that does not author
    /// one (UsdPreviewSurface has no scalar specular input). That placeholder must keep the engine's
    /// default dielectric specular rather than switching reflections off; authored values still win.
    func testUnauthoredZeroSpecularKeepsDefaultStrength() throws {
        let loader = ModelIOSceneAssetLoader()
        let sourceURL = URL(fileURLWithPath: "/tmp/models/fixture.usdc")

        let placeholder = makeBoxAsset { material in
            material.setProperty(MDLMaterialProperty(name: "specular", semantic: .specular, float: 0))
        }
        guard case .basic(let defaulted) = try XCTUnwrap(
            try loader.makeSceneAsset(from: placeholder, sourceURL: sourceURL).nodes.first?.material
        ) else {
            return XCTFail("Expected a basic material")
        }
        XCTAssertEqual(defaulted.specularStrength, 0.5, accuracy: 0.001)

        let authored = makeBoxAsset { material in
            material.setProperty(MDLMaterialProperty(name: "specular", semantic: .specular, float: 0.3))
        }
        guard case .basic(let kept) = try XCTUnwrap(
            try loader.makeSceneAsset(from: authored, sourceURL: sourceURL).nodes.first?.material
        ) else {
            return XCTFail("Expected a basic material")
        }
        XCTAssertEqual(kept.specularStrength, 0.3, accuracy: 0.001)
    }

    /// ModelIO shares one vertex buffer across a mesh's material submeshes. Each split `MeshAsset`
    /// must carry only the vertices its own indices reference (remapped), not the whole buffer —
    /// otherwise mesh memory scales with the submesh count.
    func testMultiSubmeshMeshesCompactVerticesPerSubmesh() throws {
        let loader = ModelIOSceneAssetLoader()
        let asset = makeTwoSubmeshBoxAsset()
        let sourceURL = URL(fileURLWithPath: "/tmp/models/fixture.usdc")

        let sceneAsset = try loader.makeSceneAsset(from: asset, sourceURL: sourceURL)

        let root = try XCTUnwrap(sceneAsset.nodes.first)
        let meshes = root.children.compactMap(\.mesh)
        XCTAssertEqual(meshes.count, 2)
        // A unit box has 24 vertices and 36 indices; each half references 3 faces = 12 vertices.
        for mesh in meshes {
            XCTAssertEqual(mesh.vertices.count, 12)
            XCTAssertEqual(mesh.indices.count, 18)
            XCTAssertTrue(mesh.indices.allSatisfy { Int($0) < mesh.vertices.count })
        }
        XCTAssertEqual(meshes.reduce(0) { $0 + $1.indices.count } / 3, 12)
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

    /// One-material unit box whose `MDLMaterial` is configured by the caller.
    private func makeBoxAsset(configure: (MDLMaterial) -> Void) -> MDLAsset {
        let allocator = MDLMeshBufferDataAllocator()
        let mesh = MDLMesh(
            boxWithExtent: SIMD3<Float>(1, 1, 1),
            segments: SIMD3<UInt32>(1, 1, 1),
            inwardNormals: false,
            geometryType: .triangles,
            allocator: allocator
        )
        mesh.name = "Fixture Box"
        let material = MDLMaterial(name: "Fixture Material", scatteringFunction: MDLScatteringFunction())
        configure(material)
        for case let submesh as MDLSubmesh in mesh.submeshes ?? [] {
            submesh.material = material
        }
        let asset = MDLAsset(bufferAllocator: allocator)
        asset.add(mesh)
        return asset
    }

    /// Unit box whose single index buffer is split into two material submeshes over the same
    /// vertex buffer, the layout ModelIO produces for multi-material USD/OBJ meshes.
    private func makeTwoSubmeshBoxAsset() -> MDLAsset {
        let allocator = MDLMeshBufferDataAllocator()
        let mesh = MDLMesh(
            boxWithExtent: SIMD3<Float>(1, 1, 1),
            segments: SIMD3<UInt32>(1, 1, 1),
            inwardNormals: false,
            geometryType: .triangles,
            allocator: allocator
        )
        mesh.name = "Split Box"
        let original = mesh.submeshes![0] as! MDLSubmesh
        let map = original.indexBuffer.map()
        var indices: [UInt32] = []
        switch original.indexType {
        case .uInt16:
            let pointer = map.bytes.assumingMemoryBound(to: UInt16.self)
            indices = (0..<original.indexCount).map { UInt32(pointer[$0]) }
        case .uInt32:
            let pointer = map.bytes.assumingMemoryBound(to: UInt32.self)
            indices = (0..<original.indexCount).map { pointer[$0] }
        default:
            XCTFail("Unexpected box index type \(original.indexType.rawValue)")
        }
        let half = indices.count / 2
        let submeshes = [Array(indices[..<half]), Array(indices[half...])].enumerated().map { index, part in
            let data = part.withUnsafeBufferPointer { Data(buffer: $0) }
            let buffer = allocator.newBuffer(with: data, type: .index)
            let material = MDLMaterial(name: "Material \(index)", scatteringFunction: MDLScatteringFunction())
            return MDLSubmesh(
                name: "Part \(index)",
                indexBuffer: buffer,
                indexCount: part.count,
                indexType: .uInt32,
                geometryType: .triangles,
                material: material
            )
        }
        mesh.submeshes = NSMutableArray(array: submeshes)
        let asset = MDLAsset(bufferAllocator: allocator)
        asset.add(mesh)
        return asset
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

    func testImportFlipsBottomLeftTextureCoordinatesToTopLeftOrigin() throws {
        let directory = try makeTemporaryDirectory()
        let objURL = directory.appendingPathComponent("triangle.obj")
        try Data(Self.triangleOBJ.utf8).write(to: objURL)
        let loader = ModelIOSceneAssetLoader()

        let sceneAsset = try loader.loadSceneAsset(at: objURL)

        // OBJ `vt` (like USD `st`) is bottom-left based: (0,0), (1,0), (0,1). Atomic samples textures with
        // v = 0 at the top of the image, so the imported coordinates must be mirrored in v: (0,1), (1,1), (0,0).
        let vertices = try XCTUnwrap(firstMeshVertices(in: sceneAsset.nodes))
        let imported = Set(vertices.map { "\(Int(round($0.uv.x * 10))),\(Int(round($0.uv.y * 10)))" })
        XCTAssertEqual(imported, ["0,10", "10,10", "0,0"])

        // Tiled coordinates keep their period; only the orientation changes.
        let tiled = ModelIOSceneAssetLoader.flippedTextureCoordinate(Vector2(0.25, 2.5))
        XCTAssertEqual(tiled.x, 0.25, accuracy: 0.0001)
        XCTAssertEqual(tiled.y, -1.5, accuracy: 0.0001)
    }

    private func firstMeshVertices(in nodes: [SceneNodeAsset]) -> [Vertex]? {
        for node in nodes {
            if let mesh = node.mesh { return mesh.vertices }
            if let vertices = firstMeshVertices(in: node.children) { return vertices }
        }
        return nil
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
