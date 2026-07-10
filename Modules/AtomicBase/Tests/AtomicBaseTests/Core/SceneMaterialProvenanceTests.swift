import MetalKit
import XCTest
@testable import AtomicBase

/// Verifies that scene loading records material-asset provenance (`material.asset`) onto the loaded
/// ``SceneNodeAsset`` DTO and, after assembly, onto the live ``Node`` via
/// ``SceneNodeMaterialReferenceComponent`` — so a host can restore the asset linkage without re-parsing
/// the scene document. Inline materials must carry no reference.
@MainActor
final class SceneMaterialProvenanceTests: XCTestCase {
    func testLoaderRecordsAssetReferenceOnNodesAndMeshes() async throws {
        let directory = try makeTemporaryDirectory()
        let materialURL = directory.appendingPathComponent("Shared.amaterial")
        try JSONEncoder().encode(AtomicMaterialAssetDocument(color: [0.2, 0.4, 0.6], roughness: 0.3))
            .write(to: materialURL)
        let sceneURL = directory.appendingPathComponent("provenance.ascene")
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let asset = try await loadSceneAsset(at: sceneURL, in: directory)

        // Top-level mesh carries the reference; the inline node does not.
        let referencedMesh = try XCTUnwrap(asset.meshes.first { $0.name == "ReferencedMesh" })
        XCTAssertEqual(referencedMesh.materialAssetReference, "Shared.amaterial")

        let referencedNode = try XCTUnwrap(asset.nodes.first { $0.name == "ReferencedNode" })
        XCTAssertEqual(referencedNode.materialAssetReference, "Shared.amaterial")

        let inlineNode = try XCTUnwrap(asset.nodes.first { $0.name == "InlineNode" })
        XCTAssertNil(inlineNode.materialAssetReference)

        let nestedChild = try XCTUnwrap(referencedNode.children.first { $0.name == "NestedReferenced" })
        XCTAssertEqual(nestedChild.materialAssetReference, "Shared.amaterial")
    }

    func testAssemblyAttachesProvenanceComponentToLiveNodes() async throws {
        let directory = try makeTemporaryDirectory()
        let materialURL = directory.appendingPathComponent("Shared.amaterial")
        try JSONEncoder().encode(AtomicMaterialAssetDocument(color: [0.2, 0.4, 0.6], roughness: 0.3))
            .write(to: materialURL)
        let sceneURL = directory.appendingPathComponent("provenance.ascene")
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let asset = try await loadSceneAsset(at: sceneURL, in: directory)
        let scene = Scene()
        scene.addSceneAsset(asset)

        let referencedNode = try XCTUnwrap(node(named: "ReferencedNode", under: scene.root))
        XCTAssertEqual(referencedNode.materialAssetReference, "Shared.amaterial")

        let inlineNode = try XCTUnwrap(node(named: "InlineNode", under: scene.root))
        XCTAssertNil(inlineNode.materialAssetReference)

        let nestedChild = try XCTUnwrap(node(named: "NestedReferenced", under: scene.root))
        XCTAssertEqual(nestedChild.materialAssetReference, "Shared.amaterial")

        let referencedMesh = try XCTUnwrap(node(named: "ReferencedMesh", under: scene.root))
        XCTAssertEqual(referencedMesh.materialAssetReference, "Shared.amaterial")
    }

    func testNodeMaterialAssetReferenceSetterRoundTrips() {
        let node = Node(name: "n")
        XCTAssertNil(node.materialAssetReference)

        node.setMaterialAssetReference("Materials/x.amaterial")
        XCTAssertEqual(node.materialAssetReference, "Materials/x.amaterial")

        node.setMaterialAssetReference("Materials/y.amaterial")
        XCTAssertEqual(node.materialAssetReference, "Materials/y.amaterial")

        node.setMaterialAssetReference(nil)
        XCTAssertNil(node.materialAssetReference)
        XCTAssertNil(node.getComponent(SceneNodeMaterialReferenceComponent.self))
    }

    // MARK: - Helpers

    private func node(named name: String, under root: Node) -> Node? {
        if root.name == name { return root }
        for child in root.children {
            if let found = node(named: name, under: child) { return found }
        }
        return nil
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func loadSceneAsset(at sceneURL: URL, in directory: URL) async throws -> SceneAsset {
        let renderer = try XCTUnwrap(ProvenanceStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicMaterialAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )
        return try await runtime.loadSceneAsset(at: sceneURL)
    }

    private static let sceneJSON = """
    {
      "version": 1,
      "meshes": [
        {
          "name": "ReferencedMesh",
          "procedural": { "type": "cube" },
          "material": { "asset": "Shared.amaterial" }
        }
      ],
      "nodes": [
        {
          "name": "ReferencedNode",
          "procedural": { "type": "cube" },
          "material": { "asset": "Shared.amaterial" },
          "children": [
            {
              "name": "NestedReferenced",
              "procedural": { "type": "cube" },
              "material": { "asset": "Shared.amaterial" }
            }
          ]
        },
        {
          "name": "InlineNode",
          "procedural": { "type": "cube" },
          "material": { "type": "basic", "color": [1, 0, 0] }
        }
      ]
    }
    """
}

@MainActor
private final class ProvenanceStubRenderer: Renderer {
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
