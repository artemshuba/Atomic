import XCTest
@testable import AtomicBase

@MainActor
final class SceneAssetAssemblyTests: XCTestCase {
    func testAddsMeshAssetToScene() throws {
        let scene = Scene()
        let meshAsset = MeshAsset(mesh: Primitives.triangle())
        let material = MaterialAsset.basic(
            BasicMaterialDescriptor(
                color: Vector3(0.2, 0.4, 0.6),
                lightingEnabled: false
            )
        )

        let node = scene.addMesh(
            name: "Loaded Triangle",
            meshAsset: meshAsset,
            material: material,
            position: Vector3(1, 2, 3),
            rotation: Vector3(0.1, 0.2, 0.3),
            scale: Vector3(2, 3, 4)
        )

        XCTAssertTrue(scene.root.children.contains { $0 === node })
        XCTAssertEqual(node.name, "Loaded Triangle")
        XCTAssertEqual(node.position.x, 1)
        XCTAssertEqual(node.position.y, 2)
        XCTAssertEqual(node.position.z, 3)
        XCTAssertEqual(node.rotation.x, 0.1)
        XCTAssertEqual(node.scale.z, 4)

        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))
        XCTAssertEqual(meshComponent.mesh.vertices.count, meshAsset.vertices.count)
        XCTAssertEqual(meshComponent.mesh.indices, meshAsset.indices)

        let basicMaterial = try XCTUnwrap(meshComponent.material as? BasicMaterial)
        XCTAssertEqual(basicMaterial.color.x, 0.2)
        XCTAssertEqual(basicMaterial.color.y, 0.4)
        XCTAssertEqual(basicMaterial.color.z, 0.6)
        XCTAssertFalse(basicMaterial.lightingEnabled)
    }

    func testAddsSceneAssetMeshesUnderParentNode() throws {
        let scene = Scene()
        let parent = Node(name: "Imported Model")
        scene.root.addChild(parent)

        let asset = SceneAsset(
            environment: SceneEnvironment(
                background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
                ambientLight: .color(Vector3(0.04, 0.05, 0.06))
            ),
            meshes: [
            SceneMeshAsset(
                name: "Body",
                mesh: MeshAsset(mesh: Primitives.triangle()),
                material: .basic(BasicMaterialDescriptor(color: Vector3(1, 0, 0))),
                position: Vector3(1, 0, 0)
            ),
            SceneMeshAsset(
                name: "Detail",
                mesh: MeshAsset(mesh: Primitives.triangle()),
                material: .basic(BasicMaterialDescriptor(color: Vector3(0, 1, 0))),
                position: Vector3(0, 1, 0)
            )
        ])

        let nodes = scene.addSceneAsset(asset, parent: parent)

        XCTAssertEqual(scene.environment, asset.environment)
        XCTAssertEqual(nodes.count, 2)
        XCTAssertEqual(parent.children.count, 2)
        XCTAssertTrue(parent.children.contains { $0 === nodes[0] })
        XCTAssertTrue(parent.children.contains { $0 === nodes[1] })
        XCTAssertEqual(nodes[0].name, "Body")
        XCTAssertEqual(nodes[1].name, "Detail")
        XCTAssertEqual(nodes[0].position.x, 1)
        XCTAssertEqual(nodes[1].position.y, 1)

        let bodyMaterial = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self)?.material as? BasicMaterial)
        let detailMaterial = try XCTUnwrap(nodes[1].getComponent(MeshComponent.self)?.material as? BasicMaterial)
        XCTAssertEqual(bodyMaterial.color.x, 1)
        XCTAssertEqual(detailMaterial.color.y, 1)
    }
}
