import XCTest
@testable import AtomicBase

@MainActor
final class ObjectIndexMaintenanceTests: XCTestCase {
    func testWarmMovesAndTeleportsDoNotMaintainUnusedTree() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero, far: 100_000)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.cube()
        let nodes = (0..<32).map { scene.addMesh(name: "Cube \($0)", mesh: mesh,
                                               position: Vector3(Float($0 % 8), Float($0 / 8), 0)) }
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = true
        _ = collector.collect(scene: scene, camera: camera)
        for position in [Vector3(1, 2, 3), Vector3(50_000, 50_000, 50_000)] {
            nodes[0].position = position
            let result = collector.collect(scene: scene, camera: camera)
            XCTAssertEqual(result.indexEntriesUpdated, 1)
            XCTAssertEqual(result.indexRebuildCount, 0, "Unused tree quality must not force a content rebuild")
            XCTAssertEqual(result.indexRefitCount, 0, "The production collector never queries the object tree")
            XCTAssertEqual(result.sceneItems.count, 32)
            let moved = try XCTUnwrap(result.sceneItems.first { $0.node === nodes[0] })
            XCTAssertEqual(moved.worldMatrix[0, 3], position.x)
            XCTAssertEqual(moved.worldMatrix[1, 3], position.y)
            XCTAssertEqual(moved.worldMatrix[2, 3], position.z)
        }
    }

    func testFlatIndexPreservesOrderedVisibleShadowAndPreCullSetsAcrossEdits() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero, fov: 60, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        var mesh = Primitives.cube()
        let material = BasicMaterial()
        let nodes = (0..<24).map { i in
            scene.addMesh(name: "Cube \(i)", mesh: mesh, material: material,
                          position: Vector3(Float(i % 6) - 3, Float(i / 6) - 2, 0))
        }
        let offscreen = scene.addMesh(name: "Offscreen caster", mesh: mesh, material: material,
                                      position: Vector3(0, 0, 80))
        let indexed = SceneRenderCollector()
        indexed.useSpatialIndex = true
        indexed.collectsSceneItems = true
        let reference = SceneRenderCollector()
        reference.useSpatialIndex = false
        reference.collectsSceneItems = true
        func compare(_ actual: [RenderItem], _ expected: [RenderItem], phase: Int) {
            XCTAssertEqual(actual.map { ObjectIdentifier($0.node) }, expected.map { ObjectIdentifier($0.node) },
                           "ordered membership in phase \(phase)")
            for (a, b) in zip(actual, expected) {
                XCTAssertEqual(a.mesh.id, b.mesh.id)
                XCTAssertEqual(a.mesh.contentVersion, b.mesh.contentVersion)
                XCTAssertEqual(a.worldMatrix.m, b.worldMatrix.m)
                XCTAssertEqual(a.worldBounds, b.worldBounds)
                XCTAssertEqual(a.traversalIndex, b.traversalIndex)
                XCTAssertEqual(a.renderLayer, b.renderLayer)
            }
        }
        for phase in 0..<7 {
            switch phase {
            case 1: nodes[0].position = Vector3(0, 0, 80)
            case 2: for node in nodes { node.position.x += 4 }
            case 3: nodes[1].position = Vector3(50_000, 50_000, 50_000)
            case 4: nodes[2].getComponent(MeshComponent.self)?.boundsPadding = 2
            case 5:
                mesh.mutateVertices { vertices in
                    for i in vertices.indices { vertices[i].position.y *= 2 }
                }
                for node in nodes { node.getComponent(MeshComponent.self)?.mesh = mesh }
            case 6: nodes[3].isVisible = false
            default: break
            }
            let a = indexed.collect(scene: scene, camera: camera)
            let b = reference.collect(scene: scene, camera: camera)
            compare(a.renderItems, b.renderItems, phase: phase)
            compare(a.shadowItems, b.shadowItems, phase: phase)
            compare(a.sceneItems, b.sceneItems, phase: phase)
            XCTAssertFalse(a.renderItems.contains { $0.node === offscreen })
            XCTAssertTrue(a.shadowItems.contains { $0.node === offscreen })
            XCTAssertTrue(a.sceneItems.contains { $0.node === offscreen })
            XCTAssertEqual(a.sceneTriangleCount, b.sceneTriangleCount)
            XCTAssertEqual(a.culledMeshCount, b.culledMeshCount)
            XCTAssertEqual(a.indexRefitCount, 0)
            XCTAssertEqual(a.indexRebuildCount, phase == 0 || phase == 6 ? 1 : 0)
        }
    }

}
