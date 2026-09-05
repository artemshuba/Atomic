import XCTest
@testable import AtomicBase

@MainActor
final class ConservativeBoundsRegressionTests: XCTestCase {
    private func scene() throws -> (Scene, CameraComponent, MeshComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let node = scene.addMesh(name: "Displaced", mesh: Primitives.cube(), position: Vector3(20, 0, 0))
        return (scene, try XCTUnwrap(cameraNode.getComponent(CameraComponent.self)),
                try XCTUnwrap(node.getComponent(MeshComponent.self)))
    }

    func testPaddingExpansionAndContractionAgreeAcrossCollectionPaths() throws {
        for indexed in [false, true] {
            for cachedEmission in [false, true] {
                let (scene, camera, component) = try scene()
                let collector = SceneRenderCollector()
                collector.useSpatialIndex = indexed
                collector.usesIndexEmissionCache = cachedEmission
                XCTAssertTrue(collector.collect(scene: scene, camera: camera).renderItems.isEmpty)
                let generation = component.mesh.contentVersion
                for padding: Float in [20, 0, 20, -2] {
                    component.boundsPadding = padding
                    let current = collector.collect(scene: scene, camera: camera)
                    let expectedCount = padding > 0 ? 1 : 0
                    XCTAssertEqual(current.renderItems.count, expectedCount)
                    let cold = SceneRenderCollector()
                    cold.useSpatialIndex = indexed
                    XCTAssertEqual(cold.collect(scene: scene, camera: camera).renderItems.count, expectedCount)
                    XCTAssertEqual(component.mesh.contentVersion, generation)
                    XCTAssertEqual(component.boundsPadding, max(0, padding))
                }
            }
        }
    }

    func testPaddingUpdatesOnlyItsEntryAndFreezesSnapshotBounds() throws {
        let (scene, camera, component) = try scene()
        let node = try XCTUnwrap(component.node)
        node.position = .zero
        scene.addMesh(name: "Unchanged", mesh: Primitives.cube(), position: Vector3(3, 0, 0))
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        let before = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera), camera: camera)
        component.boundsPadding = 0.25
        let submission = collector.collect(scene: scene, camera: camera)
        let item = try XCTUnwrap(submission.renderItems.first { $0.node === node })
        XCTAssertEqual(item.worldBounds, AxisAlignedBoundingBox(min: Vector3(-0.75, -0.75, -0.75),
                                                               max: Vector3(0.75, 0.75, 0.75)))
        XCTAssertEqual(submission.indexEntriesUpdated, 1)
        XCTAssertEqual(submission.indexRebuildCount, 0)
        XCTAssertEqual(submission.indexRefitCount, 1)
        let old = try XCTUnwrap(before.visibleItems.first { $0.nodeName == "Displaced" })
        XCTAssertEqual(old.worldBounds, AxisAlignedBoundingBox(min: Vector3(-0.5, -0.5, -0.5),
                                                              max: Vector3(0.5, 0.5, 0.5)))
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit)
    }

    func testPaddingMeshAndAncestorChangesPreserveWarmColdParity() throws {
        let (scene, camera, component) = try scene()
        let node = try XCTUnwrap(component.node)
        node.position = .zero
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        _ = collector.collect(scene: scene, camera: camera)
        component.boundsPadding = 0.5
        node.scale = Vector3(2, 3, 4)
        scene.root.position = Vector3(1, 2, 0)
        component.mesh.mutateVertices { vertices in
            for i in vertices.indices { vertices[i].position.x += 0.5 }
        }
        let item = try XCTUnwrap(collector.collect(scene: scene, camera: camera).renderItems.first)
        XCTAssertEqual(item.worldBounds, AxisAlignedBoundingBox(min: Vector3(0, -1, -4), max: Vector3(4, 5, 4)))
        let cold = SceneRenderCollector()
        XCTAssertEqual(cold.collect(scene: scene, camera: camera).renderItems.first?.worldBounds, item.worldBounds)
        component.boundsPadding = 0
        let next = try XCTUnwrap(collector.collect(scene: scene, camera: camera).renderItems.first)
        XCTAssertEqual(next.worldBounds, AxisAlignedBoundingBox(min: Vector3(1, 0.5, -2), max: Vector3(3, 3.5, 2)))
    }
}
