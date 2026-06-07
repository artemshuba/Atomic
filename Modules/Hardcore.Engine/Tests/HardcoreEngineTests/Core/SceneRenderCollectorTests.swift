import XCTest
@testable import HardcoreEngine

final class SceneRenderCollectorTests: XCTestCase {
    @MainActor
    func testCollectsVisibleRenderItemsAndSceneGeometryStats() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let visibleMesh = Primitives.cube()
        let culledMesh = Primitives.cube()
        let material = BasicMaterial(color: Vector3(0.2, 0.4, 0.6))
        let visibleNode = scene.addMesh(name: "Visible", mesh: visibleMesh, material: material, position: Vector3(0, 0, 0))
        scene.addMesh(name: "Culled", mesh: culledMesh, position: Vector3(50, 0, 0))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.visitedNodeCount, 4)
        XCTAssertEqual(submission.renderItems.count, 1)
        XCTAssertTrue(submission.renderItems[0].node === visibleNode)
        XCTAssertEqual(submission.renderItems[0].mesh.id, visibleMesh.id)
        XCTAssertTrue((submission.renderItems[0].material as? BasicMaterial) === material)
        XCTAssertEqual(submission.culledMeshCount, 1)
        XCTAssertEqual(submission.activeMeshIDs, Set([visibleMesh.id, culledMesh.id]))
        XCTAssertEqual(submission.sceneVertexCount, visibleMesh.vertices.count + culledMesh.vertices.count)
        XCTAssertEqual(submission.sceneTriangleCount, visibleMesh.indices.count / 3 + culledMesh.indices.count / 3)
    }

    @MainActor
    func testRenderItemStoresCachedWorldTransformAndBounds() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(
            name: "Scaled",
            mesh: Primitives.cube(size: 2),
            position: Vector3(1, 2, 0),
            scale: Vector3(2, 1, 1)
        )

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let item = try XCTUnwrap(submission.renderItems.first)
        let bounds = try XCTUnwrap(item.worldBounds)
        let transformedOrigin = item.worldMatrix * Vector4(0, 0, 0, 1)

        XCTAssertTrue(item.node === node)
        XCTAssertEqual(Vector3(transformedOrigin.x, transformedOrigin.y, transformedOrigin.z), Vector3(1, 2, 0))
        XCTAssertEqual(bounds.min, Vector3(-1, 1, -1))
        XCTAssertEqual(bounds.max, Vector3(3, 3, 1))
    }

    @MainActor
    func testCollectsAmbientAndLimitedDirectLights() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addLight(type: .ambient, color: Vector3(1, 0.25, 0), intensity: 2)
        scene.addLight(name: "Point A", type: .point, color: Vector3(1, 0, 0), intensity: 1, position: Vector3(1, 2, 3))
        scene.addLight(name: "Point B", type: .point, color: Vector3(0, 1, 0), intensity: 2, position: Vector3(4, 5, 6))
        scene.addLight(name: "Point C", type: .point, color: Vector3(0, 0, 1), intensity: 3, position: Vector3(7, 8, 9))

        let submission = SceneRenderCollector(maxLights: 2).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, 2)
        XCTAssertEqual(submission.ambientLight, Vector3(1, 0.58, 0.08))
        XCTAssertEqual(submission.lights[0].position, Vector3(7, 8, 9))
        XCTAssertEqual(submission.lights[0].intensity, 3)
        XCTAssertEqual(submission.lights[1].position, Vector3(4, 5, 6))
        XCTAssertEqual(submission.lights[1].intensity, 2)
    }
}
