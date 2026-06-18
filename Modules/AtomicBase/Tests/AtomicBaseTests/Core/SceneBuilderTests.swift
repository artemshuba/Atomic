import XCTest
@testable import AtomicBase

final class SceneBuilderTests: XCTestCase {
    @MainActor
    func testAddCameraSetsActiveCamera() {
        let scene = Scene()

        let camera = scene.addCamera(position: Vector3(1, 2, 3), fov: 70)

        XCTAssertTrue(scene.activeCamera === camera)
        XCTAssertTrue(camera.parent === scene.root)
        XCTAssertEqual(camera.position.x, 1, accuracy: 0.001)
        XCTAssertEqual(camera.getComponent(CameraComponent.self)?.fov ?? 0, 70, accuracy: 0.001)
    }

    @MainActor
    func testAddCameraCanLookAtTarget() {
        let scene = Scene()

        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))

        XCTAssertEqual(camera.forward.x, 0, accuracy: 0.001)
        XCTAssertEqual(camera.forward.y, 0, accuracy: 0.001)
        XCTAssertEqual(camera.forward.z, -1, accuracy: 0.001)
    }

    @MainActor
    func testAddMeshAttachesMeshComponent() {
        let scene = Scene()
        let material = BasicMaterial(color: Vector3(0.4, 0.5, 0.6))

        let node = scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(),
            material: material,
            position: Vector3(0, 1, 0)
        )

        XCTAssertTrue(node.parent === scene.root)
        XCTAssertNotNil(node.getComponent(MeshComponent.self))
        XCTAssertEqual(node.position.y, 1, accuracy: 0.001)
        XCTAssertEqual(node.getComponent(MeshComponent.self)?.renderLayer, .main)
    }

    @MainActor
    func testAddMeshCanPlaceMeshInBackgroundRenderLayer() throws {
        let scene = Scene()

        let node = scene.addMesh(
            name: "Ground",
            mesh: Primitives.plane(),
            isSelectable: false,
            castsShadows: false,
            renderLayer: .background
        )

        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))
        XCTAssertEqual(meshComponent.renderLayer, .background)
        XCTAssertFalse(meshComponent.isSelectable)
        XCTAssertFalse(meshComponent.castsShadows)
    }

    @MainActor
    func testAddLightAttachesLightComponent() {
        let scene = Scene()

        let node = scene.addLight(type: .directional, intensity: 2.0, sourceRadius: 0.4)

        let light = node.getComponent(LightComponent.self)
        XCTAssertEqual(light?.type, .directional)
        XCTAssertEqual(light?.intensity ?? 0, 2.0, accuracy: 0.001)
        XCTAssertEqual(light?.sourceRadius ?? -1, 0.4, accuracy: 0.001)
    }
}
