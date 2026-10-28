import XCTest
@testable import AtomicBase

final class SceneRenderSnapshotTests: XCTestCase {
    @MainActor
    func testSnapshotCapturesFullSceneItemsBeforeFrustumCulling() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let visibleMesh = Primitives.cube()
        let offCameraMesh = Primitives.cube()

        scene.addMesh(name: "Visible", mesh: visibleMesh, position: Vector3(0, 0, 0))
        scene.addMesh(name: "Off Camera", mesh: offCameraMesh, position: Vector3(50, 0, 0), castsShadows: false)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let snapshot = SceneRenderSnapshot(submission: submission, camera: camera)

        XCTAssertEqual(submission.renderItems.count, 1)
        XCTAssertEqual(submission.sceneItems.count, 2)
        XCTAssertEqual(snapshot.visibleItems.map(\.nodeName), ["Visible"])
        XCTAssertEqual(Set(snapshot.items.map(\.nodeName)), Set(["Visible", "Off Camera"]))
        XCTAssertEqual(Set(snapshot.items.map(\.meshID)), Set([visibleMesh.id, offCameraMesh.id]))
        XCTAssertEqual(snapshot.culledMeshCount, 1)
    }

    @MainActor
    func testSnapshotFreezesMeshAndMaterialValues() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial(color: Vector3(0.2, 0.4, 0.6), roughness: 0.7)
        let originalMesh = Primitives.cube()
        let node = scene.addMesh(name: "Mutable", mesh: originalMesh, material: material)
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let item = try XCTUnwrap(snapshot.items.first { $0.nodeName == "Mutable" })

        material.color = Vector3(1, 0, 0)
        var mutatedMesh = meshComponent.mesh
        mutatedMesh.vertices[0].position = Vector3(9, 9, 9)
        meshComponent.mesh = mutatedMesh

        XCTAssertEqual(item.vertices[0].position, originalMesh.vertices[0].position)
        XCTAssertEqual(item.meshContentVersion, originalMesh.contentVersion)
        XCTAssertNotEqual(item.meshContentVersion, mutatedMesh.contentVersion)
        guard case .basic(let materialSnapshot) = item.material else {
            return XCTFail("Expected a basic material snapshot")
        }
        XCTAssertEqual(materialSnapshot.surface.baseColor, Vector3(0.2, 0.4, 0.6))
        XCTAssertEqual(materialSnapshot.surface.roughness, 0.7, accuracy: 0.000_001)
    }

    /// Portal materials snapshot as a full `.portalBackdrop` payload for non-raster paths (the path
    /// tracer presents the projected, animated layers). The
    /// fallback colour travels in the payload so consumers without backdrop sampling keep a stable
    /// unlit colour, which was this snapshot's entire behavior before the payload existed.
    @MainActor
    func testSnapshotCapturesPortalBackdropPayloadForNonRasterPaths() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = PortalBackdropMaterial(
            layers: [PortalBackdropLayer(texture: TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop.png")))],
            projection: .flattenedDirection(upAxis: .y, upScale: 3, uvScale: 2.953125),
            fallbackColor: Vector3(0.1, 0.2, 0.3),
            colorEncoding: .linear,
            timeSource: .manual,
            animationPhase: 2
        )
        scene.addMesh(name: "Backdrop", mesh: Primitives.quad(size: 4), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let item = try XCTUnwrap(snapshot.items.first { $0.nodeName == "Backdrop" })

        guard case .portalBackdrop(let backdrop) = item.material else {
            return XCTFail("Expected portal backdrop to snapshot as .portalBackdrop, got \(item.material)")
        }
        XCTAssertEqual(backdrop.layers.count, 1)
        XCTAssertEqual(backdrop.projection, .flattenedDirection(upAxis: .y, upScale: 3, uvScale: 2.953125))
        XCTAssertEqual(backdrop.fallbackColor, Vector3(0.1, 0.2, 0.3))
        XCTAssertEqual(backdrop.colorEncoding, .linear)
        XCTAssertEqual(backdrop.timeSource, .manual)
        XCTAssertEqual(backdrop.animationPhase, 2)
        XCTAssertEqual(backdrop.cullMode, .none)
    }

    @MainActor
    func testSnapshotCapturesCameraAndLightingContext() throws {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.05, 0.06, 0.07))
        ))
        let cameraNode = scene.addCamera(position: Vector3(1, 2, 5), lookAt: Vector3(0, 0, 0), fov: 70, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .directional, color: Vector3(1, 0.9, 0.8), intensity: 3, castsShadows: true)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(snapshot.camera.position, Vector3(1, 2, 5))
        XCTAssertEqual(snapshot.camera.fieldOfViewYRadians, 70 * .pi / 180, accuracy: 0.000_001)
        XCTAssertEqual(snapshot.camera.farClip, 50, accuracy: 0.000_001)
        XCTAssertEqual(snapshot.environment, scene.environment)
        XCTAssertEqual(snapshot.ambientLight, Vector3(0.05, 0.06, 0.07))
        XCTAssertEqual(snapshot.lights.count, 1)
        XCTAssertEqual(snapshot.lights[0].type, .directional)
        XCTAssertTrue(snapshot.lights[0].castsShadows)
    }
}
