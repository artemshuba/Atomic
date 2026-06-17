import XCTest
@testable import AtomicBase

final class RenderAccelerationStructureTests: XCTestCase {
    @MainActor
    func testBuildsTrianglesFromFullSnapshotGeometry() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Quad", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(0.8, 0.2, 0.1)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)

        XCTAssertEqual(accelerationStructure.triangles.count, 2)
        XCTAssertFalse(accelerationStructure.nodes.isEmpty)
        XCTAssertNotNil(accelerationStructure.rootNodeIndex)
    }

    @MainActor
    func testIntersectsNearestTriangleAndReturnsMaterial() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Near", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)), position: Vector3(0, 0, 0))
        scene.addMesh(name: "Far", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(0, 1, 0)), position: Vector3(0, 0, -2))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let hit = try XCTUnwrap(accelerationStructure.intersect(Ray(origin: Vector3(0, 0, 5), direction: Vector3(0, 0, -1))))

        XCTAssertEqual(hit.distance, 5, accuracy: 0.0001)
        guard case .basic(let material) = hit.material else {
            return XCTFail("Expected basic material")
        }
        XCTAssertEqual(material.surface.baseColor, Vector3(1, 0, 0))
    }

    @MainActor
    func testFirstHitPreviewRendererProducesVisibleHitPixels() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .directional, color: Vector3(1, 1, 1), intensity: 1, rotation: Vector3(-0.4, 0, 0))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = FirstHitPreviewRenderer(maximumDimension: 64).render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)
        let center = ((image.height / 2) * image.width + (image.width / 2)) * 4

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)
        XCTAssertGreaterThan(image.rgba8Pixels[center], image.rgba8Pixels[center + 1])
        XCTAssertGreaterThan(image.rgba8Pixels[center], image.rgba8Pixels[center + 2])
    }

    @MainActor
    func testFirstHitPreviewRendererDownscalesLargeRequests() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let image = FirstHitPreviewRenderer(maximumDimension: 100).render(snapshot: snapshot, requestedWidth: 400, requestedHeight: 200)

        XCTAssertEqual(image.width, 100)
        XCTAssertEqual(image.height, 50)
    }
}
