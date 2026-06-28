import CoreGraphics
import ImageIO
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
    func testReusableTraversalScratchMatchesConvenienceIntersect() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Near", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)), position: Vector3(0, 0, 0))
        scene.addMesh(name: "Far", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(0, 1, 0)), position: Vector3(0, 0, -2))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        var scratch = RenderAccelerationTraversalScratch(reservedCapacity: 1)
        let hitRay = Ray(origin: Vector3(0, 0, 5), direction: Vector3(0, 0, -1))
        let missRay = Ray(origin: Vector3(4, 4, 5), direction: Vector3(0, 0, -1))

        XCTAssertEqual(
            accelerationStructure.intersect(hitRay),
            accelerationStructure.intersect(hitRay, scratch: &scratch)
        )
        XCTAssertEqual(
            accelerationStructure.intersect(missRay),
            accelerationStructure.intersect(missRay, scratch: &scratch)
        )
    }
}
