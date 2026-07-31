import XCTest
@testable import AtomicBase

/// Basic distance LOD: a `MeshComponent` with `levelsOfDetail` resolves a coarser
/// mesh by camera distance, and the render collector picks that level per frame from the rendering camera.
final class MeshLODTests: XCTestCase {
    @MainActor
    func testResolvedMeshSelectsByCameraDistance() {
        let lod0 = Primitives.cubeSphere(radius: 1, subdivisions: 16)
        let lod1 = Primitives.cubeSphere(radius: 1, subdivisions: 8)
        let lod2 = Primitives.cubeSphere(radius: 1, subdivisions: 3)
        let component = MeshComponent(mesh: lod0)

        // No levels → always LOD0, at any distance.
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 0).id, lod0.id)
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 10_000).id, lod0.id)

        component.levelsOfDetail = [
            MeshLODLevel(minDistance: 10, mesh: lod1),
            MeshLODLevel(minDistance: 50, mesh: lod2)
        ]
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 5).id, lod0.id, "nearer than every level → LOD0")
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 10).id, lod1.id, "at the threshold → that level")
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 30).id, lod1.id)
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 50).id, lod2.id)
        XCTAssertEqual(component.resolvedMesh(forCameraDistance: 9_999).id, lod2.id, "beyond the last → coarsest")
    }

    @MainActor
    func testCollectorSelectsLODByCameraDistance() throws {
        let scene = Scene()
        let lod0 = Primitives.cubeSphere(radius: 1, subdivisions: 16)
        let lod1 = Primitives.cubeSphere(radius: 1, subdivisions: 4)
        let node = scene.addMesh(name: "Planet", mesh: lod0, material: BasicMaterial(), position: .zero)
        try XCTUnwrap(node.getComponent(MeshComponent.self)).levelsOfDetail = [
            MeshLODLevel(minDistance: 8, mesh: lod1)
        ]

        let nearCamera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 90, far: 100)
            .getComponent(CameraComponent.self))
        let farCamera = try XCTUnwrap(scene
            .addCamera(position: Vector3(0, 0, 20), lookAt: .zero, fov: 90, far: 100)
            .getComponent(CameraComponent.self))

        // Distinct collectors so neither reuses the other's cached spatial index.
        let nearItems = SceneRenderCollector().collect(scene: scene, camera: nearCamera).renderItems
        let farItems = SceneRenderCollector().collect(scene: scene, camera: farCamera).renderItems

        XCTAssertEqual(try XCTUnwrap(nearItems.first { $0.node === node }).mesh.id, lod0.id,
                       "camera within minDistance → LOD0")
        XCTAssertEqual(try XCTUnwrap(farItems.first { $0.node === node }).mesh.id, lod1.id,
                       "camera beyond minDistance → coarser LOD")
    }
}
