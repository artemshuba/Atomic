//
//  SceneRenderIndexTests.swift
//  AtomicBaseTests
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexTests: XCTestCase {
    func testReusedAcrossTransformsButRebuiltOnContentChange() {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
        let meshA = scene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        _ = scene.addMesh(name: "B", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(5, 0, 0))

        let index = SceneRenderIndex()
        index.rebuild(scene: scene, contentRevision: Node.contentRevision)
        XCTAssertEqual(index.entries.count, 2)
        XCTAssertFalse(index.bvh.isEmpty)
        XCTAssertTrue(index.isValid(contentRevision: Node.contentRevision))

        // Transforms must NOT invalidate (the collector reads them live): camera and meshes can move
        // without forcing a rebuild.
        cameraNode.position = Vector3(3, 4, 20)
        meshA.position = Vector3(0, 2, 0)
        XCTAssertTrue(index.isValid(contentRevision: Node.contentRevision))

        // A content change (new node) bumps contentRevision and invalidates.
        _ = scene.addMesh(name: "C", mesh: Primitives.cube(), position: Vector3(-5, 0, 0))
        XCTAssertFalse(index.isValid(contentRevision: Node.contentRevision))
    }

    func testTraverseVisibleVisitsEveryEntryWhenFrustumCoversScene() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, fov: 110, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for i in 0..<10 {
            _ = scene.addMesh(name: "M\(i)", mesh: Primitives.cube(), position: Vector3(Float(i) - 5, 0, 0))
        }

        let index = SceneRenderIndex()
        index.rebuild(scene: scene, contentRevision: Node.contentRevision)
        let frustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)

        var visited = Set<Int>()
        index.traverseVisible(frustum: frustum) { visited.insert($0) }
        XCTAssertEqual(visited.count, index.entries.count)
    }
}
