//
//  SceneRenderIndexTests.swift
//  AtomicBaseTests
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexTests: XCTestCase {
    private func valid(_ index: SceneRenderIndex) -> Bool {
        index.isValid(contentRevision: Node.contentRevision, renderTransformRevision: Node.renderTransformRevision)
    }

    func testReusedAcrossCameraMovesButRebuiltOnMeshMoveOrContentChange() {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
        let meshA = scene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        _ = scene.addMesh(name: "B", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(5, 0, 0))

        let index = SceneRenderIndex()
        index.rebuild(scene: scene, contentRevision: Node.contentRevision, renderTransformRevision: Node.renderTransformRevision)
        XCTAssertEqual(index.entries.count, 2)
        XCTAssertFalse(index.bvh.isEmpty)
        XCTAssertTrue(valid(index))

        // Camera movement must NOT invalidate: the camera carries no mesh/light component, so it does
        // not bump renderTransformRevision. A static scene viewed by a moving camera reuses the index.
        cameraNode.position = Vector3(3, 4, 20)
        XCTAssertTrue(valid(index))

        // Moving a renderable mesh DOES invalidate now: the collector builds render items from the
        // cached per-entry matrices/bounds, so a moved occluder/occludee needs a rebuild.
        meshA.position = Vector3(0, 2, 0)
        XCTAssertFalse(valid(index))

        // Rebuild, then a content change (new node) invalidates via contentRevision.
        index.rebuild(scene: scene, contentRevision: Node.contentRevision, renderTransformRevision: Node.renderTransformRevision)
        XCTAssertTrue(valid(index))
        _ = scene.addMesh(name: "C", mesh: Primitives.cube(), position: Vector3(-5, 0, 0))
        XCTAssertFalse(valid(index))
    }

    func testTraverseVisibleVisitsEveryEntryWhenFrustumCoversScene() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, fov: 110, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for i in 0..<10 {
            _ = scene.addMesh(name: "M\(i)", mesh: Primitives.cube(), position: Vector3(Float(i) - 5, 0, 0))
        }

        let index = SceneRenderIndex()
        index.rebuild(scene: scene, contentRevision: Node.contentRevision, renderTransformRevision: Node.renderTransformRevision)
        let frustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)

        var visited = Set<Int>()
        index.traverseVisible(frustum: frustum) { visited.insert($0) }
        XCTAssertEqual(visited.count, index.entries.count)
    }
}
