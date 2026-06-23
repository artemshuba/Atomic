//
//  SceneRenderIndexInvalidationTests.swift
//  AtomicBaseTests
//
//  Guards that the spatial-index collect path (which builds render items from cached per-entry
//  matrices/bounds) stays correct when objects move — a stale cache must not keep a moved-away object
//  visible or hide a moved-in one.
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexInvalidationTests: XCTestCase {
    private func renderedNodes(_ submission: SceneRenderSubmission) -> Set<ObjectIdentifier> {
        Set(submission.renderItems.map { ObjectIdentifier($0.node) })
    }

    func testMovingMeshOutOfFrustumCullsItWithSpatialIndex() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)

        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true

        // In view → present in renderItems.
        XCTAssertTrue(renderedNodes(collector.collect(scene: scene, camera: camera)).contains(ObjectIdentifier(mover)))

        // Move it far behind the camera. If the index cache were stale (not invalidated on a renderable
        // move) it would wrongly remain visible; with renderTransformRevision invalidation it is culled.
        mover.position = Vector3(0, 0, 200)
        XCTAssertFalse(renderedNodes(collector.collect(scene: scene, camera: camera)).contains(ObjectIdentifier(mover)))

        // Move it back into view → visible again.
        mover.position = .zero
        XCTAssertTrue(renderedNodes(collector.collect(scene: scene, camera: camera)).contains(ObjectIdentifier(mover)))
    }

    func testSpatialIndexAndGraphWalkAgreeAfterAMove() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 70, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        _ = scene.addMesh(name: "Static", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(2, 0, 0))
        mover.position = Vector3(-2, 1, 0)   // move after build

        let graphWalk = SceneRenderCollector()
        let indexed = SceneRenderCollector()
        indexed.useSpatialIndex = true

        let walkNodes = renderedNodes(graphWalk.collect(scene: scene, camera: camera))
        let indexNodes = renderedNodes(indexed.collect(scene: scene, camera: camera))
        XCTAssertEqual(walkNodes, indexNodes, "index path must match the graph walk after a move")
    }
}
