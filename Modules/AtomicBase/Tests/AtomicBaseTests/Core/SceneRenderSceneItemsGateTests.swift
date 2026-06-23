//
//  SceneRenderSceneItemsGateTests.swift
//  AtomicBaseTests
//
//  Guards that skipping `sceneItems` (the realtime raster path, which never reads them) leaves
//  `renderItems` / `shadowItems` equivalent — only the unused full pre-cull set is dropped.
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderSceneItemsGateTests: XCTestCase {
    func testSkippingSceneItemsPreservesRenderAndShadowItems() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 12), lookAt: .zero, fov: 70, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        _ = scene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(-1, 0, 0))
        _ = scene.addMesh(name: "B", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(1, 0, 0))
        _ = scene.addMesh(name: "Behind", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(0, 0, 200))

        // Same collector + scene, two collects differing only in the flag.
        let collector = SceneRenderCollector()
        collector.collectsSceneItems = true
        let withItems = collector.collect(scene: scene, camera: camera)
        let renderNodes = Set(withItems.renderItems.map { ObjectIdentifier($0.node) })
        let shadowCount = withItems.shadowItems.count
        let sceneCount = withItems.sceneItems.count
        let sceneVerts = withItems.sceneVertexCount
        let sceneTris = withItems.sceneTriangleCount
        XCTAssertEqual(sceneCount, 3)   // full pre-cull set (incl. the behind-camera mesh)

        collector.collectsSceneItems = false
        let without = collector.collect(scene: scene, camera: camera)

        XCTAssertEqual(without.sceneItems.count, 0, "sceneItems skipped")
        XCTAssertEqual(Set(without.renderItems.map { ObjectIdentifier($0.node) }), renderNodes, "renderItems unchanged")
        XCTAssertEqual(without.shadowItems.count, shadowCount, "shadowItems unchanged")
        // Scene vertex/triangle totals are still counted for all meshes (stats stay correct).
        XCTAssertEqual(without.sceneVertexCount, sceneVerts)
        XCTAssertEqual(without.sceneTriangleCount, sceneTris)
    }
}
