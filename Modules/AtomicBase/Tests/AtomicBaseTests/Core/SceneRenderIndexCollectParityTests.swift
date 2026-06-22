//
//  SceneRenderIndexCollectParityTests.swift
//  AtomicBaseTests
//
//  The spatial-index collect path must produce the same submission as the graph walk (everything but
//  the visitedNodeCount stat), so the A/B toggle is purely a performance switch.
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexCollectParityTests: XCTestCase {
    func testIndexPathMatchesGraphWalk() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let shared = BasicMaterial(color: Vector3(0.6, 0.5, 0.4))
        _ = scene.addMesh(name: "near", mesh: Primitives.cube(), material: shared, position: .zero)
        _ = scene.addMesh(name: "side", mesh: Primitives.cube(), material: shared, position: Vector3(3, 0, 0))
        _ = scene.addMesh(name: "behind", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(0, 0, 80))
        _ = scene.addMesh(name: "noShadow", mesh: Primitives.sphere(), material: shared, position: Vector3(-2, 0, 0), castsShadows: false)
        _ = scene.addLight(name: "key", type: .point, intensity: 2, range: 20, position: Vector3(0, 5, 0))
        _ = scene.addLight(name: "amb", type: .ambient, color: Vector3(0.2, 0.2, 0.2), intensity: 1)

        let collector = SceneRenderCollector(maxLights: 16)
        collector.cullsLightsOutsideFrustum = true

        collector.useSpatialIndex = false
        let graph = collector.collect(scene: scene, camera: camera)
        let graphRenderNodes = graph.renderItems.map { ObjectIdentifier($0.node) }
        let graphRenderKeys = graph.renderItems.map(\.renderSortKey)
        let graphShadowNodes = graph.shadowItems.map { ObjectIdentifier($0.node) }
        let graphSceneNodes = graph.sceneItems.map { ObjectIdentifier($0.node) }
        let graphLightCount = graph.lights.count
        let graphActiveMeshIDs = graph.activeMeshIDs
        let graphActiveTextures = graph.activeTextureReferences
        let graphVertexCount = graph.sceneVertexCount
        let graphTriangleCount = graph.sceneTriangleCount
        let graphCulled = graph.culledMeshCount
        let graphAmbient = graph.ambientLight

        collector.useSpatialIndex = true
        let index = collector.collect(scene: scene, camera: camera)

        XCTAssertEqual(index.renderItems.map { ObjectIdentifier($0.node) }, graphRenderNodes)
        XCTAssertEqual(index.renderItems.map(\.renderSortKey), graphRenderKeys)
        XCTAssertEqual(index.shadowItems.map { ObjectIdentifier($0.node) }, graphShadowNodes)
        XCTAssertEqual(index.sceneItems.map { ObjectIdentifier($0.node) }, graphSceneNodes)
        XCTAssertEqual(index.lights.count, graphLightCount)
        XCTAssertEqual(index.activeMeshIDs, graphActiveMeshIDs)
        XCTAssertEqual(index.activeTextureReferences, graphActiveTextures)
        XCTAssertEqual(index.sceneVertexCount, graphVertexCount)
        XCTAssertEqual(index.sceneTriangleCount, graphTriangleCount)
        XCTAssertEqual(index.culledMeshCount, graphCulled)
        XCTAssertEqual(index.ambientLight, graphAmbient)

        // Sanity: culling actually happened (the behind-camera mesh is in the scene set but not drawn).
        XCTAssertLessThan(graphRenderNodes.count, graphSceneNodes.count)
    }

    func testIndexPathReflectsContentChangeAfterReuse() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        _ = scene.addMesh(name: "a", mesh: Primitives.cube(), position: .zero)

        let collector = SceneRenderCollector(maxLights: 8)
        collector.useSpatialIndex = true

        let first = collector.collect(scene: scene, camera: camera)
        let firstSceneCount = first.sceneItems.count

        // Add a mesh: the content revision bumps, so the reused index must rebuild and include it.
        _ = scene.addMesh(name: "b", mesh: Primitives.cube(), position: Vector3(2, 0, 0))
        let second = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(second.sceneItems.count, firstSceneCount + 1)
    }
}
