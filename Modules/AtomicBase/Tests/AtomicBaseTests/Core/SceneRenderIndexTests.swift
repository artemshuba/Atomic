//
//  SceneRenderIndexTests.swift
//  AtomicBaseTests
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexTests: XCTestCase {
    private func valid(_ index: SceneRenderIndex, scene: Scene) -> Bool {
        index.isValid(
            scene: scene,
            contentRevision: scene.revisions.contentRevision,
            geometryRevision: scene.revisions.geometryRevision,
            renderTransformRevision: scene.revisions.renderTransformRevision
        )
    }

    func testIndexIsNotReusedAcrossIdenticallyBuiltScenes() {
        // Per-scene revision clocks are only monotonic within one scene: two identically built
        // scenes share revision numbers, so validity must also key on scene identity.
        func makeScene() -> Scene {
            let scene = Scene()
            _ = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
            _ = scene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
            return scene
        }
        let sceneA = makeScene()
        let sceneB = makeScene()

        let index = SceneRenderIndex()
        index.rebuild(
            scene: sceneA,
            contentRevision: sceneA.revisions.contentRevision,
            geometryRevision: sceneA.revisions.geometryRevision,
            renderTransformRevision: sceneA.revisions.renderTransformRevision
        )
        XCTAssertTrue(valid(index, scene: sceneA))
        XCTAssertFalse(valid(index, scene: sceneB))
    }

    func testIndexInvalidForNewSceneAfterBuiltSceneDeallocates() {
        // The regression this guards: consecutive offscreen renders each build a short-lived scene;
        // the second scene can land on the first one's heap address with identical revision numbers.
        // Validity must therefore hold a *weak* reference to the built scene, not an address-based
        // identity.
        let index = SceneRenderIndex()
        var oldScene: Scene? = Scene()
        _ = oldScene!.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        index.rebuild(
            scene: oldScene!,
            contentRevision: oldScene!.revisions.contentRevision,
            geometryRevision: oldScene!.revisions.geometryRevision,
            renderTransformRevision: oldScene!.revisions.renderTransformRevision
        )
        XCTAssertTrue(valid(index, scene: oldScene!))

        oldScene = nil
        let newScene = Scene()
        _ = newScene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        XCTAssertFalse(valid(index, scene: newScene))
    }

    func testReusedAcrossCameraMovesButRebuiltOnMeshMoveOrContentChange() {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 90, far: 100)
        let meshA = scene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        _ = scene.addMesh(name: "B", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(5, 0, 0))

        let index = SceneRenderIndex()
        index.rebuild(
            scene: scene,
            contentRevision: scene.revisions.contentRevision,
            geometryRevision: scene.revisions.geometryRevision,
            renderTransformRevision: scene.revisions.renderTransformRevision
        )
        XCTAssertEqual(index.entries.count, 2)
        XCTAssertFalse(index.bvh.isEmpty)
        XCTAssertTrue(valid(index, scene: scene))

        // Camera movement must NOT invalidate: the camera carries no mesh/light component, so it does
        // not bump renderTransformRevision. A static scene viewed by a moving camera reuses the index.
        cameraNode.position = Vector3(3, 4, 20)
        XCTAssertTrue(valid(index, scene: scene))

        // Moving a renderable mesh DOES invalidate now: the collector builds render items from the
        // cached per-entry matrices/bounds, so a moved occluder/occludee needs a rebuild.
        meshA.position = Vector3(0, 2, 0)
        XCTAssertFalse(valid(index, scene: scene))

        // Rebuild, then a content change (new node) invalidates via contentRevision.
        index.rebuild(
            scene: scene,
            contentRevision: scene.revisions.contentRevision,
            geometryRevision: scene.revisions.geometryRevision,
            renderTransformRevision: scene.revisions.renderTransformRevision
        )
        XCTAssertTrue(valid(index, scene: scene))
        _ = scene.addMesh(name: "C", mesh: Primitives.cube(), position: Vector3(-5, 0, 0))
        XCTAssertFalse(valid(index, scene: scene))
    }

    func testTraverseVisibleVisitsEveryEntryWhenFrustumCoversScene() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, fov: 110, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for i in 0..<10 {
            _ = scene.addMesh(name: "M\(i)", mesh: Primitives.cube(), position: Vector3(Float(i) - 5, 0, 0))
        }

        let index = SceneRenderIndex()
        index.rebuild(
            scene: scene,
            contentRevision: scene.revisions.contentRevision,
            geometryRevision: scene.revisions.geometryRevision,
            renderTransformRevision: scene.revisions.renderTransformRevision
        )
        let frustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)

        var visited = Set<Int>()
        index.traverseVisible(frustum: frustum) { visited.insert($0) }
        XCTAssertEqual(visited.count, index.entries.count)
    }
}
