import XCTest
@testable import AtomicBase

/// The `collect` result cache: an unchanged scene + camera + config returns the previously built
/// submission (skipping the walk/cull/build/sort), and every input that can change the output
/// invalidates it. Correctness of this cache is what lets the T1 fixture skip ~16 ms of per-frame
/// main-thread work on a static viewport.
@MainActor
final class SceneRenderCollectorCacheTests: XCTestCase {
    private func makeSceneWithCamera(far: Float = 40) throws -> (Scene, CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: far)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "A", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6)), position: Vector3(0, 0, 0))
        return (scene, camera)
    }

    /// A second identical collect is a cache hit and reproduces the same visible-item set.
    func testUnchangedSceneIsCacheHit() throws {
        let (scene, camera) = try makeSceneWithCamera()
        let collector = SceneRenderCollector()

        let first = collector.collect(scene: scene, camera: camera)
        let firstIDs = first.renderItems.map(\.mesh.id)
        XCTAssertFalse(collector.lastCollectWasCacheHit, "first collect must build")

        let second = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit, "an unchanged scene + camera must hit the cache")
        XCTAssertEqual(second.renderItems.map(\.mesh.id), firstIDs)
        XCTAssertEqual(second.renderItems.count, first.renderItems.count)
    }

    /// Each mutation class must invalidate: the cache is only correct if every collect input shifts
    /// the key. Runs one collector through: build → hit → mutate → miss.
    private func assertInvalidates(
        _ label: String,
        far: Float = 40,
        mutate: (Scene, CameraComponent) -> Void,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let (scene, camera) = try makeSceneWithCamera(far: far)
        let collector = SceneRenderCollector()
        _ = collector.collect(scene: scene, camera: camera)
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit, "\(label): baseline should hit before mutation", file: file, line: line)
        mutate(scene, camera)
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertFalse(collector.lastCollectWasCacheHit, "\(label): mutation must invalidate the cache", file: file, line: line)
    }

    func testTransformChangeInvalidates() throws {
        try assertInvalidates("node move") { scene, _ in
            scene.root.children.first { $0.name == "A" }?.position = Vector3(0.5, 0, 0)
        }
    }

    func testVisibilityChangeInvalidates() throws {
        try assertInvalidates("visibility toggle") { scene, _ in
            scene.root.children.first { $0.name == "A" }?.isVisible = false
        }
    }

    func testMaterialReassignmentInvalidates() throws {
        try assertInvalidates("material reassign") { scene, _ in
            let node = scene.root.children.first { $0.name == "A" }
            node?.getComponent(MeshComponent.self)?.material = BasicMaterial(color: Vector3(1, 0, 0))
        }
    }

    func testCameraMoveInvalidates() throws {
        try assertInvalidates("camera move") { _, camera in
            camera.node?.position = Vector3(1, 0, 5)
        }
    }

    func testAddingMeshInvalidates() throws {
        try assertInvalidates("add mesh") { scene, _ in
            scene.addMesh(name: "B", mesh: Primitives.cube(), position: Vector3(0, 1, 0))
        }
    }

    /// Environment is not revision-tracked (a plain `var`), so the key compares it by value —
    /// an in-place background change must still invalidate.
    func testEnvironmentChangeInvalidates() throws {
        try assertInvalidates("environment edit") { scene, _ in
            scene.environment.background = .color(Vector3(0.9, 0.1, 0.1), colorEncoding: .linear)
        }
    }

    /// Clip plane is likewise not revision-tracked; a value change must invalidate.
    func testClipPlaneChangeInvalidates() throws {
        try assertInvalidates("clip plane edit") { scene, _ in
            scene.clipPlane = ClipPlane(normal: Vector3(0, 1, 0), distance: 0.25)
        }
    }

    func testCollectsSceneItemsToggleInvalidates() throws {
        let (scene, camera) = try makeSceneWithCamera()
        let collector = SceneRenderCollector()
        collector.collectsSceneItems = true
        _ = collector.collect(scene: scene, camera: camera)
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit)
        collector.collectsSceneItems = false
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertFalse(collector.lastCollectWasCacheHit, "a config change must invalidate")
    }

    /// Two distinct scenes with identical (zero) revisions must not false-hit through one collector:
    /// the key carries scene identity.
    func testDifferentSceneIsNotAFalseHit() throws {
        let (sceneA, cameraA) = try makeSceneWithCamera()
        let (sceneB, cameraB) = try makeSceneWithCamera()
        let collector = SceneRenderCollector()
        _ = collector.collect(scene: sceneA, camera: cameraA)
        _ = collector.collect(scene: sceneB, camera: cameraB)
        XCTAssertFalse(collector.lastCollectWasCacheHit, "a different scene must not hit scene A's cache")
    }

    /// `invalidateCollectCache()` forces the next collect to rebuild.
    func testExplicitInvalidationForcesRebuild() throws {
        let (scene, camera) = try makeSceneWithCamera()
        let collector = SceneRenderCollector()
        _ = collector.collect(scene: scene, camera: camera)
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit)
        collector.invalidateCollectCache()
        _ = collector.collect(scene: scene, camera: camera)
        XCTAssertFalse(collector.lastCollectWasCacheHit)
    }

    /// The snapshot item-store reuse init copies every submission-derived field from the previous
    /// snapshot (valid only on a collect hit, where they are identical) and swaps only the cheap
    /// per-frame scalars. Guards the ~9 ms item-store skip on a static viewport.
    func testSnapshotReuseCopiesStoresAndRefreshesScalars() throws {
        let (scene, camera) = try makeSceneWithCamera()
        scene.addMesh(name: "B", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(0.3, 0.3, 0.3)), position: Vector3(0.5, 0, 0))
        let collector = SceneRenderCollector()
        let submission = collector.collect(scene: scene, camera: camera)

        let full = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            settings: RenderFrameSettingsSnapshot(exposure: 1.0),
            target: RenderFrameTargetSnapshot(width: 128, height: 128),
            time: 1.0
        )
        let reused = RenderFrameSnapshot(
            reusingItemStoresFrom: full,
            settings: RenderFrameSettingsSnapshot(exposure: 3.0),
            target: RenderFrameTargetSnapshot(width: 256, height: 256),
            time: 2.0
        )

        // Expensive stores + submission-derived fields are shared verbatim.
        XCTAssertEqual(reused.visibleItems.count, full.visibleItems.count)
        XCTAssertEqual(reused.shadowItems.count, full.shadowItems.count)
        XCTAssertEqual(reused.visibleItems.hot.map(\.mesh.meshID), full.visibleItems.hot.map(\.mesh.meshID))
        XCTAssertEqual(reused.lights.count, full.lights.count)
        XCTAssertEqual(reused.environment, full.environment)
        XCTAssertEqual(reused.sceneTriangleCount, full.sceneTriangleCount)
        XCTAssertEqual(reused.activeTextureReferences, full.activeTextureReferences)
        // Cheap per-frame scalars are refreshed to the new values.
        XCTAssertEqual(reused.settings.exposure, 3.0)
        XCTAssertEqual(reused.target.width, 256)
        XCTAssertEqual(reused.time, 2.0)
    }
}
