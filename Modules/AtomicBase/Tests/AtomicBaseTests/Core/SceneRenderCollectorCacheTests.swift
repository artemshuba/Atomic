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
    /// the weak scene guard rejects a mismatched object.
    func testDifferentSceneIsNotAFalseHit() throws {
        let (sceneA, cameraA) = try makeSceneWithCamera()
        let (sceneB, cameraB) = try makeSceneWithCamera()
        let collector = SceneRenderCollector()
        _ = collector.collect(scene: sceneA, camera: cameraA)
        _ = collector.collect(scene: sceneB, camera: cameraB)
        XCTAssertFalse(collector.lastCollectWasCacheHit, "a different scene must not hit scene A's cache")
    }

    /// Regression for the `AreaLightRenderTests` gate failure: a fresh `Scene` allocated where a
    /// just-collected one was freed can reuse its heap address and carry identical revisions/camera/
    /// environment, so an `ObjectIdentifier`-based key would false-hit and reuse the dead scene's
    /// submission. The weak scene guard rejects the reused address; here the second scene differs
    /// only in a light property (not revision-distinguishable across separate scenes), so a false
    /// hit would silently return the first scene's lights.
    func testReusedSceneAddressDoesNotFalseHit() throws {
        let collector = SceneRenderCollector()

        func collectSceneWithLight(intensity: Float) throws -> [RenderLight] {
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 3, 5), lookAt: .zero, fov: 50)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            scene.addLight(type: .point, intensity: intensity, range: 20, position: Vector3(0, 2, 0))
            scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8), position: .zero)
            // The scene is released at the end of this scope; the next call may reuse its address.
            return collector.collect(scene: scene, camera: camera).lights
        }

        let dark = try collectSceneWithLight(intensity: 0)
        let lit = try collectSceneWithLight(intensity: 4)
        XCTAssertFalse(collector.lastCollectWasCacheHit, "a distinct scene must never hit, even at a reused address")
        XCTAssertEqual(dark.first?.intensity, 0)
        XCTAssertEqual(lit.first?.intensity, 4, "the second collect must reflect its own scene's light, not a stale submission")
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

    /// With compatible geometry and unchanged materials, mesh stores remain value-identical while
    /// frame scalars refresh. Dynamic mutation coverage lives in DynamicFrameCaptureContractTests.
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
            submission: submission, camera: camera,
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

    /// The ray-traced capture is the most expensive part of a ray-traced frame — it captures the whole
    /// pre-cull set — and it is derived from the same submission the reuse path already proved
    /// unchanged. Dropping it on reuse would rebuild it every frame of a motionless scene, which is
    /// exactly what made ray-traced shadows cost several milliseconds with nothing moving.
    @MainActor
    func testReusedSnapshotCarriesTheRayTracedCaptureForward() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Traced", mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 1, 1)), position: .zero)

        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        // The ray-traced capture is built from `sceneItems`, which the raster path skips by default.
        collector.collectsSceneItems = true
        let submission = collector.collect(scene: scene, camera: camera)

        let full = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            settings: RenderFrameSettingsSnapshot(exposure: 1.0),
            target: RenderFrameTargetSnapshot(width: 128, height: 128),
            time: 1.0,
            capturesRayTracedSceneSnapshot: true
        )
        let tracedItemCount = try XCTUnwrap(full.rayTracedSceneSnapshot?.items.count)
        XCTAssertGreaterThan(tracedItemCount, 0, "the fixture must produce a traced item to carry")

        let reused = RenderFrameSnapshot(
            reusingItemStoresFrom: full,
            submission: submission, camera: camera,
            settings: RenderFrameSettingsSnapshot(exposure: 2.0),
            target: RenderFrameTargetSnapshot(width: 128, height: 128),
            time: 2.0
        )

        XCTAssertEqual(
            reused.rayTracedSceneSnapshot?.items.count, tracedItemCount,
            "a reused frame must keep the ray-traced capture instead of rebuilding or dropping it")
        XCTAssertEqual(
            reused.rayTracedSceneSnapshot?.items.map(\.meshID),
            full.rayTracedSceneSnapshot?.items.map(\.meshID))
    }

    /// The raster path serves every view-dependent need from its own hot/cold stores, so the
    /// ray-traced capture it requests holds only the pre-cull set. Capturing all three sets made a
    /// ray-traced frame capture the same scene three times.
    @MainActor
    func testRasterRayTracedCaptureHoldsOnlyThePreCullSet() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Traced", mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 1, 1)), position: .zero)

        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = true
        let submission = collector.collect(scene: scene, camera: camera)
        XCTAssertFalse(submission.renderItems.isEmpty, "the fixture must have a visible item to omit")

        let snapshot = RenderFrameSnapshot(
            submission: submission,
            camera: camera,
            settings: RenderFrameSettingsSnapshot(),
            target: RenderFrameTargetSnapshot(width: 128, height: 128),
            time: 0,
            capturesRayTracedSceneSnapshot: true
        )
        let traced = try XCTUnwrap(snapshot.rayTracedSceneSnapshot)
        XCTAssertFalse(traced.items.isEmpty, "the acceleration input must still be captured")
        XCTAssertTrue(traced.visibleItems.isEmpty, "the raster path does not read the visible set here")
        XCTAssertTrue(traced.shadowItems.isEmpty, "the raster path does not read the caster set here")
    }
}
