//
//  SceneRenderIndexIncrementalTests.swift
//  AtomicBaseTests
//
//  Covers the incremental transform-update path of `SceneRenderIndex`:
//  a transform-only delta
//  must refresh only changed entries after a flat change-detection scan, without tree maintenance.
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexIncrementalTests: XCTestCase {

    /// Builds a grid of `count` static cubes plus a camera, returning the scene and its mesh nodes in
    /// creation order.
    private func makeGrid(count: Int) -> (scene: Scene, meshes: [Node]) {
        let scene = Scene()
        _ = scene.addCamera(position: Vector3(0, 0, 200), lookAt: .zero, fov: 90, far: 2000)
        var meshes: [Node] = []
        let columns = Int(Double(count).squareRoot().rounded(.up))
        for i in 0..<count {
            let col = i % columns
            let row = i / columns
            let node = scene.addMesh(
                name: "m\(i)", mesh: Primitives.cube(), material: BasicMaterial(),
                position: Vector3(Float(col) * 2 - Float(columns), Float(row) * 2 - Float(columns), 0))
            meshes.append(node)
        }
        return (scene, meshes)
    }

    private func syncToScene(_ index: SceneRenderIndex, _ scene: Scene) {
        index.resetUpdateStats()
        index.rebuildIfNeeded(
            scene: scene,
            contentRevision: scene.revisions.contentRevision,
            geometryRevision: scene.revisions.geometryRevision,
            renderTransformRevision: scene.revisions.renderTransformRevision)
    }

    // MARK: - Acceptance 1: work ∝ movers, not scene size

    func testMovingFewEntriesUpdatesOnlyThoseEntriesWithoutTreeMaintenance() {
        let (scene, meshes) = makeGrid(count: 400)
        let index = SceneRenderIndex()
        syncToScene(index, scene)               // initial build
        XCTAssertEqual(index.updateStats.rebuildCount, 1)

        // Refresh 3 of 400 renderables and leave the other 397 cached snapshots unchanged.
        meshes[10].position = Vector3(0, 0, 5)
        meshes[100].position = Vector3(1, 0, 5)
        meshes[399].position = Vector3(-1, 0, 5)
        syncToScene(index, scene)

        XCTAssertEqual(index.updateStats.entriesUpdated, 3, "only the moved entries should be re-snapshotted")
        XCTAssertEqual(index.updateStats.refitCount, 0, "no unused tree maintenance")
        XCTAssertEqual(index.updateStats.rebuildCount, 0, "a transform-only delta must not rebuild the whole index")
    }

    func testRefreshedEntryCountTracksMoversAfterScanningScene() {
        // The same mover count in a small vs a large scene must produce the same `entriesUpdated`.
        for size in [100, 800] {
            let (scene, meshes) = makeGrid(count: size)
            let index = SceneRenderIndex()
            syncToScene(index, scene)
            meshes[0].position = Vector3(0, 0, 3)
            meshes[size / 2].position = Vector3(1, 1, 3)
            syncToScene(index, scene)
            XCTAssertEqual(index.updateStats.entriesUpdated, 2, "size \(size): work should track movers, not M")
            XCTAssertEqual(index.updateStats.rebuildCount, 0, "size \(size): should refresh entries, not rebuild")
        }
    }

    // MARK: - Acceptance 2: static / camera-only path unchanged (zero work)

    func testStaticSceneAndCameraOnlyMoveDoNoIndexWork() throws {
        let (scene, _) = makeGrid(count: 200)
        let cameraNode = try XCTUnwrap(scene.activeCamera)
        let index = SceneRenderIndex()
        syncToScene(index, scene)               // build once

        // Nothing changed → no work.
        syncToScene(index, scene)
        XCTAssertEqual(index.updateStats.entriesUpdated, 0)
        XCTAssertEqual(index.updateStats.rebuildCount, 0)
        XCTAssertEqual(index.updateStats.refitCount, 0)

        // Camera-only movement bumps neither revision → still no work.
        cameraNode.position = Vector3(10, 20, 300)
        syncToScene(index, scene)
        XCTAssertEqual(index.updateStats.entriesUpdated, 0)
        XCTAssertEqual(index.updateStats.rebuildCount, 0)
        XCTAssertEqual(index.updateStats.refitCount, 0)
    }

    // MARK: - Content change still rebuilds

    func testContentChangeRebuildsInsteadOfIncrementalUpdate() {
        let (scene, _) = makeGrid(count: 50)
        let index = SceneRenderIndex()
        syncToScene(index, scene)

        _ = scene.addMesh(name: "new", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        syncToScene(index, scene)
        XCTAssertEqual(index.updateStats.rebuildCount, 1, "adding a node is a content change → full rebuild")
        XCTAssertEqual(index.updateStats.refitCount, 0)
    }

    // MARK: - Teleport stays incremental

    func testExtremeDriftDoesNotRebuildFlatIndex() {
        // A far teleport changes one entry; no unused tree-quality heuristic may rebuild the index.
        let scene = Scene()
        _ = scene.addCamera(position: Vector3(0, 0, 50), lookAt: .zero, fov: 90, far: 100_000)
        var meshes: [Node] = []
        for i in 0..<32 {
            meshes.append(scene.addMesh(
                name: "c\(i)", mesh: Primitives.cube(), material: BasicMaterial(),
                position: Vector3(Float(i % 8), Float(i / 8), 0)))
        }
        let index = SceneRenderIndex()
        syncToScene(index, scene)

        meshes[0].position = Vector3(50_000, 50_000, 50_000)   // teleport far
        syncToScene(index, scene)
        XCTAssertEqual(index.updateStats.rebuildCount, 0)
        XCTAssertEqual(index.updateStats.refitCount, 0)
        XCTAssertEqual(index.entries.first { $0.node === meshes[0] }?.worldBounds?.center,
                       Vector3(50_000, 50_000, 50_000))
        XCTAssertEqual(index.updateStats.entriesUpdated, 1)
    }
}
