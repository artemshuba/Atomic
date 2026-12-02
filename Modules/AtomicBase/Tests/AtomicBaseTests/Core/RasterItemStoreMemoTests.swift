import XCTest
@testable import AtomicBase

/// A value derived from a frame's items is kept exactly while frames hand over the same item store
/// (`RasterItemStoreMemo`), and worked out again for any other store, an equal one included.
@MainActor
final class RasterItemStoreMemoTests: XCTestCase {
    func testTheSameStoreKeepsTheValueAndAnyOtherMakesItAgain() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 8), lookAt: .zero, fov: 50, near: 0.1, far: 50)
        let material = BasicMaterial(color: Vector3(1, 0, 0))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1), material: material)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let collector = SceneRenderCollector()
        let cache = RasterMaterialCaptureCache()
        let frame1 = RenderFrameSnapshot(
            submission: collector.collect(scene: scene, camera: camera), camera: camera,
            settings: RenderFrameSettingsSnapshot(), target: RenderFrameTargetSnapshot(), time: 0,
            capturesRayTracedSceneSnapshot: false, materialCache: cache)
        func next(after previous: RenderFrameSnapshot) -> RenderFrameSnapshot {
            RenderFrameSnapshot(reusingItemStoresFrom: previous, submission: collector.collect(scene: scene, camera: camera),
                                camera: camera, settings: previous.settings, target: previous.target, time: 0,
                                materialCache: cache)
        }

        var memo = RasterItemStoreMemo<Int, Int>()
        var made = 0
        func value(_ frame: RenderFrameSnapshot, key: Int = 0) -> Int {
            memo.value(for: frame.shadowItems.hot, key: key) {
                made += 1
                return made
            }
        }

        XCTAssertEqual(value(frame1), 1)
        let frame2 = next(after: frame1)
        XCTAssertTrue(frame2.reusedItemStores)
        XCTAssertEqual(value(frame2), 1, "the same store: kept")
        XCTAssertEqual(value(frame2, key: 1), 2, "another key: made again")

        material.color = Vector3(0, 1, 0)
        let frame3 = next(after: frame2)
        XCTAssertFalse(frame3.reusedItemStores)
        XCTAssertEqual(frame3.shadowItems.hot.count, frame2.shadowItems.hot.count)
        XCTAssertEqual(value(frame3, key: 1), 3, "a new store: made again")

        memo.reset()
        XCTAssertEqual(value(frame3, key: 1), 4, "forgotten")
    }
}
