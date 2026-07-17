import XCTest
@testable import AtomicBase

final class RenderSnapshotInspectionTests: XCTestCase {
    /// A scene with a camera looking at a single cube at the origin. Returns the camera component (the
    /// caller must keep the returned scene alive; `Component.node` is weak).
    @MainActor
    private func makeSceneWithCube() -> (scene: Scene, camera: CameraComponent) {
        let scene = Scene()
        let cameraNode = Node(name: "Camera")
        let camera = CameraComponent()
        cameraNode.addComponent(camera)
        cameraNode.position = Vector3(0, 0, 5)
        camera.setAspect(width: 800, height: 600)
        scene.root.addChild(cameraNode)

        let cube = Node(name: "Crate")
        cube.addComponent(MeshComponent(mesh: Primitives.cube(size: 1)))
        scene.root.addChild(cube)
        return (scene, camera)
    }

    @MainActor
    func testInspectsCapturedRenderItems() throws {
        let (scene, camera) = makeSceneWithCube()
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)

        let payload = RenderSnapshotInspector.inspect(snapshot: snapshot, sourcePath: "Frame.ascene")

        XCTAssertEqual(payload["schema"] as? String, "atomic.world-inspection")
        let world = try XCTUnwrap(payload["world"] as? [String: Any])
        XCTAssertEqual(world["kind"] as? String, "render")
        XCTAssertEqual(world["model"] as? String, "frameSnapshot")

        let entities = try XCTUnwrap(payload["entities"] as? [[String: Any]])
        let crate = try XCTUnwrap(entities.first { $0["name"] as? String == "Crate" })
        XCTAssertTrue((crate["id"] as? String)?.hasPrefix("render-instance:") ?? false)
        let mesh = try XCTUnwrap(crate["mesh"] as? [String: Any])
        XCTAssertGreaterThan(try XCTUnwrap(mesh["triangleCount"] as? Int), 0)
        let worldPos = try XCTUnwrap(crate["worldPosition"] as? [Any])
        XCTAssertEqual(worldPos.count, 3)
    }

    @MainActor
    func testEmptySceneYieldsZeroEntitiesButValidEnvelope() throws {
        let scene = Scene()
        let cameraNode = Node(name: "Camera")
        let camera = CameraComponent()
        cameraNode.addComponent(camera)
        cameraNode.position = Vector3(0, 0, 5)
        camera.setAspect(width: 800, height: 600)
        scene.root.addChild(cameraNode)

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let payload = RenderSnapshotInspector.inspect(snapshot: snapshot)

        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertEqual(summary["totalEntityCount"] as? Int, 0)
        XCTAssertNotNil(payload["lights"] as? [[String: Any]])
    }

    @MainActor
    func testNameFilterAndDeterminism() throws {
        let (scene, camera) = makeSceneWithCube()
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)

        let filtered = RenderSnapshotInspector.inspect(snapshot: snapshot, filter: AuthoringWorldFilter(nameGlobs: ["nope*"]))
        let summary = try XCTUnwrap(filtered["summary"] as? [String: Any])
        XCTAssertEqual(summary["matchedEntityCount"] as? Int, 0)

        let a = try RenderSnapshotInspector.inspectJSON(snapshot: snapshot, sourcePath: "F.ascene")
        let b = try RenderSnapshotInspector.inspectJSON(snapshot: snapshot, sourcePath: "F.ascene")
        XCTAssertEqual(a, b)
    }
}
