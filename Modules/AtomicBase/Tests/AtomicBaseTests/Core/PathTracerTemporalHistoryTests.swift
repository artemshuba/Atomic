import XCTest
@testable import AtomicBase

/// Locks the contract the path-tracer temporal-history reset relies on: a camera-only change must be
/// distinguishable from a scene-content change, so temporal history (ReSTIR reservoirs + the MetalFX
/// upscaler) is reset on a real discontinuity but preserved across continuous camera motion.
@MainActor
final class PathTracerTemporalHistoryTests: XCTestCase {
    private func makeScene(cubeX: Float) -> (Scene, CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60)
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        cube.position = Vector3(cubeX, 0, 0)
        // swiftlint:disable:next force_unwrapping
        return (scene, cameraNode.getComponent(CameraComponent.self)!)
    }

    func testCameraOnlyMotionIsNotAContentDiscontinuity() throws {
        let (scene, camera) = makeScene(cubeX: 0)
        let key1 = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        camera.node?.position = Vector3(1.5, 0.5, 6) // move only the camera
        let key2 = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(key1, key2, "moving the camera changes the key (accumulation restarts)")

        // The reset logic compares everything except the camera: copy key2's camera onto key1.
        var key1WithCamera2 = key1
        key1WithCamera2.camera = key2.camera
        XCTAssertEqual(key1WithCamera2, key2, "camera-only change must NOT count as a content discontinuity")
    }

    func testSceneContentChangeIsAContentDiscontinuity() throws {
        let (sceneA, cameraA) = makeScene(cubeX: 0)
        let (sceneB, cameraB) = makeScene(cubeX: 2) // moved geometry

        let keyA = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: sceneA, camera: cameraA))
        let keyB = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: sceneB, camera: cameraB))

        var keyAWithCameraB = keyA
        keyAWithCameraB.camera = keyB.camera
        XCTAssertNotEqual(keyAWithCameraB, keyB, "moved geometry must count as a content discontinuity")
    }
}
