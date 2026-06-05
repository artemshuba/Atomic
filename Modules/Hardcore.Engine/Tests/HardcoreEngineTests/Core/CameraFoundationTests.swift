import XCTest
import MetalKit
@testable import HardcoreEngine

final class CameraFoundationTests: XCTestCase {
    func testStandaloneCameraProjectionAliasesUseSameState() {
        let camera = Camera()
        camera.fieldOfViewYDegrees = 90
        camera.aspect = 16.0 / 9.0
        camera.near = 0.1
        camera.far = 500

        XCTAssertEqual(camera.fovY, Float.pi / 2, accuracy: 0.001)
        XCTAssertEqual(camera.projection.m[0], 1 / camera.aspect, accuracy: 0.001)
    }

    func testStandaloneCameraLookAtAlignsForward() {
        let camera = Camera(position: Vector3(0, 0, 0))
        camera.lookAt(target: Vector3(10, 0, 0))

        XCTAssertEqual(camera.forward.x, 1, accuracy: 0.001)
        XCTAssertEqual(camera.forward.y, 0, accuracy: 0.001)
        XCTAssertEqual(camera.forward.z, 0, accuracy: 0.001)
    }

    @MainActor
    func testCameraComponentViewMatrixInvertsNodeWorldMatrix() {
        let node = Node(name: "Camera")
        node.position = Vector3(0, 0, 5)

        let camera = CameraComponent()
        node.addComponent(camera)

        let cameraOriginInView = camera.viewMatrix * Vector4(0, 0, 5, 1)
        XCTAssertEqual(cameraOriginInView.x, 0, accuracy: 0.001)
        XCTAssertEqual(cameraOriginInView.y, 0, accuracy: 0.001)
        XCTAssertEqual(cameraOriginInView.z, 0, accuracy: 0.001)
        XCTAssertEqual(cameraOriginInView.w, 1, accuracy: 0.001)

        let pointInFront = camera.viewMatrix * Vector4(0, 0, 4, 1)
        XCTAssertEqual(pointInFront.z, -1, accuracy: 0.001)
    }

    @MainActor
    func testCameraComponentProjectionSanitizesInvalidInput() {
        let camera = CameraComponent(fov: -1, near: -5, far: 0, aspect: 0)

        XCTAssertGreaterThan(camera.fieldOfViewYRadians, 0)
        XCTAssertGreaterThan(camera.near, 0)
        XCTAssertGreaterThan(camera.far, camera.near)
        XCTAssertGreaterThan(camera.aspect, 0)
    }

    @MainActor
    func testEngineDrawableSizeUpdatesActiveCameraAspect() {
        let renderer = SpyRenderer()
        let engine = Engine(renderer: renderer)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: .zero)

        engine.setScene(scene)
        engine.updateDrawableSize(to: CGSize(width: 1920, height: 1080))

        let camera = cameraNode.getComponent(CameraComponent.self)
        XCTAssertEqual(camera?.aspect ?? 0, 16.0 / 9.0, accuracy: 0.001)
    }
}

@MainActor
private final class SpyRenderer: Renderer {
    let device: MTLDevice = MTLCreateSystemDefaultDevice()!
    var isWireframeModeEnabled = false
    private(set) var didClearResourceCache = false

    func attachTo(view: MTKView) throws {}

    func updateDrawableSize(to size: CGSize) {}

    func render(scene: Scene) {}

    func clearResourceCache() {
        didClearResourceCache = true
    }
}
