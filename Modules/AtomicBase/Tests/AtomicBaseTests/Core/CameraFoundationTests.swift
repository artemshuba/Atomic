import XCTest
import MetalKit
@testable import AtomicBase

final class CameraFoundationTests: XCTestCase {
    func testCameraProjectionAliasesUseSameState() {
        var projection = CameraProjection()
        projection.fieldOfViewYDegrees = 90
        projection.aspectRatio = 16.0 / 9.0
        projection.nearClip = 0.1
        projection.farClip = 500

        XCTAssertEqual(projection.fieldOfViewYRadians, Float.pi / 2, accuracy: 0.001)
        XCTAssertEqual(projection.matrix.m[0], 1 / projection.aspectRatio, accuracy: 0.001)
    }

    func testPrincipalPointOffsetDefaultsToSymmetricFrustum() {
        let projection = CameraProjection()
        XCTAssertEqual(projection.principalPointOffset, .zero)

        // With no offset, a point on the view axis projects to the drawable center.
        let clip = projection.matrix * Vector4(0, 0, -5, 1)
        XCTAssertEqual(clip.x / clip.w, 0, accuracy: 0.0001)
        XCTAssertEqual(clip.y / clip.w, 0, accuracy: 0.0001)
    }

    func testPrincipalPointOffsetShiftsOpticalCenterWithoutScaling() {
        var projection = CameraProjection(fieldOfViewYDegrees: 60, aspectRatio: 1.5, nearClip: 0.1, farClip: 100)
        let symmetricScaleX = projection.matrix.m[0]
        let symmetricScaleY = projection.matrix.m[5]

        projection.principalPointOffset = SIMD2<Float>(0.2, -0.3)

        // The frustum scale is unchanged — the offset only moves the center, never zooms.
        XCTAssertEqual(projection.matrix.m[0], symmetricScaleX, accuracy: 0.0001)
        XCTAssertEqual(projection.matrix.m[5], symmetricScaleY, accuracy: 0.0001)

        // A point on the view axis now projects to ndc = -offset.
        let clip = projection.matrix * Vector4(0, 0, -5, 1)
        XCTAssertEqual(clip.x / clip.w, -0.2, accuracy: 0.0001)
        XCTAssertEqual(clip.y / clip.w, 0.3, accuracy: 0.0001)
    }

    func testPrincipalPointOffsetSanitizesNonFinite() {
        var projection = CameraProjection()
        projection.principalPointOffset = SIMD2<Float>(.infinity, .nan)
        XCTAssertEqual(projection.principalPointOffset, .zero)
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

        // Invalid input is clamped to the documented defaults — assert the exact values, not just
        // "something positive".
        XCTAssertEqual(camera.fieldOfViewYRadians, CameraProjection.defaultFieldOfViewYDegrees * .pi / 180, accuracy: 0.0001)
        XCTAssertEqual(camera.near, CameraProjection.defaultNearClip, accuracy: 0.0001)
        XCTAssertEqual(camera.far, CameraProjection.defaultFarClip, accuracy: 0.0001)
        XCTAssertEqual(camera.aspect, CameraProjection.defaultAspectRatio, accuracy: 0.0001)
    }

    @MainActor
    func testRenderLoopDrawableSizeUpdatesActiveCameraAspect() {
        let renderer = SpyRenderer()
        let renderLoop = RenderLoop(renderer: renderer)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: .zero)

        renderLoop.setScene(scene)
        renderLoop.updateDrawableSize(to: CGSize(width: 1920, height: 1080))

        let camera = cameraNode.getComponent(CameraComponent.self)
        XCTAssertEqual(camera?.aspect ?? 0, 16.0 / 9.0, accuracy: 0.001)
    }

    /// A horizontal lens keeps its authored angle through the render loop's resizes, with no host
    /// code: the vertical field of view follows the drawable.
    @MainActor
    func testRenderLoopResizeKeepsAHorizontalLensAngle() throws {
        let renderLoop = RenderLoop(renderer: SpyRenderer())
        let scene = Scene()
        let cameraNode = scene.addCamera(position: .zero, fov: 60, fovAxis: .horizontal)
        renderLoop.setScene(scene)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        renderLoop.updateDrawableSize(to: CGSize(width: 1920, height: 1080))
        XCTAssertEqual(camera.fieldOfViewDegrees, 60, accuracy: 0.0001)
        XCTAssertEqual(camera.fieldOfViewYDegrees, 35.983_398, accuracy: 0.0005)

        renderLoop.updateDrawableSize(to: CGSize(width: 1000, height: 1000))
        XCTAssertEqual(camera.fieldOfViewDegrees, 60, accuracy: 0.0001)
        XCTAssertEqual(camera.fieldOfViewYDegrees, 60, accuracy: 0.0005)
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
