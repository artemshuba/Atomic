import XCTest
@testable import AtomicFoundation

final class FrustumTests: XCTestCase {
    func testIntersectsBoundsInsideCameraFrustum() {
        let frustum = makeDefaultFrustum()
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(-0.5, -0.5, -5.5),
            max: Vector3(0.5, 0.5, -4.5)
        )

        XCTAssertTrue(frustum.intersects(bounds))
    }

    func testRejectsBoundsBehindCamera() {
        let frustum = makeDefaultFrustum()
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(-0.5, -0.5, 1),
            max: Vector3(0.5, 0.5, 2)
        )

        XCTAssertFalse(frustum.intersects(bounds))
    }

    func testRejectsBoundsBeyondFarPlane() {
        let frustum = makeDefaultFrustum()
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(-0.5, -0.5, -16),
            max: Vector3(0.5, 0.5, -15)
        )

        XCTAssertFalse(frustum.intersects(bounds))
    }

    func testRejectsBoundsOutsideSidePlane() {
        let frustum = makeDefaultFrustum()
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(20, -0.5, -5.5),
            max: Vector3(21, 0.5, -4.5)
        )

        XCTAssertFalse(frustum.intersects(bounds))
    }

    func testIntersectsBoundsCrossingSidePlane() {
        let frustum = makeDefaultFrustum()
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(4.5, -0.5, -5.5),
            max: Vector3(5.5, 0.5, -4.5)
        )

        XCTAssertTrue(frustum.intersects(bounds))
    }

    func testIntersectsBoundsContainingCamera() {
        let frustum = makeDefaultFrustum()
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(-1, -1, -1),
            max: Vector3(1, 1, 1)
        )

        XCTAssertTrue(frustum.intersects(bounds))
    }

    private func makeDefaultFrustum() -> Frustum {
        let projection = Matrix4x4.perspective(
            fovY: .pi / 2,
            aspect: 1,
            near: 0.1,
            far: 10
        )
        return Frustum(viewProjectionMatrix: projection * Matrix4x4.identity())
    }
}
