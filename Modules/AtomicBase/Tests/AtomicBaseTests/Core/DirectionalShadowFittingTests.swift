import XCTest
@testable import AtomicBase

final class DirectionalShadowFittingTests: XCTestCase {

    /// Transforms a world point by a row-major matrix and returns the perspective-divided NDC.
    private func ndc(_ point: Vector3, through matrix: Matrix4x4) -> Vector3 {
        let clip = matrix * Vector4(point.x, point.y, point.z, 1)
        let w = abs(clip.w) > 1e-6 ? clip.w : 1
        return Vector3(clip.x / w, clip.y / w, clip.z / w)
    }

    func testFitReturnsNilForEmptyRegion() {
        XCTAssertNil(DirectionalShadowFitting.fit(worldPoints: [], lightDirection: Vector3(0, -1, 0)))
    }

    func testFitEnclosesTheRegionWithinClipSpace() {
        // A unit cube at the origin under a few light directions: every corner must land inside
        // the shadow map's clip volume (x,y ∈ [-1, 1], z ∈ [0, 1]) and the centre near the axis.
        let box = AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))
        let directions = [Vector3(0, -1, 0), Vector3(-0.5, -1, -0.3), Vector3(0.2, -1, 0.8)]

        for direction in directions {
            let vp = try? XCTUnwrap(DirectionalShadowFitting.fit(worldPoints: box.corners, lightDirection: direction))
            guard let vp else { continue }

            for corner in box.corners {
                let p = ndc(corner, through: vp)
                XCTAssertLessThanOrEqual(abs(p.x), 1.001, "corner x out of clip for \(direction)")
                XCTAssertLessThanOrEqual(abs(p.y), 1.001, "corner y out of clip for \(direction)")
                XCTAssertGreaterThanOrEqual(p.z, -0.001, "corner z < 0 for \(direction)")
                XCTAssertLessThanOrEqual(p.z, 1.001, "corner z > 1 for \(direction)")
            }

            let centre = ndc(box.center, through: vp)
            XCTAssertEqual(centre.x, 0, accuracy: 0.01, "centre off-axis x for \(direction)")
            XCTAssertEqual(centre.y, 0, accuracy: 0.01, "centre off-axis y for \(direction)")
            XCTAssertGreaterThan(centre.z, 0, "centre behind near plane for \(direction)")
            XCTAssertLessThan(centre.z, 1, "centre beyond far plane for \(direction)")
        }
    }

    func testSanitizedDirectionNormalizesAndFallsBack() {
        let normalized = DirectionalShadowFitting.sanitizedDirection(Vector3(0, -4, 0))
        XCTAssertEqual(normalized.length(), 1, accuracy: 1e-5)
        XCTAssertEqual(normalized.y, -1, accuracy: 1e-5)

        let fallback = DirectionalShadowFitting.sanitizedDirection(Vector3(0, 0, 0))
        XCTAssertEqual(fallback.x, 0, accuracy: 1e-6)
        XCTAssertEqual(fallback.y, -1, accuracy: 1e-6)
        XCTAssertEqual(fallback.z, 0, accuracy: 1e-6)
    }

    func testOrthographicMapsDepthIntoMetalClipRange() {
        let ortho = DirectionalShadowFitting.orthographic(
            left: -2, right: 2, bottom: -2, top: 2, near: 1, far: 5
        )
        // The view looks down -Z, so the near plane is at z = -near and the far at z = -far.
        XCTAssertEqual(ndc(Vector3(0, 0, -1), through: ortho).z, 0, accuracy: 1e-5)
        XCTAssertEqual(ndc(Vector3(0, 0, -5), through: ortho).z, 1, accuracy: 1e-5)
        // The left/right edges map to ±1 in x.
        XCTAssertEqual(ndc(Vector3(-2, 0, -1), through: ortho).x, -1, accuracy: 1e-5)
        XCTAssertEqual(ndc(Vector3(2, 0, -1), through: ortho).x, 1, accuracy: 1e-5)
    }
}
