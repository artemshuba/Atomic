import XCTest
@testable import AtomicBase

final class RayTriangleTests: XCTestCase {
    /// A ray straight down `-Z` through the centroid of a `z = 0` triangle hits at the centroid with
    /// barycentrics `(1/3, 1/3, 1/3)`.
    func testRayHitsTriangleCentroidWithEqualBarycentrics() {
        let v0 = Vector3(-1, -1, 0)
        let v1 = Vector3(1, -1, 0)
        let v2 = Vector3(0, 1, 0)
        // Centroid of the triangle in the XY plane.
        let centroid = (v0 + v1 + v2) / 3
        let ray = Ray(origin: Vector3(centroid.x, centroid.y, 5), direction: Vector3(0, 0, -1))

        let hit = RayTriangle.intersect(ray: ray, v0: v0, v1: v1, v2: v2)

        let unwrapped = try? XCTUnwrap(hit)
        XCTAssertNotNil(unwrapped)
        XCTAssertEqual(unwrapped?.distance ?? -1, 5, accuracy: 0.0001)
        // Ray hits the centroid → barycentrics all 1/3.
        XCTAssertEqual(unwrapped?.u ?? -1, 1.0 / 3.0, accuracy: 0.0001)
        XCTAssertEqual(unwrapped?.v ?? -1, 1.0 / 3.0, accuracy: 0.0001)
        XCTAssertEqual(unwrapped?.w ?? -1, 1.0 / 3.0, accuracy: 0.0001)
    }

    /// Barycentrics reconstruct the hit point: `v0*w + v1*u + v2*v` equals the ray hit.
    func testBarycentricsReconstructHitPoint() {
        let ray = Ray(origin: Vector3(0.2, -0.1, 3), direction: Vector3(0, 0, -1))
        let v0 = Vector3(-2, -2, 0)
        let v1 = Vector3(2, -2, 0)
        let v2 = Vector3(0, 2, 0)

        let hit = try? XCTUnwrap(RayTriangle.intersect(ray: ray, v0: v0, v1: v1, v2: v2))
        let h = try? XCTUnwrap(hit)
        let reconstructed = v0 * (h!.w) + v1 * (h!.u) + v2 * (h!.v)

        XCTAssertEqual(reconstructed.x, 0.2, accuracy: 0.0001)
        XCTAssertEqual(reconstructed.y, -0.1, accuracy: 0.0001)
        XCTAssertEqual(reconstructed.z, 0, accuracy: 0.0001)
    }

    /// A ray that passes outside the triangle (but through its plane) misses.
    func testRayOutsideTriangleMisses() {
        let ray = Ray(origin: Vector3(5, 5, 5), direction: Vector3(0, 0, -1))
        let v0 = Vector3(-1, -1, 0)
        let v1 = Vector3(1, -1, 0)
        let v2 = Vector3(0, 1, 0)

        XCTAssertNil(RayTriangle.intersect(ray: ray, v0: v0, v1: v1, v2: v2))
    }

    /// A ray parallel to the triangle plane misses (zero determinant).
    func testRayParallelToTriangleMisses() {
        let ray = Ray(origin: Vector3(0, 0, 1), direction: Vector3(1, 0, 0))
        let v0 = Vector3(-1, -1, 0)
        let v1 = Vector3(1, -1, 0)
        let v2 = Vector3(0, 1, 0)

        XCTAssertNil(RayTriangle.intersect(ray: ray, v0: v0, v1: v1, v2: v2))
    }

    /// A triangle behind the ray origin (negative t) is not reported.
    func testTriangleBehindRayMisses() {
        let ray = Ray(origin: Vector3(0, 0, 5), direction: Vector3(0, 0, 1))
        let v0 = Vector3(-1, -1, 0)
        let v1 = Vector3(1, -1, 0)
        let v2 = Vector3(0, 1, 0)

        XCTAssertNil(RayTriangle.intersect(ray: ray, v0: v0, v1: v1, v2: v2))
    }

    /// A back-facing triangle (reversed winding) still intersects: the test is double-sided.
    func testBackFacingTriangleStillHits() {
        let ray = Ray(origin: Vector3(0, 0, 5), direction: Vector3(0, 0, -1))
        // Reversed winding relative to a +Z front face.
        let v0 = Vector3(-1, -1, 0)
        let v1 = Vector3(0, 1, 0)
        let v2 = Vector3(1, -1, 0)

        let hit = RayTriangle.intersect(ray: ray, v0: v0, v1: v1, v2: v2)
        XCTAssertNotNil(hit)
        XCTAssertEqual(hit?.distance ?? -1, 5, accuracy: 0.0001)
    }
}
