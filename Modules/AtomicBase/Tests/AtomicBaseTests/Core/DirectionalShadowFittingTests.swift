import XCTest
@testable import AtomicBase

final class DirectionalShadowFittingTests: XCTestCase {

    /// Transforms a world point by a row-major matrix and returns the perspective-divided NDC.
    private func ndc(_ point: Vector3, through matrix: Matrix4x4) -> Vector3 {
        let clip = matrix * Vector4(point.x, point.y, point.z, 1)
        let w = abs(clip.w) > 1e-6 ? clip.w : 1
        return Vector3(clip.x / w, clip.y / w, clip.z / w)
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

    func testFrustumCornersOfIdentityAreTheNdcCube() {
        let corners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: .identity())
        XCTAssertEqual(corners.count, 8)
        // Near plane (z = 0) then far plane (z = 1), each (-,-),(+,-),(+,+),(-,+).
        XCTAssertEqual(corners[0], Vector3(-1, -1, 0))
        XCTAssertEqual(corners[2], Vector3(1, 1, 0))
        XCTAssertEqual(corners[4], Vector3(-1, -1, 1))
        XCTAssertEqual(corners[6], Vector3(1, 1, 1))
    }

    func testCascadeSplitsAreMonotonicAndEndAtFar() {
        let uniform = DirectionalShadowFitting.cascadeSplitDistances(near: 1, far: 100, count: 3, lambda: 0)
        XCTAssertEqual(uniform.count, 3)
        XCTAssertEqual(uniform[0], 34, accuracy: 1e-3)
        XCTAssertEqual(uniform[1], 67, accuracy: 1e-3)
        XCTAssertEqual(uniform[2], 100, accuracy: 1e-3)

        let log = DirectionalShadowFitting.cascadeSplitDistances(near: 1, far: 100, count: 3, lambda: 1)
        XCTAssertEqual(log.last!, 100, accuracy: 1e-3)
        XCTAssertLessThan(log[0], uniform[0], "logarithmic split should pack the first cascade nearer")
        XCTAssertLessThan(log[0], log[1])
        XCTAssertLessThan(log[1], log[2])
    }

    func testFrustumSliceInterpolatesAlongDepth() {
        let corners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: .identity())
        // The full [near, far] slice returns the original corners.
        let full = DirectionalShadowFitting.frustumSliceCorners(
            frustumCorners: corners, near: 1, far: 5, sliceNear: 1, sliceFar: 5
        )
        XCTAssertEqual(full[0], corners[0])
        XCTAssertEqual(full[7], corners[7])
        // A [1, 3] slice puts the far face halfway down each edge (t = 0.5).
        let half = DirectionalShadowFitting.frustumSliceCorners(
            frustumCorners: corners, near: 1, far: 5, sliceNear: 1, sliceFar: 3
        )
        XCTAssertEqual(half[0], corners[0])              // near face unchanged
        XCTAssertEqual(half[4], Vector3(-1, -1, 0.5))    // far face midpoint of edge 0
    }

    func testStableCascadeEnclosesItsSlice() {
        let box = AxisAlignedBoundingBox(min: Vector3(-2, -1, -3), max: Vector3(2, 1, 3))
        for direction in [Vector3(0, -1, 0), Vector3(-0.4, -1, 0.6)] {
            guard let fit = DirectionalShadowFitting.fitStableCascade(
                sliceCorners: box.corners, casterBounds: box, lightDirection: direction, mapSize: 1024
            ) else { XCTFail("expected a fit"); continue }
            XCTAssertGreaterThan(fit.worldUnitsPerTexel, 0)
            let vp = fit.viewProjection
            for corner in box.corners {
                let p = ndc(corner, through: vp)
                XCTAssertLessThanOrEqual(abs(p.x), 1.001, "slice corner x out of clip for \(direction)")
                XCTAssertLessThanOrEqual(abs(p.y), 1.001, "slice corner y out of clip for \(direction)")
                XCTAssertGreaterThanOrEqual(p.z, -0.001, "slice corner z < 0 for \(direction)")
                XCTAssertLessThanOrEqual(p.z, 1.001, "slice corner z > 1 for \(direction)")
            }
        }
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
