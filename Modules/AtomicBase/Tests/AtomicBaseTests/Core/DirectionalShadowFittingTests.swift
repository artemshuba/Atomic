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

    /// A caster far above the fitted slice (a roof slab over a ground-level cascade) must still land
    /// inside the map's depth range. The eye sits only `radius * 2 + 1` from the slice, so such a
    /// caster is behind the eye; clamping the near plane to a positive value used to clip it out of
    /// the shadow map entirely and its shadow vanished.
    func testCasterFarAboveSliceStaysInDepthRange() {
        // A small ground-level slice (radius ≈ a few meters)…
        let slice = AxisAlignedBoundingBox(min: Vector3(-4, 0, -4), max: Vector3(4, 2, 4))
        // …under a roof slab 67 m up; caster bounds span both.
        let roof = AxisAlignedBoundingBox(min: Vector3(-22, 66, -22), max: Vector3(22, 69, 22))
        let casters = AxisAlignedBoundingBox(
            min: Vector3(min(slice.min.x, roof.min.x), min(slice.min.y, roof.min.y), min(slice.min.z, roof.min.z)),
            max: Vector3(max(slice.max.x, roof.max.x), max(slice.max.y, roof.max.y), max(slice.max.z, roof.max.z))
        )
        for direction in [Vector3(0, -1, 0), Vector3(0.13, -1, 0.05)] {
            guard let fit = DirectionalShadowFitting.fitStableCascade(
                sliceCorners: slice.corners, casterBounds: casters, lightDirection: direction, mapSize: 1024
            ) else { XCTFail("expected a fit"); continue }
            for corner in roof.corners {
                let z = ndc(corner, through: fit.viewProjection).z
                XCTAssertGreaterThanOrEqual(z, -0.001, "roof corner clipped before the near plane for \(direction)")
                XCTAssertLessThanOrEqual(z, 1.001, "roof corner beyond the far plane for \(direction)")
            }
            // The slice itself must still map inside the depth range too.
            for corner in slice.corners {
                let z = ndc(corner, through: fit.viewProjection).z
                XCTAssertGreaterThanOrEqual(z, -0.001)
                XCTAssertLessThanOrEqual(z, 1.001)
            }
        }
    }

    /// Texel-grid stability: as the slice moves by a fraction of a texel (the camera panning), a fixed
    /// world point must move in the map by a whole number of texels — 0 or 1, never a fraction —
    /// otherwise every shadow edge crawls with the camera. The fit once snapped the slice centre in a
    /// view built around that same centre (always light-space (0, 0)), so the snap did nothing: the
    /// point drifted by the exact sub-texel shift, and an oblique light added whole-texel jumps.
    func testCameraPanMovesTheMapByWholeTexelsOnly() throws {
        let mapSize = 2048
        let casters = AxisAlignedBoundingBox(min: Vector3(-50, -1, -50), max: Vector3(50, 20, 50))
        let slice = AxisAlignedBoundingBox(min: Vector3(-4, 0, -4), max: Vector3(4, 2, 4)).corners
        let worldPoint = Vector3(1.3, 0, -0.7)
        for direction in [Vector3(0, -1, 0), Vector3(-0.4, -1, 0.6)] {
            let base = try XCTUnwrap(DirectionalShadowFitting.fitStableCascade(
                sliceCorners: slice, casterBounds: casters, lightDirection: direction, mapSize: mapSize))
            let texel = base.worldUnitsPerTexel
            let p0 = ndc(worldPoint, through: base.viewProjection)
            for (axis, shift) in [(Vector3(1, 0, 0), Float(0.1)), (Vector3(1, 0, 0), 0.37),
                                  (Vector3(1, 0, 0), 0.5), (Vector3(0, 0, 1), 0.25),
                                  (Vector3(0, 0, 1), 0.9), (Vector3(1, 0, 1), 3.3)] {
                let offset = axis * (texel * shift)
                let moved = try XCTUnwrap(DirectionalShadowFitting.fitStableCascade(
                    sliceCorners: slice.map { $0 + offset }, casterBounds: casters,
                    lightDirection: direction, mapSize: mapSize))
                XCTAssertEqual(moved.worldUnitsPerTexel, texel, "a pan must not resize the map")
                let p1 = ndc(worldPoint, through: moved.viewProjection)
                for delta in [(p1.x - p0.x) * Float(mapSize) / 2, (p1.y - p0.y) * Float(mapSize) / 2] {
                    XCTAssertEqual(
                        delta, delta.rounded(), accuracy: 0.01,
                        "a fixed world point moved \(delta) texels for a \(shift)-texel pan along "
                            + "\(axis) under light \(direction): the texel grid is not world-anchored")
                }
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

    // MARK: - Shadow reach

    /// A 1.8 m figure at the origin lit from the front and above (light travelling toward −Z at 45°),
    /// seen from 4 m in front: the top of its shadow lands about 2 m behind it on the floor.
    private let figure = AxisAlignedBoundingBox(min: Vector3(-0.3, 0, -0.2), max: Vector3(0.3, 1.8, 0.2))
    private let floor = AxisAlignedBoundingBox(min: Vector3(-10, -0.01, -10), max: Vector3(10, 0, 10))
    private let light = Vector3(0, -1, -1)

    func testShadowReachCoversTheShadowBehindTheCaster() {
        let reach = DirectionalShadowFitting.shadowReach(
            casterBounds: figure, receiverBounds: floor, lightDirection: light,
            cameraPosition: Vector3(0, 1, 4), cameraForward: Vector3(0, 0, -1))
        // The head's shadow reaches z = −0.2 − 1.81 (to the floor's underside): depth 4 + 2.01.
        XCTAssertEqual(reach, 6.01, accuracy: 1e-3)
        let castersOnly = DirectionalShadowFitting.shadowReach(
            casterBounds: figure, receiverBounds: nil, lightDirection: light,
            cameraPosition: Vector3(0, 1, 4), cameraForward: Vector3(0, 0, -1))
        XCTAssertEqual(castersOnly, 4.2, accuracy: 1e-4, "without receivers only the casters count, as before")
    }

    func testShadowReachStopsAtTheReceivers() {
        // A floor that ends 1 m behind the figure catches only part of the shadow.
        let shortFloor = AxisAlignedBoundingBox(min: Vector3(-10, -0.01, -1), max: Vector3(10, 0, 10))
        let reach = DirectionalShadowFitting.shadowReach(
            casterBounds: figure, receiverBounds: shortFloor, lightDirection: light,
            cameraPosition: Vector3(0, 1, 4), cameraForward: Vector3(0, 0, -1))
        XCTAssertEqual(reach, 5, accuracy: 1e-4)
        // Light travelling toward the camera throws the shadow forward: the casters still decide.
        let toward = DirectionalShadowFitting.shadowReach(
            casterBounds: figure, receiverBounds: floor, lightDirection: Vector3(0, -1, 1),
            cameraPosition: Vector3(0, 1, 4), cameraForward: Vector3(0, 0, -1))
        XCTAssertEqual(toward, 4.2, accuracy: 1e-4)
    }

    func testExitDistanceUsesTheSlabs() {
        let box = AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))
        XCTAssertEqual(try XCTUnwrap(DirectionalShadowFitting.exitDistance(
            from: Vector3(0, 0, 0), along: Vector3(1, 0, 0), through: box)), 1, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(DirectionalShadowFitting.exitDistance(
            from: Vector3(-3, 0, 0), along: Vector3(1, 0, 0), through: box)), 4, accuracy: 1e-6)
        XCTAssertNil(DirectionalShadowFitting.exitDistance(
            from: Vector3(-3, 3, 0), along: Vector3(1, 0, 0), through: box), "a ray parallel to a slab it is outside of")
        XCTAssertEqual(try XCTUnwrap(DirectionalShadowFitting.exitDistance(
            from: Vector3(-3, 3, 0), along: Vector3(1, -1, 0), through: box)), 4, accuracy: 1e-6,
            "a ray that misses the box still crosses its far faces (x = 1 and y = −1, both after 4)")
        XCTAssertNil(DirectionalShadowFitting.exitDistance(
            from: Vector3(3, 0, 0), along: Vector3(1, 0, 0), through: box), "a box behind the origin does not count")
    }
}
