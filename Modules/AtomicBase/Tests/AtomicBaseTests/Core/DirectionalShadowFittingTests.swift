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

    // MARK: - Cascades that keep their size

    func testStableExtentKeepsItsValueUntilItNoLongerFits() {
        let first = DirectionalShadowFitting.stableExtent(100, previous: nil)
        XCTAssertGreaterThanOrEqual(first, 100 * DirectionalShadowFitting.extentHeadroom * 0.999)
        XCTAssertLessThan(first, 100 * DirectionalShadowFitting.extentHeadroom * powf(2, 1 / DirectionalShadowFitting.extentLadderSteps))
        // Small changes either way keep it.
        XCTAssertEqual(DirectionalShadowFitting.stableExtent(103, previous: first), first)
        XCTAssertEqual(DirectionalShadowFitting.stableExtent(first * 0.75, previous: first), first)
        // Growing past it, or shrinking well below it, re-fits; the new value is again on the ladder.
        let grown = DirectionalShadowFitting.stableExtent(first + 1, previous: first)
        XCTAssertGreaterThan(grown, first + 1)
        let shrunk = DirectionalShadowFitting.stableExtent(first * 0.5, previous: first)
        XCTAssertLessThan(shrunk, first)
        XCTAssertGreaterThanOrEqual(shrunk, first * 0.5)
        let rung = log2f(shrunk) * DirectionalShadowFitting.extentLadderSteps
        XCTAssertEqual(rung, rung.rounded(), accuracy: 1e-3, "a re-fitted extent sits on the ladder")
    }

    /// A camera 60 m over a town 2 km across, orbiting its target as a viewer drags it, a quarter of a
    /// degree a frame. The distance the cascades must cover changes every frame; the cascades change
    /// their size only in rare steps, and never back and forth.
    func testCascadesKeepTheirTexelSizeWhileTheCameraMoves() {
        let casters = AxisAlignedBoundingBox(min: Vector3(0, 0, 0), max: Vector3(2048, 40, 2048))
        let light = Vector3(-0.5, -0.75, -0.33)
        var history = DirectionalShadowFitting.CascadeHistory()
        var sizes: [[Float]] = []
        var reaches: [Float] = []
        for step in 0..<40 {
            let angle = Float(step) * 0.25 * .pi / 180
            let eye = Vector3(1000 + 60 * cos(angle), 60, 1000 + 60 * sin(angle))
            let target = Vector3(1000, 0, 1000)
            let view = Matrix4x4.lookAt(eye: eye, target: target, up: Vector3(0, 1, 0))
            let projection = Matrix4x4.perspective(fovY: 0.6, aspect: 16 / 9, near: 1, far: 12_000)
            let forward = (target - eye).normalized()
            let reach = DirectionalShadowFitting.shadowReach(
                casterBounds: casters, receiverBounds: casters, lightDirection: light,
                cameraPosition: eye, cameraForward: forward)
            let layout = DirectionalShadowFitting.fitCascades(
                inverseViewProjection: (projection * view).inverse, cameraNear: 1, cameraFar: 12_000, reach: reach,
                casterBounds: casters, lightDirection: light, mapSize: 2048, count: 2, lambda: 0.5, history: &history)
            XCTAssertGreaterThanOrEqual(layout.splitDepths.last!, reach + 0.5, "the cascades still reach every shadow")
            sizes.append(layout.texelWorldSizes)
            reaches.append(reach)
        }
        let changes = zip(sizes, sizes.dropFirst()).filter { $0 != $1 }.count
        let reachChanges = zip(reaches, reaches.dropFirst()).filter { $0 != $1 }.count
        XCTAssertGreaterThan(reachChanges, 30, "the needed distance changes nearly every frame")
        XCTAssertLessThanOrEqual(changes, 1, "texel sizes changed \(changes) times in 40 frames")
        XCTAssertEqual(Set(sizes.map { $0.first! }).count, changes + 1, "no size came back after it changed")
    }

    func testCascadesIgnoreSmallChangesOfTheNeededDistance() {
        let casters = AxisAlignedBoundingBox(min: Vector3(-50, 0, -50), max: Vector3(50, 10, 50))
        let view = Matrix4x4.lookAt(eye: Vector3(0, 20, 40), target: .zero, up: Vector3(0, 1, 0))
        let inverse = (Matrix4x4.perspective(fovY: 0.9, aspect: 1.5, near: 0.5, far: 500) * view).inverse
        var history = DirectionalShadowFitting.CascadeHistory()
        var first: DirectionalShadowFitting.CascadeLayout?
        for reach: Float in [120, 122.5, 118, 121, 119.5, 123, 117] {
            let layout = DirectionalShadowFitting.fitCascades(
                inverseViewProjection: inverse, cameraNear: 0.5, cameraFar: 500, reach: reach, casterBounds: casters,
                lightDirection: Vector3(0, -1, -0.3), mapSize: 1024, count: 3, lambda: 0.5, history: &history)
            if let first {
                XCTAssertEqual(layout.splitDepths, first.splitDepths)
                XCTAssertEqual(layout.texelWorldSizes, first.texelWorldSizes)
            } else {
                first = layout
            }
        }
    }

    func testFittedCascadesStillCoverTheirSlices() {
        let casters = AxisAlignedBoundingBox(min: Vector3(-50, 0, -50), max: Vector3(50, 10, 50))
        let view = Matrix4x4.lookAt(eye: Vector3(0, 20, 40), target: .zero, up: Vector3(0, 1, 0))
        let projection = Matrix4x4.perspective(fovY: 0.9, aspect: 1.5, near: 0.5, far: 500)
        let inverse = (projection * view).inverse
        var history = DirectionalShadowFitting.CascadeHistory(shadowFar: nil, radii: [])
        let layout = DirectionalShadowFitting.fitCascades(
            inverseViewProjection: inverse, cameraNear: 0.5, cameraFar: 500, reach: 120, casterBounds: casters,
            lightDirection: Vector3(0, -1, -0.3), mapSize: 1024, count: 3, lambda: 0.5, history: &history)
        let corners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: inverse)
        var sliceNear: Float = 0.5
        for (index, sliceFar) in layout.splitDepths.enumerated() {
            let slice = DirectionalShadowFitting.frustumSliceCorners(
                frustumCorners: corners, near: 0.5, far: 500, sliceNear: sliceNear, sliceFar: sliceFar)
            for corner in slice {
                let p = ndc(corner, through: layout.viewProjections[index])
                XCTAssertLessThanOrEqual(abs(p.x), 1.0001, "cascade \(index) leaves out a slice corner")
                XCTAssertLessThanOrEqual(abs(p.y), 1.0001, "cascade \(index) leaves out a slice corner")
            }
            sliceNear = sliceFar
        }
    }

    // MARK: - Visible depth

    func testVisibleDepthEndsWhereTheViewMeetsTheGround() throws {
        // 100 m up, looking 45° down at a flat ground 2 km wide: the view ends where its upper rays meet
        // the ground, a couple of hundred metres out, not at the ground's far edge.
        let ground = AxisAlignedBoundingBox(min: Vector3(-1000, -1, -1000), max: Vector3(1000, 0, 1000))
        let eye = Vector3(0, 100, 0)
        let target = Vector3(0, 0, -100)
        let view = Matrix4x4.lookAt(eye: eye, target: target, up: Vector3(0, 1, 0))
        let projection = Matrix4x4.perspective(fovY: Float.pi / 6, aspect: 1, near: 1, far: 12_000)
        let forward = (target - eye).normalized()
        let corners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: (projection * view).inverse)
        let range = try XCTUnwrap(DirectionalShadowFitting.visibleDepthRange(
            frustumCorners: corners, cameraPosition: eye, cameraForward: forward, bounds: ground))
        // The farthest ground point in view lies where a corner ray of the frustum meets the ground's top.
        let expectedFar = corners[4...7].compactMap { far -> Float? in
            let ray = far - eye
            guard ray.y < 0 else { return nil }
            // Through the ground's underside, 1 m below its top: the box ends there.
            return Vector3.dot(ray * (-(eye.y + 1) / ray.y), forward)
        }.max()!
        XCTAssertEqual(range.upperBound, expectedFar, accuracy: expectedFar * 0.001)
        XCTAssertLessThan(range.upperBound, 300, "far less than the ground's own far edge")
        XCTAssertGreaterThan(range.lowerBound, 90)
    }

    func testVisibleDepthReachesTheBoxWhenTheViewIsLevel() throws {
        let ground = AxisAlignedBoundingBox(min: Vector3(-1000, -1, -1000), max: Vector3(1000, 50, 1000))
        let eye = Vector3(0, 10, 0)
        let view = Matrix4x4.lookAt(eye: eye, target: Vector3(0, 10, -1), up: Vector3(0, 1, 0))
        let projection = Matrix4x4.perspective(fovY: 0.5, aspect: 1, near: 1, far: 12_000)
        let corners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: (projection * view).inverse)
        let range = try XCTUnwrap(DirectionalShadowFitting.visibleDepthRange(
            frustumCorners: corners, cameraPosition: eye, cameraForward: Vector3(0, 0, -1), bounds: ground))
        XCTAssertEqual(range.upperBound, 1000, accuracy: 1, "a level view sees to the box's far face")
        XCTAssertEqual(range.lowerBound, 1, accuracy: 0.01, "the camera is inside the box")
    }

    func testVisibleDepthIsNilForABoxOutOfView() {
        let box = AxisAlignedBoundingBox(min: Vector3(-1, -1, 5), max: Vector3(1, 1, 7))
        let view = Matrix4x4.lookAt(eye: .zero, target: Vector3(0, 0, -1), up: Vector3(0, 1, 0))
        let projection = Matrix4x4.perspective(fovY: 0.8, aspect: 1, near: 0.1, far: 100)
        let corners = DirectionalShadowFitting.frustumCornersWorld(inverseViewProjection: (projection * view).inverse)
        XCTAssertNil(DirectionalShadowFitting.visibleDepthRange(
            frustumCorners: corners, cameraPosition: .zero, cameraForward: Vector3(0, 0, -1), bounds: box))
    }
}
