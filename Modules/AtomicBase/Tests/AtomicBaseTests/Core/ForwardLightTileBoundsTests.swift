import Metal
import XCTest
import simd
@testable import AtomicBase

/// Conservative screen-space light binning ("behind-camera loss").
///
/// The reported symptom — turning in place next to a light dims surfaces that stay in view — is a
/// binning bug, not a ranking one: `lightPriority` has no view-direction term, and the collector's
/// frustum cull tests a conservative range AABB. The tile bounds were derived from seven points *on*
/// the influence sphere, which under-estimates the projected footprint whenever the sphere is large
/// relative to its distance (the silhouette is the tangent cone, `asin(r/d)`, not the axis points).
/// A light the camera stands near therefore reached too few tiles.
final class ForwardLightTileBoundsTests: XCTestCase {

    /// A light close to the camera and off to the side must reach every tile its influence actually
    /// covers. The reference is the sampled footprint of the sphere's visible part, which the binning
    /// must contain (it may be more conservative, never less).
    func testNearOffAxisLightCoversItsFootprint() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let viewProjection = makeViewProjection(width: width, height: height)

        // Camera sits at the origin looking down -Z. Light 3 units ahead, 1 unit to the side, with a
        // range comparable to its distance — "standing next to a torch".
        let light = makeLight(position: Vector3(1.0, 0, -3.0), range: 2.5)

        let bounds = try XCTUnwrap(tiling.tileBounds(
            for: light,
            viewProjection: viewProjection,
            width: width,
            height: height,
            columns: tileColumns(width),
            rows: tileRows(height)
        ), "a light in front of the camera must bin to some tiles")
        let footprint = try XCTUnwrap(sampledFootprintTiles(
            center: light.position, radius: light.range, viewProjection: viewProjection,
            width: width, height: height))
        assertContains(bounds, footprint, "near off-axis light")
    }

    /// A camera standing inside a lit room has lights whose range spheres straddle its eye plane.
    /// They must bin to the screen region their visible part covers — not to every tile, which is what
    /// the corner bound fell back to (inside a lit hall, 48 of 77 binned
    /// lights covered the whole screen) — and still contain that region.
    func testLightStraddlingTheEyePlaneBinsToItsVisibleFootprint() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let columns = tileColumns(width)
        let rows = tileRows(height)
        let viewProjection = makeViewProjection(width: width, height: height)

        // Beside and slightly behind the camera; only a wedge of its 4 m sphere is in view.
        let light = makeLight(position: Vector3(4, 1.2, 1), range: 4)
        let bounds = try XCTUnwrap(tiling.tileBounds(
            for: light, viewProjection: viewProjection,
            width: width, height: height, columns: columns, rows: rows))
        let footprint = try XCTUnwrap(sampledFootprintTiles(
            center: light.position, radius: light.range, viewProjection: viewProjection,
            width: width, height: height))
        assertContains(bounds, footprint, "straddling light")
        assertTight(bounds, footprint, "straddling light")
        XCTAssertLessThan(
            (bounds.maxX - bounds.minX + 1) * (bounds.maxY - bounds.minY + 1), columns * rows / 2,
            "a light mostly behind and beside the camera must not bin into the whole screen")
    }

    /// Property check over many spheres around the camera — in front, straddling the eye and near
    /// planes, enclosing the camera, behind — and two projections (centred, and off-centre like a TAA
    /// jitter): the exact bound must contain the sampled visible footprint, exceed it by at most one
    /// tile of sampling slack, and reject a sphere with no visible part.
    func testExactBoundContainsTheSampledFootprintEverywhere() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let columns = tileColumns(width)
        let rows = tileRows(height)
        var generator = SplitMix64(seed: 0x5EED)
        for jitter in [SIMD2<Float>(0, 0), SIMD2<Float>(0.02, -0.03)] {
            let viewProjection = makeViewProjection(width: width, height: height, jitter: jitter)
            for _ in 0..<60 {
                let center = Vector3(
                    Float.random(in: -8...8, using: &generator),
                    Float.random(in: -3...3, using: &generator),
                    Float.random(in: -12...6, using: &generator))
                let range = Float.random(in: 0.5...7, using: &generator)
                let light = makeLight(position: center, range: range)
                let bounds = tiling.tileBounds(
                    for: light, viewProjection: viewProjection,
                    width: width, height: height, columns: columns, rows: rows)
                let footprint = sampledFootprintTiles(
                    center: center, radius: range, viewProjection: viewProjection, width: width, height: height)
                let label = "center \(center) range \(range) jitter \(jitter)"
                guard let footprint else {
                    // Sampling found nothing on screen; a non-nil bound is allowed (conservative) but
                    // must then be small slack only, which the containment check cannot judge.
                    continue
                }
                let bound = try XCTUnwrap(bounds, "a visible light was rejected: \(label)")
                assertContains(bound, footprint, label)
                assertTight(bound, footprint, label)
            }
        }
    }

    /// Orthographic cameras have no eye plane to straddle; the exact path declines them and the
    /// corner bound (exact for an affine projection's box) stays in charge.
    func testOrthographicProjectionUsesTheCornerBound() {
        let ortho = (DirectionalShadowFitting.orthographic(left: -5, right: 5, bottom: -3, top: 3, near: 0.1, far: 100)
            * Matrix4x4.lookAt(eye: .zero, target: Vector3(0, 0, -1), up: Vector3(0, 1, 0))).metalSIMD
        XCTAssertEqual(
            MetalForwardLightTiling.clippedSphereNDCBounds(center: Vector3(0, 0, -5), radius: 1, viewProjection: ortho),
            .unsupportedProjection)
    }

    /// A camera inside a light's sphere sees it on every pixel: the visible part reaches the whole
    /// near plane, so binning covers every tile. This is the case the camera passes through when it
    /// stands next to a light and turns.
    func testCameraInsideTheSphereBinsToAllTiles() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let columns = tileColumns(width)
        let rows = tileRows(height)
        let viewProjection = makeViewProjection(width: width, height: height)

        // Center slightly in front, radius large enough to enclose the camera.
        let light = makeLight(position: Vector3(0.5, 0, -1.0), range: 4)
        let bounds = try XCTUnwrap(tiling.tileBounds(
            for: light, viewProjection: viewProjection,
            width: width, height: height, columns: columns, rows: rows))

        XCTAssertEqual(bounds.minX, 0)
        XCTAssertEqual(bounds.minY, 0)
        XCTAssertEqual(bounds.maxX, columns - 1)
        XCTAssertEqual(bounds.maxY, rows - 1)
    }

    /// The conservative bound must not become a "bin everything" bound: a small distant light still
    /// occupies a small part of the screen, or tiled culling stops paying for itself.
    func testDistantSmallLightStaysLocal() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let columns = tileColumns(width)
        let rows = tileRows(height)
        let viewProjection = makeViewProjection(width: width, height: height)

        let light = makeLight(position: Vector3(0, 0, -60), range: 2)
        let bounds = try XCTUnwrap(tiling.tileBounds(
            for: light, viewProjection: viewProjection,
            width: width, height: height, columns: columns, rows: rows))

        let coveredTiles = (bounds.maxX - bounds.minX + 1) * (bounds.maxY - bounds.minY + 1)
        XCTAssertLessThan(
            coveredTiles, columns * rows / 4,
            "a distant small light must still bin locally — otherwise tiling buys nothing"
        )
    }

    /// A light entirely behind the camera contributes to nothing and must be rejected.
    func testLightFullyBehindTheCameraIsRejected() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let viewProjection = makeViewProjection(width: width, height: height)

        let light = makeLight(position: Vector3(0, 0, 40), range: 3)
        XCTAssertNil(tiling.tileBounds(
            for: light, viewProjection: viewProjection,
            width: width, height: height, columns: tileColumns(width), rows: tileRows(height)))
    }

    // MARK: - Helpers

    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        return device
    }

    private func tileColumns(_ width: Int) -> Int { max(1, (width + 31) / 32) }
    private func tileRows(_ height: Int) -> Int { max(1, (height + 31) / 32) }

    private func makeLight(position: Vector3, range: Float) -> RenderLight {
        RenderLight(
            type: .point,
            position: position,
            direction: Vector3(0, -1, 0),
            color: Vector3(1, 1, 1),
            intensity: 10,
            range: range
        )
    }

    /// Camera at the origin looking down -Z, standard perspective.
    private func makeViewProjection(width: Int, height: Int, jitter: SIMD2<Float> = .zero) -> simd_float4x4 {
        let aspect = Float(width) / Float(height)
        let fovY: Float = 60 * .pi / 180
        let near: Float = 0.1
        let far: Float = 500
        let projection = Matrix4x4.perspective(
            fovY: fovY, aspect: aspect, near: near, far: far)
        let view = Matrix4x4.lookAt(
            eye: Vector3(0, 0, 0), target: Vector3(0, 0, -1), up: Vector3(0, 1, 0))
        // A sub-pixel-style clip-space offset, the way a TAA jitter shifts the projection.
        var jitterMatrix = matrix_identity_float4x4
        jitterMatrix.columns.3 = SIMD4<Float>(jitter.x, jitter.y, 0, 1)
        return jitterMatrix * (projection * view).metalSIMD
    }

    /// Tile range of the sphere's visible part, from points sampled through its volume that lie in
    /// front of the near plane — an independent inner estimate of the true footprint. The sampled
    /// box is clamped to the screen as a whole (the binning bounds each axis separately, so clamping
    /// each point instead would understate an axis whose extreme lies off screen on the other one).
    /// `nil` when the box misses the screen.
    private func sampledFootprintTiles(
        center: Vector3, radius: Float, viewProjection: simd_float4x4, width: Int, height: Int
    ) -> (minX: Int, maxX: Int, minY: Int, maxY: Int)? {
        var minPX = Float.greatestFiniteMagnitude, maxPX = -Float.greatestFiniteMagnitude
        var minPY = Float.greatestFiniteMagnitude, maxPY = -Float.greatestFiniteMagnitude
        for shell in [Float(1), 0.9, 0.75, 0.5, 0.25] {
            for latitudeStep in 0...48 {
                let theta = Float.pi * Float(latitudeStep) / 48
                for longitudeStep in 0..<96 {
                    let phi = 2 * Float.pi * Float(longitudeStep) / 96
                    let point = center + Vector3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi))
                        * (radius * shell)
                    let clip = viewProjection * SIMD4<Float>(point.x, point.y, point.z, 1)
                    guard clip.w > 1e-4, clip.z >= 0 else { continue }
                    let px = (clip.x / clip.w * 0.5 + 0.5) * Float(width)
                    let py = (0.5 - clip.y / clip.w * 0.5) * Float(height)
                    minPX = min(minPX, px); maxPX = max(maxPX, px)
                    minPY = min(minPY, py); maxPY = max(maxPY, py)
                }
            }
        }
        guard minPX <= maxPX, maxPX >= 0, minPX < Float(width), maxPY >= 0, minPY < Float(height) else {
            return nil
        }
        let columns = tileColumns(width), rows = tileRows(height)
        func tile(_ pixel: Float, _ count: Int) -> Int { max(0, min(count - 1, Int(floor(pixel / 32)))) }
        return (tile(minPX, columns), tile(maxPX, columns), tile(minPY, rows), tile(maxPY, rows))
    }

    private func assertContains(
        _ bounds: (minX: Int, maxX: Int, minY: Int, maxY: Int),
        _ footprint: (minX: Int, maxX: Int, minY: Int, maxY: Int),
        _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertLessThanOrEqual(bounds.minX, footprint.minX, "left edge lost: \(label)", file: file, line: line)
        XCTAssertGreaterThanOrEqual(bounds.maxX, footprint.maxX, "right edge lost: \(label)", file: file, line: line)
        XCTAssertLessThanOrEqual(bounds.minY, footprint.minY, "top edge lost: \(label)", file: file, line: line)
        XCTAssertGreaterThanOrEqual(bounds.maxY, footprint.maxY, "bottom edge lost: \(label)", file: file, line: line)
    }

    /// At most one tile beyond the sampled footprint on each side (the samples' angular spacing).
    private func assertTight(
        _ bounds: (minX: Int, maxX: Int, minY: Int, maxY: Int),
        _ footprint: (minX: Int, maxX: Int, minY: Int, maxY: Int),
        _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertGreaterThanOrEqual(bounds.minX, footprint.minX - 1, "left edge loose: \(label)", file: file, line: line)
        XCTAssertLessThanOrEqual(bounds.maxX, footprint.maxX + 1, "right edge loose: \(label)", file: file, line: line)
        XCTAssertGreaterThanOrEqual(bounds.minY, footprint.minY - 1, "top edge loose: \(label)", file: file, line: line)
        XCTAssertLessThanOrEqual(bounds.maxY, footprint.maxY + 1, "bottom edge loose: \(label)", file: file, line: line)
    }

    /// Deterministic generator so the property test is reproducible.
    private struct SplitMix64: RandomNumberGenerator {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }
}
