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
    /// covers. The reference is the analytic tangent-cone extent of the sphere, which the binning must
    /// contain (it may be more conservative, never less).
    func testNearOffAxisLightCoversItsTangentConeFootprint() throws {
        let device = try makeDevice()
        let tiling = MetalForwardLightTiling(device: device)
        let width = 640
        let height = 384
        let viewProjection = makeViewProjection(width: width, height: height)

        // Camera sits at the origin looking down -Z. Light 3 units ahead, 1 unit to the side, with a
        // range comparable to its distance — "standing next to a torch".
        let center = Vector3(1.0, 0, -3.0)
        let range: Float = 2.5
        let light = makeLight(position: center, range: range)

        let bounds = try XCTUnwrap(tiling.tileBounds(
            for: light,
            viewProjection: viewProjection,
            width: width,
            height: height,
            columns: tileColumns(width),
            rows: tileRows(height)
        ), "a light in front of the camera must bin to some tiles")

        let expected = tangentConePixelBounds(
            center: center, radius: range, viewProjection: viewProjection, width: width, height: height)
        let tileSize = 32
        XCTAssertLessThanOrEqual(
            bounds.minX, max(0, Int(floor(expected.minX / Float(tileSize)))),
            "left edge of the true footprint must be inside the binned tile range"
        )
        XCTAssertGreaterThanOrEqual(
            bounds.maxX, min(tileColumns(width) - 1, Int(floor(expected.maxX / Float(tileSize)))),
            "right edge of the true footprint must be inside the binned tile range"
        )
        XCTAssertLessThanOrEqual(
            bounds.minY, max(0, Int(floor(expected.minY / Float(tileSize)))))
        XCTAssertGreaterThanOrEqual(
            bounds.maxY, min(tileRows(height) - 1, Int(floor(expected.maxY / Float(tileSize)))))
    }

    /// A sphere straddling the eye plane can cover anything on screen; binning must fall back to all
    /// tiles rather than compute a meaningless projected box. This is the case the camera passes
    /// through when it turns next to a light.
    func testLightStraddlingTheEyePlaneBinsToAllTiles() throws {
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
    private func makeViewProjection(width: Int, height: Int) -> simd_float4x4 {
        let aspect = Float(width) / Float(height)
        let fovY: Float = 60 * .pi / 180
        let near: Float = 0.1
        let far: Float = 500
        let projection = Matrix4x4.perspective(
            fovY: fovY, aspect: aspect, near: near, far: far)
        let view = Matrix4x4.lookAt(
            eye: Vector3(0, 0, 0), target: Vector3(0, 0, -1), up: Vector3(0, 1, 0))
        return (projection * view).metalSIMD
    }

    /// Analytic pixel bounds of a sphere's projected silhouette, derived from the tangent cone rather
    /// than from points on the sphere — the reference the binning must contain.
    private func tangentConePixelBounds(
        center: Vector3,
        radius: Float,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int
    ) -> (minX: Float, maxX: Float, minY: Float, maxY: Float) {
        // Camera is at the origin looking down -Z in this fixture, so view space == world space.
        let distance = center.length()
        let sinHalf = min(0.999, radius / max(distance, 1e-4))
        let tanHalf = sinHalf / (1 - sinHalf * sinHalf).squareRoot()
        // Widen the center's projected position by the tangent half-angle expressed at the sphere's
        // depth: a conservative circle in the projection plane.
        let widened = radius / max(distance, 1e-4) * tanHalf * distance
        var minX = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude
        let expandedRadius = max(radius, widened)
        for dx in [-expandedRadius, expandedRadius] {
            for dy in [-expandedRadius, expandedRadius] {
                let point = center + Vector3(dx, dy, 0)
                let clip = viewProjection * SIMD4<Float>(point.x, point.y, point.z, 1)
                guard clip.w > 0.0001 else { continue }
                let ndc = SIMD2<Float>(clip.x / clip.w, clip.y / clip.w)
                let px = (ndc.x * 0.5 + 0.5) * Float(width)
                let py = (0.5 - ndc.y * 0.5) * Float(height)
                minX = min(minX, px); maxX = max(maxX, px)
                minY = min(minY, py); maxY = max(maxY, py)
            }
        }
        return (minX, maxX, minY, maxY)
    }
}
