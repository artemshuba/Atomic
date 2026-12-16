import XCTest

@testable import AtomicBase

/// Where cached surface shadows give way to the maps after a caster moved, as `surface_shadow_select` picks the texels
/// to trace again there.
final class SurfaceShadowRegionsTests: XCTestCase {
    private typealias Probe = SurfaceShadowSelectionProbe

    private let box = AxisAlignedBoundingBox(min: Vector3(-0.5, 0, -0.5), max: Vector3(0.5, 1, 0.5))

    func testTheSurfacesUnderAMovedBoxArePickedAndNoneFar() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let margin = regions.margin

        let picked = try Probe().pick(
            [
                .init(SIMD3(0, 0, 0)),
                .init(SIMD3(0.6, 0, 0)),  // within the margin
                .init(SIMD3(0.5 + margin * 1.5, 0, 0)),  // where the maps' share falls to none
                .init(SIMD3(0.5 + margin * 2.2, 0, 0)),
                .init(SIMD3(3, 0, 0)),
                .init(SIMD3(0, 2, 0))  // over the box: its rays to the sun lead away from it
            ],
            regions: regions, lights: [Probe.sun])

        XCTAssertEqual(picked, [[0, 1, 2]])
    }

    func testALampPicksOnlyWhatLiesBehindTheBox() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let lamp = GPURTShadowLight(positionOrDirectionAndType: SIMD4(-3, 0.5, 0, 0), params: SIMD4(0.01, 10, 0, 0))
        let near = GPURTShadowLight(positionOrDirectionAndType: SIMD4(2, 0.5, 0, 0), params: SIMD4(0.01, 10, 0, 0))

        let points: [Probe.Point] = [.init(SIMD3(3, 0.5, 0)), .init(SIMD3(-2, 0.5, 0)), .init(SIMD3(3, 0.5, 6))]

        XCTAssertEqual(try Probe().pick(points, regions: regions, lights: [lamp, near]), [[0], [1]],
                       "A lamp short of the box casts no shadow of it")
    }

    func testTheSkyIsTracedAgainWithinItsReachOfAMovedBoxOnly() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let reach = 0.5 + SurfaceShadowRegions.skyReach

        let picked = try Probe().pick(
            [
                .init(SIMD3(0, 0.5, 0)),  // inside the box
                .init(SIMD3(reach, 0.5, 0)),
                .init(SIMD3(reach + regions.margin + 0.1, 0.5, 0))
            ],
            regions: regions, lights: [Probe.sky])

        XCTAssertTrue(Probe.sky.isSky)
        XCTAssertEqual(picked, [[0, 1]])
    }

    func testAWideLampWidensTheRegion() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let small = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 3, 0, 0), params: SIMD4(0.01, 10, 0, 0))
        let wide = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 3, 0, 0), params: SIMD4(0.8, 10, 0, 0))

        XCTAssertEqual(try Probe().pick([.init(SIMD3(3.7, -2, 0))], regions: regions, lights: [small, wide]),
                       [[], [0]])
    }

    /// Lists longer than a SIMD group hold every picked texel once.
    func testEveryTexelIsListedOnce() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let points = (0..<10_000).map { index in
            Probe.Point(SIMD3(index.isMultiple(of: 3) ? 0 : 50, 0, 0))
        }

        XCTAssertEqual(try Probe().pick(points, regions: regions, lights: [Probe.sun]),
                       [points.indices.filter { $0.isMultiple(of: 3) }])
    }

    func testMoreBoxesThanTheUniformsHoldAreJoined() throws {
        let boxes = (0..<6).map { index in
            AxisAlignedBoundingBox(min: Vector3(Float(index), 0, 0), max: Vector3(Float(index) + 0.5, 1, 1))
        }
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: boxes + [boxes[0]], texelSize: 0.05))
        XCTAssertEqual(regions.boxes.count, 1)
        XCTAssertEqual(regions.boxes[0].min.x, 0)
        XCTAssertEqual(regions.boxes[0].max.x, 5.5)
        XCTAssertEqual(try XCTUnwrap(SurfaceShadowRegions(boxes: [boxes[0], boxes[0]], texelSize: 0)).boxes.count, 1)
        XCTAssertNil(SurfaceShadowRegions(boxes: [], texelSize: 0.05))
    }
}
