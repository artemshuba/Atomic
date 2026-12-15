import Metal
import simd
import XCTest

@testable import AtomicBase

/// Where cached surface shadows give way to the maps after a caster moved.
final class SurfaceShadowRegionsTests: XCTestCase {
    private let box = AxisAlignedBoundingBox(min: Vector3(-0.5, 0, -0.5), max: Vector3(0.5, 1, 0.5))

    func testGapIsHowFarTheRayMissesTheBox() {
        let lower = box.min.simd
        let upper = box.max.simd
        // Straight up through the box: inside by half its width.
        XCTAssertEqual(SurfaceShadowRegions.gap(from: SIMD3(0, -1, 0), along: SIMD3(0, 1, 0), reach: 10,
                                                lower: lower, upper: upper), -0.5, accuracy: 1.0e-5)
        // Straight up one metre beside it.
        XCTAssertEqual(SurfaceShadowRegions.gap(from: SIMD3(1.5, -1, 0), along: SIMD3(0, 1, 0), reach: 10,
                                                lower: lower, upper: upper), 1, accuracy: 1.0e-5)
        // Toward it, but the light is half a metre short of it.
        XCTAssertEqual(SurfaceShadowRegions.gap(from: SIMD3(0, -1, 0), along: SIMD3(0, 1, 0), reach: 0.5,
                                                lower: lower, upper: upper), 0.5, accuracy: 1.0e-5)
        // Away from it.
        XCTAssertGreaterThan(SurfaceShadowRegions.gap(from: SIMD3(0, -1, 0), along: SIMD3(0, -1, 0), reach: 10,
                                                      lower: lower, upper: upper), 0.9)
        // Diagonally through a corner.
        let diagonal = simd_normalize(SIMD3<Float>(1, 1, 0))
        XCTAssertLessThanOrEqual(SurfaceShadowRegions.gap(from: SIMD3(-1, -0.5, 0), along: diagonal, reach: 10,
                                                          lower: lower, upper: upper), 0)
    }

    func testTheSkyIsTracedAgainWithinItsReachOfAMovedBoxOnly() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let sky = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 1, 0, GPURTShadowLight.skyType),
                                   params: .zero)
        XCTAssertTrue(sky.isSky)
        XCTAssertEqual(regions.share(at: SIMD3(0, 0.5, 0), light: sky), 1, "inside the box")
        XCTAssertEqual(regions.share(at: SIMD3(0.5 + SurfaceShadowRegions.skyReach, 0.5, 0), light: sky), 1)
        XCTAssertEqual(regions.share(at: SIMD3(0.5 + SurfaceShadowRegions.skyReach + regions.margin + 0.1, 0.5, 0),
                                     light: sky), 0)
    }

    func testTheMapsTakeOverUnderAMovedBoxAndNowhereFar() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let sun = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 1, 0, 1), params: SIMD4(0.01, 0, 0, 0))
        XCTAssertEqual(regions.share(at: SIMD3(0, 0, 0), light: sun), 1)
        XCTAssertEqual(regions.share(at: SIMD3(0.6, 0, 0), light: sun), 1, "within the margin")
        XCTAssertEqual(regions.share(at: SIMD3(3, 0, 0), light: sun), 0)
        let between = regions.share(at: SIMD3(0.5 + regions.margin * 1.5, 0, 0), light: sun)
        XCTAssertGreaterThan(between, 0)
        XCTAssertLessThan(between, 1)
    }

    func testAWideLampWidensTheRegion() throws {
        let regions = try XCTUnwrap(SurfaceShadowRegions(boxes: [box], texelSize: 0.05))
        let point = SIMD3<Float>(2.5, -2, 0)
        let small = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 3, 0, 0), params: SIMD4(0.01, 10, 0, 0))
        let wide = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 3, 0, 0), params: SIMD4(0.8, 10, 0, 0))
        XCTAssertGreaterThan(regions.share(at: point, light: wide), regions.share(at: point, light: small))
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

    /// A moving caster asks for a new selection every frame; those it has left behind must not be worked through.
    func testACancelledSelectionPicksNothing() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let texel = LightmapAtlasLayout.Texel(position: SIMD4(0, 0, 0, 0), normal: SIMD4(0, 1, 0, 0))
        let texels = try XCTUnwrap(device.makeBuffer(bytes: [texel], length: MemoryLayout.stride(ofValue: texel),
                                                     options: .storageModeShared))
        let sun = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 1, 0, 1), params: SIMD4(0.01, 0, 0, 0))
        func makeSelection() -> SurfaceShadowTexelSelection {
            SurfaceShadowTexelSelection(regions: SurfaceShadowRegions(boxes: [box], texelSize: 0.05), lights: [sun],
                                        skies: nil, skyAim: 0, texels: texels, count: 1, device: device)
        }

        let wanted = makeSelection()
        wanted.run()
        guard case .finished(let lists) = wanted.result() else { return XCTFail("It ran to its end") }
        XCTAssertEqual(lists?.map(\.count), [1])

        let left = makeSelection()
        left.cancel()
        left.run()
        guard case .selecting = left.result() else { return XCTFail("It was cancelled") }
    }
}
