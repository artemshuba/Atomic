//
//  LTCLightTablesTests.swift
//  AtomicBaseTests
//
// Coverage for the baked LTC (Linearly Transformed Cosines) area-light fit tables:
//  the committed binary assets load, upload to the expected texture shape, and carry the canonical
//  Heitz fit coefficients (value spot-checks, not just "something loaded").
//

import XCTest
import Metal
@testable import AtomicBase

final class LTCLightTablesTests: XCTestCase {

    private func makeTables() throws -> LTCLightTables {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard let tables = LTCLightTables(device: device) else {
            XCTFail("LTC baked tables failed to load — assets missing from the bundle?")
            throw XCTSkip("unreachable")
        }
        return tables
    }

    private func readTexel(_ texture: MTLTexture, x: Int, y: Int) -> SIMD4<Float> {
        var texel = SIMD4<Float>(repeating: .nan)
        withUnsafeMutableBytes(of: &texel) { raw in
            texture.getBytes(
                raw.baseAddress!,
                bytesPerRow: MemoryLayout<SIMD4<Float>>.size,
                from: MTLRegionMake2D(x, y, 1, 1),
                mipmapLevel: 0)
        }
        return texel
    }

    func testTablesLoadWithExpectedShape() throws {
        let tables = try makeTables()
        for texture in [tables.matrixTexture, tables.magnitudeTexture] {
            XCTAssertEqual(texture.width, LTCLightTables.size)
            XCTAssertEqual(texture.height, LTCLightTables.size)
            XCTAssertEqual(texture.pixelFormat, .rgba32Float)
        }
    }

    /// The matrix LUT must carry the canonical Heitz `tabMinv` coefficients packed as
    /// `(m00, m02, m11, m20)`, with `x = roughness`, `y = view angle`. Spot-check two known
    /// cells: the near-mirror smooth cell (0,0) is the isotropic scale ≈50000 with zero skew,
    /// and cell (0,1) — smooth roughness, second view-angle row — is the first fitted entry
    /// with a non-zero skew column. Wrong packing order or a transposed upload fails these.
    func testMatrixTableCarriesCanonicalFitCoefficients() throws {
        let tables = try makeTables()

        let smooth = readTexel(tables.matrixTexture, x: 0, y: 0)
        XCTAssertEqual(smooth.x, 50000.0039, accuracy: 0.5)   // m00
        XCTAssertEqual(smooth.y, 0.0, accuracy: 1e-5)         // m02
        XCTAssertEqual(smooth.z, 50000.0039, accuracy: 0.5)   // m11
        XCTAssertEqual(smooth.w, 0.0, accuracy: 1e-5)         // m20

        let fitted = readTexel(tables.matrixTexture, x: 0, y: 1)
        XCTAssertEqual(fitted.x, 49989.301, accuracy: 1.0)    // m00 row 1
        XCTAssertEqual(fitted.y, -0.0224460, accuracy: 1e-4)  // m02 row 1 (skew, negative)
        XCTAssertEqual(fitted.z, 50011.961, accuracy: 1.0)    // m11 row 1
        XCTAssertEqual(fitted.w, 1122.3552, accuracy: 0.5)    // m20 row 1
    }

    /// The magnitude LUT stores the fitted BRDF norm in `.r` (1.0 at the smooth/normal-incidence
    /// corner, strictly below 1 deep into the rough/grazing corner) with `.a == 1`.
    func testMagnitudeTableRangeAndCorners() throws {
        let tables = try makeTables()

        let smooth = readTexel(tables.magnitudeTexture, x: 0, y: 0)
        XCTAssertEqual(smooth.x, 1.0, accuracy: 1e-4)
        XCTAssertEqual(smooth.w, 1.0, accuracy: 1e-6)

        let roughGrazing = readTexel(tables.magnitudeTexture, x: LTCLightTables.size - 1,
                                     y: LTCLightTables.size - 1)
        XCTAssertGreaterThan(roughGrazing.x, 0.0)
        XCTAssertLessThan(roughGrazing.x, 1.0)
    }
}
