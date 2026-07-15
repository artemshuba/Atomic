import AtomicCollision
import XCTest

final class IndexedTriangleSurfaceTests: XCTestCase {
    func testEmptySurfaceIsExplicitlyValidAndRetainsSourceDomain() throws {
        let empty = try IndexedTriangleSurface(
            positions: [],
            triangleVertexIndices: [],
            renderVertexSourceIDs: [],
            sourceVertexCount: 0
        )
        XCTAssertTrue(empty.isEmpty)
        XCTAssertEqual(empty.triangleCount, 0)
        XCTAssertEqual(empty.positions, [])
        XCTAssertEqual(empty.triangles, [])

        let unusedSourceDomain = try IndexedTriangleSurface(
            positions: [],
            triangleVertexIndices: [],
            renderVertexSourceIDs: [],
            sourceVertexCount: 12
        )
        XCTAssertEqual(unusedSourceDomain.sourceVertexCount, 12)
        XCTAssertTrue(unusedSourceDomain.isEmpty)
    }

    func testPreservesInputOrderWindingSourceIDsAndFloatBits() throws {
        let positions = [
            SIMD3<Float>(1, 2, 3),
            SIMD3<Float>(-4, 5, -6),
            SIMD3<Float>(7, -8, 9)
        ]
        let surface = try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: [2, 0, 1],
            renderVertexSourceIDs: [9, 4, 7],
            sourceVertexCount: 10
        )
        XCTAssertEqual(surface.positions, positions)
        XCTAssertEqual(surface.triangleVertexIndices, [2, 0, 1])
        XCTAssertEqual(surface.renderVertexSourceIDs, [9, 4, 7])
        XCTAssertEqual(surface.triangleCount, 1)
        XCTAssertEqual(surface.triangles[0].ordinal, 0)
        XCTAssertEqual(surface.triangles[0].renderVertexIndices, SIMD3<Int>(2, 0, 1))
        XCTAssertEqual(surface.triangles[0].sourceVertexIDs, SIMD3<Int>(7, 9, 4))

        let bounds = surface.triangles[0].aabb
        XCTAssertEqual(bounds.minimum.x.bitPattern, Float(-4).nextDown.bitPattern)
        XCTAssertEqual(bounds.minimum.y.bitPattern, Float(-8).nextDown.bitPattern)
        XCTAssertEqual(bounds.minimum.z.bitPattern, Float(-6).nextDown.bitPattern)
        XCTAssertEqual(bounds.maximum.x.bitPattern, Float(7).nextUp.bitPattern)
        XCTAssertEqual(bounds.maximum.y.bitPattern, Float(5).nextUp.bitPattern)
        XCTAssertEqual(bounds.maximum.z.bitPattern, Float(9).nextUp.bitPattern)
    }

    func testSignedZeroSubnormalAndFiniteExtremesAreAcceptedAndPreserved() throws {
        let maximum = Float.greatestFiniteMagnitude
        let negativeZero = Float(bitPattern: 0x8000_0000)
        let positions = [
            SIMD3<Float>(-maximum, negativeZero, .leastNonzeroMagnitude),
            SIMD3<Float>(maximum, 0, -.leastNonzeroMagnitude),
            SIMD3<Float>(0, negativeZero, 0)
        ]
        let surface = try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: [0, 1, 2],
            renderVertexSourceIDs: [0, 1, 2],
            sourceVertexCount: 3
        )
        XCTAssertEqual(surface.positions[0].y.bitPattern, negativeZero.bitPattern)
        XCTAssertEqual(surface.positions[1].y.bitPattern, Float(0).bitPattern)
        XCTAssertEqual(surface.positions[2].y.bitPattern, negativeZero.bitPattern)
        let bounds = surface.triangles[0].aabb
        XCTAssertEqual(bounds.minimum.x, -maximum)
        XCTAssertEqual(bounds.maximum.x, maximum)
        XCTAssertTrue(bounds.minimum.x.isFinite)
        XCTAssertTrue(bounds.maximum.x.isFinite)
        XCTAssertEqual(bounds.minimum.y, -Float.leastNonzeroMagnitude)
        XCTAssertEqual(bounds.maximum.y, Float.leastNonzeroMagnitude)
    }

    func testInvalidCountsAndMappingsProduceTypedErrors() {
        assertSurfaceError(
            .invalidSourceVertexCount(-1),
            positions: [],
            indices: [],
            mapping: [],
            sourceVertexCount: -1
        )
        assertSurfaceError(
            .sourceMappingCountMismatch(renderVertexCount: 1, mappingCount: 0),
            positions: [.zero],
            indices: [],
            mapping: [],
            sourceVertexCount: 0
        )
        assertSurfaceError(
            .sourceVertexIDOutOfRange(
                renderVertexIndex: 0,
                sourceVertexID: 0,
                sourceVertexCount: 0
            ),
            positions: [.zero],
            indices: [],
            mapping: [0],
            sourceVertexCount: 0
        )
        assertSurfaceError(
            .sourceVertexIDOutOfRange(
                renderVertexIndex: 1,
                sourceVertexID: -1,
                sourceVertexCount: 3
            ),
            positions: [.zero, .zero],
            indices: [],
            mapping: [0, -1],
            sourceVertexCount: 3
        )
        assertSurfaceError(
            .sourceVertexIDOutOfRange(
                renderVertexIndex: 1,
                sourceVertexID: 3,
                sourceVertexCount: 3
            ),
            positions: [.zero, .zero],
            indices: [],
            mapping: [0, 3],
            sourceVertexCount: 3
        )
        for count in [1, 2, 4] {
            assertSurfaceError(
                .triangleIndexCountNotMultipleOfThree(count),
                positions: [.zero, .zero, .zero],
                indices: Array(repeating: 0, count: count),
                mapping: [0, 1, 2],
                sourceVertexCount: 3
            )
        }
    }

    func testEveryNonfinitePositionComponentProducesTypedError() {
        let cases: [(SIMD3<Float>, Int)] = [
            (SIMD3<Float>(.nan, 0, 0), 0),
            (SIMD3<Float>(0, .infinity, 0), 1),
            (SIMD3<Float>(0, 0, -.infinity), 2)
        ]
        for (position, componentIndex) in cases {
            assertSurfaceError(
                .nonFinitePosition(renderVertexIndex: 1, componentIndex: componentIndex),
                positions: [.zero, position, .zero],
                indices: [0, 1, 2],
                mapping: [0, 1, 2],
                sourceVertexCount: 3
            )
        }
    }

    func testInvalidRenderIndicesProduceTriangleAndCornerSpecificErrors() {
        let positions = [SIMD3<Float>.zero, .zero, .zero]
        assertSurfaceError(
            .renderVertexIndexOutOfRange(
                triangleOrdinal: 1,
                corner: 1,
                renderVertexIndex: -1,
                renderVertexCount: 3
            ),
            positions: positions,
            indices: [0, 1, 2, 0, -1, 2],
            mapping: [0, 1, 2],
            sourceVertexCount: 3
        )
        assertSurfaceError(
            .renderVertexIndexOutOfRange(
                triangleOrdinal: 1,
                corner: 2,
                renderVertexIndex: 3,
                renderVertexCount: 3
            ),
            positions: positions,
            indices: [0, 1, 2, 0, 1, 3],
            mapping: [0, 1, 2],
            sourceVertexCount: 3
        )
    }

    func testStructurallyCollapsedTrianglesReportRepeatedRenderOrSourceID() {
        let positions = [SIMD3<Float>.zero, .zero, .zero]
        assertSurfaceError(
            .repeatedRenderVertexIndex(triangleOrdinal: 0, renderVertexIndex: 0),
            positions: positions,
            indices: [0, 0, 2],
            mapping: [0, 1, 2],
            sourceVertexCount: 3
        )
        assertSurfaceError(
            .repeatedSourceVertexID(triangleOrdinal: 0, sourceVertexID: 4),
            positions: positions,
            indices: [0, 1, 2],
            mapping: [4, 4, 5],
            sourceVertexCount: 6
        )
    }

    func testDuplicateTriplesAcrossDifferentOrdinalsRemainValid() throws {
        let positions = (0..<6).map { SIMD3<Float>(Float($0), 0, 0) }
        let sourceDuplicate = try IndexedTriangleSurface(
            positions: positions,
            triangleVertexIndices: [0, 1, 2, 3, 4, 5],
            renderVertexSourceIDs: [0, 1, 2, 2, 1, 0],
            sourceVertexCount: 3
        )
        XCTAssertEqual(sourceDuplicate.triangleCount, 2)

        let renderDuplicate = try IndexedTriangleSurface(
            positions: Array(positions.prefix(3)),
            triangleVertexIndices: [0, 1, 2, 2, 1, 0],
            renderVertexSourceIDs: [0, 1, 2],
            sourceVertexCount: 3
        )
        XCTAssertEqual(renderDuplicate.triangleCount, 2)
    }

    private func assertSurfaceError(
        _ expected: IndexedTriangleSurfaceError,
        positions: [SIMD3<Float>],
        indices: [Int],
        mapping: [Int],
        sourceVertexCount: Int,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertThrowsError(
            try IndexedTriangleSurface(
                positions: positions,
                triangleVertexIndices: indices,
                renderVertexSourceIDs: mapping,
                sourceVertexCount: sourceVertexCount
            ),
            file: file,
            line: line
        ) { error in
            XCTAssertEqual(
                error as? IndexedTriangleSurfaceError,
                expected,
                file: file,
                line: line
            )
        }
    }
}
