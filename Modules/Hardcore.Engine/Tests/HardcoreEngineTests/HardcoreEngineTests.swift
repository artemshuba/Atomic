import XCTest
@testable import HardcoreEngine

final class HardcoreEngineTests: XCTestCase {
    func testVertexStride() {
        XCTAssertEqual(MemoryLayout<Vertex>.stride, 44, "Vertex stride must be 44 bytes")
    }
    
    func testPrimitivesCube() {
        let cube = Primitives.cube()
        XCTAssertEqual(cube.vertices.count, 24)
        XCTAssertEqual(cube.indices.count, 36)
    }

    func testPrimitivesGridCreatesThinTriangleLines() {
        let grid = Primitives.grid(size: 2, divisions: 2, lineWidth: 0.05)

        XCTAssertEqual(grid.vertices.count, 24)
        XCTAssertEqual(grid.indices.count, 36)
        XCTAssertTrue(grid.vertices.allSatisfy { $0.position.y == 0 })
    }

    func testPrimitivesGridAppliesMajorLineColor() {
        let majorColor = Vector3(1, 0, 0)
        let grid = Primitives.grid(
            size: 2,
            divisions: 2,
            lineWidth: 0.05,
            color: Vector3(0, 1, 0),
            majorLineEvery: 2,
            majorColor: majorColor
        )

        XCTAssertTrue(grid.vertices.contains { $0.color == majorColor })
    }

    func testPrimitivesBoundsCreatesEdgeGeometry() {
        let boundsMesh = Primitives.bounds(
            AxisAlignedBoundingBox(min: Vector3(-1, -2, -3), max: Vector3(1, 2, 3)),
            lineWidth: 0.1,
            color: Vector3(1, 0, 0)
        )

        XCTAssertEqual(boundsMesh.vertices.count, 288)
        XCTAssertEqual(boundsMesh.indices.count, 432)
        XCTAssertTrue(boundsMesh.vertices.allSatisfy { $0.color == Vector3(1, 0, 0) })
    }
    
    func testMatrixIdentity() {
        let m = Matrix4x4.identity()
        XCTAssertEqual(m.m[0], 1)
        XCTAssertEqual(m.m[5], 1)
        XCTAssertEqual(m.m[10], 1)
        XCTAssertEqual(m.m[15], 1)
    }
    
    func testVector3() {
        let v = Vector3(1, 2, 3)
        XCTAssertEqual(v.x, 1)
        XCTAssertEqual(v.y, 2)
        XCTAssertEqual(v.z, 3)
    }

    func testVectorTypesAreEquatable() {
        XCTAssertEqual(Vector2(1, 2), Vector2(1, 2))
        XCTAssertNotEqual(Vector2(1, 2), Vector2(2, 1))
        XCTAssertEqual(Vector3(1, 2, 3), Vector3(1, 2, 3))
        XCTAssertNotEqual(Vector3(1, 2, 3), Vector3(3, 2, 1))
        XCTAssertEqual(Vector4(1, 2, 3, 4), Vector4(1, 2, 3, 4))
        XCTAssertNotEqual(Vector4(1, 2, 3, 4), Vector4(4, 3, 2, 1))
    }
}
