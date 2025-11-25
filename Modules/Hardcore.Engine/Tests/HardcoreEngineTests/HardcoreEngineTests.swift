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
}
