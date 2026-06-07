import XCTest
@testable import AtomicFoundation

final class AtomicFoundationTests: XCTestCase {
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

    func testPrimitivesSphereCreatesUvSphereGeometry() {
        let latitudeSegments = 8
        let longitudeSegments = 12
        let sphere = Primitives.sphere(
            radius: 2,
            latitudeSegments: latitudeSegments,
            longitudeSegments: longitudeSegments
        )

        XCTAssertEqual(sphere.vertices.count, (latitudeSegments + 1) * (longitudeSegments + 1))
        XCTAssertEqual(sphere.indices.count, latitudeSegments * longitudeSegments * 6)
        XCTAssertTrue(sphere.vertices.allSatisfy { vertex in
            abs(vertex.normal.length() - 1) < 0.001
        })
        XCTAssertTrue(sphere.vertices.allSatisfy { vertex in
            vertex.uv.x >= 0 && vertex.uv.x <= 1 && vertex.uv.y >= 0 && vertex.uv.y <= 1
        })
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

    func testMeshCachesBoundsAtInitialization() {
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, 2, 0), color: .zero),
            Vertex(position: Vector3(3, -4, 5), color: .zero)
        ])

        XCTAssertEqual(mesh.bounds?.min, Vector3(-1, -4, 0))
        XCTAssertEqual(mesh.bounds?.max, Vector3(3, 2, 5))
    }

    func testMeshRefreshesCachedBoundsWhenVerticesChange() {
        var mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, -1), color: .zero),
            Vertex(position: Vector3(1, 1, 1), color: .zero)
        ])

        mesh.vertices = [
            Vertex(position: Vector3(2, 3, 4), color: .zero),
            Vertex(position: Vector3(5, 6, 7), color: .zero)
        ]

        XCTAssertEqual(mesh.bounds?.min, Vector3(2, 3, 4))
        XCTAssertEqual(mesh.bounds?.max, Vector3(5, 6, 7))
    }

    func testMeshRefreshesCachedBoundsWhenVertexElementChanges() {
        var mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, -1), color: .zero),
            Vertex(position: Vector3(1, 1, 1), color: .zero)
        ])

        mesh.vertices[1] = Vertex(position: Vector3(4, 5, 6), color: .zero)

        XCTAssertEqual(mesh.bounds?.min, Vector3(-1, -1, -1))
        XCTAssertEqual(mesh.bounds?.max, Vector3(4, 5, 6))
    }

    func testMeshCachedBoundsBecomeNilWhenVerticesBecomeEmpty() {
        var mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, -1), color: .zero),
            Vertex(position: Vector3(1, 1, 1), color: .zero)
        ])

        mesh.vertices = []

        XCTAssertNil(mesh.bounds)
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
