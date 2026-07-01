import XCTest
@testable import AtomicBase

/// A cube-sphere procedural mesh (generic — any sphere wanting even surface
/// detail without UV-sphere pole pinch). Asserts topology, that every vertex sits on the sphere with an
/// outward unit normal, that no triangle is degenerate, determinism, and that it is far more even than
/// the UV sphere at the poles.
final class CubeSphereTests: XCTestCase {
    private func minTriangleArea(_ mesh: Mesh) -> Float {
        var minArea = Float.greatestFiniteMagnitude
        for t in stride(from: 0, to: mesh.indices.count, by: 3) {
            let p0 = mesh.vertices[Int(mesh.indices[t])].position
            let p1 = mesh.vertices[Int(mesh.indices[t + 1])].position
            let p2 = mesh.vertices[Int(mesh.indices[t + 2])].position
            minArea = min(minArea, Vector3.cross(p1 - p0, p2 - p0).length()) // 2× area; relative use only
        }
        return minArea
    }

    func testTopologyOnSphereWithOutwardNormals() {
        let radius: Float = 2
        let n = 8
        let mesh = Primitives.cubeSphere(radius: radius, subdivisions: n)

        XCTAssertEqual(mesh.vertices.count, 6 * (n + 1) * (n + 1))
        XCTAssertEqual(mesh.indices.count, 6 * n * n * 6)

        for v in mesh.vertices {
            XCTAssertEqual(v.position.length(), radius, accuracy: 1e-4, "every vertex lies on the sphere")
            XCTAssertEqual(v.normal.length(), 1, accuracy: 1e-4, "unit normal")
            XCTAssertGreaterThan(Vector3.dot(v.normal, v.position), 0, "normal points outward")
        }
        for index in mesh.indices {
            XCTAssertLessThan(Int(index), mesh.vertices.count)
        }
    }

    func testNoDegenerateTriangles() {
        let mesh = Primitives.cubeSphere(radius: 1, subdivisions: 6)
        XCTAssertEqual(mesh.indices.count % 3, 0)
        XCTAssertGreaterThan(minTriangleArea(mesh), 1e-5, "no pole-pinch / collapsed triangles")
    }

    func testDeterministic() {
        let a = Primitives.cubeSphere(radius: 1.5, subdivisions: 5)
        let b = Primitives.cubeSphere(radius: 1.5, subdivisions: 5)
        XCTAssertEqual(a.indices, b.indices)
        XCTAssertEqual(a.vertices.count, b.vertices.count)
        for (va, vb) in zip(a.vertices, b.vertices) {
            XCTAssertEqual(va.position, vb.position)
            XCTAssertEqual(va.normal, vb.normal)
        }
    }

    func testFarMoreEvenThanUVSphereAtPoles() {
        let cube = Primitives.cubeSphere(radius: 1, subdivisions: 24)
        let uv = Primitives.sphere(radius: 1, latitudeSegments: 24, longitudeSegments: 48)
        // The UV sphere's pole-row triangles collapse toward zero area; the cube-sphere has none.
        XCTAssertGreaterThan(minTriangleArea(cube), minTriangleArea(uv) * 5)
    }
}
