import XCTest
@testable import AtomicBase

final class PrimitiveWindingTests: XCTestCase {
    func testPrimitivesSphereUsesOutwardTriangleWinding() {
        let sphere = Primitives.sphere(
            radius: 1,
            latitudeSegments: 12,
            longitudeSegments: 18
        )

        assertOutwardSphereWinding(sphere)
    }

    func testLegacyGeneratedSphereUsesOutwardTriangleWinding() {
        let sphere = Mesh.generateSphere(radius: 1, rings: 12, sectors: 18)

        assertOutwardSphereWinding(sphere)
    }

    func testPrimitiveWindingMatchesGeneratedNormals() throws {
        let meshes: [(String, Mesh)] = try [
            ("triangle", Primitives.triangle()),
            ("quad", Primitives.quad(size: 2)),
            ("cube", Primitives.cube(size: 2)),
            ("plane", Primitives.plane(width: 2, depth: 3, segmentsX: 3, segmentsZ: 2)),
            ("sphere", Primitives.sphere(radius: 1, latitudeSegments: 12, longitudeSegments: 18)),
            ("grid", Primitives.grid(size: 2, divisions: 2, lineWidth: 0.05)),
            ("bounds", Primitives.bounds(AxisAlignedBoundingBox(min: Vector3(-1, -2, -3), max: Vector3(1, 2, 3)))),
            // Concave L-shape extrusion: exercises both caps (ear-clipped) and per-segment side faces.
            ("extrude", Primitives.extrude(
                profile: [Vector2(0, 0), Vector2(2, 0), Vector2(2, 1),
                          Vector2(1, 1), Vector2(1, 2), Vector2(0, 2)],
                depth: 1.5)),
            // L-turn road sweep: exercises mitered joints, along-path smoothing, and both end caps.
            ("sweep", Primitives.sweep(
                profile: [Vector2(-1, 0), Vector2(1, 0), Vector2(1, 0.2), Vector2(-1, 0.2)],
                path: [Vector2(0, 0), Vector2(5, 0), Vector2(5, 5)],
                smoothness: 2))
        ]

        for (name, mesh) in meshes {
            assertWindingMatchesVertexNormals(mesh, name: name)
        }
    }

    private func assertOutwardSphereWinding(_ mesh: Mesh, file: StaticString = #filePath, line: UInt = #line) {
        var checkedTriangleCount = 0

        for index in stride(from: 0, to: mesh.indices.count, by: 3) {
            let a = mesh.vertices[Int(mesh.indices[index])].position
            let b = mesh.vertices[Int(mesh.indices[index + 1])].position
            let c = mesh.vertices[Int(mesh.indices[index + 2])].position
            let triangleNormal = Vector3.cross(b - a, c - a)
            guard triangleNormal.length() > 0.000001 else {
                continue
            }

            let triangleCenter = (a + b + c) / 3
            XCTAssertGreaterThan(
                Vector3.dot(triangleNormal, triangleCenter),
                0,
                file: file,
                line: line
            )
            checkedTriangleCount += 1
        }

        XCTAssertGreaterThan(checkedTriangleCount, 0, file: file, line: line)
    }

    private func assertWindingMatchesVertexNormals(
        _ mesh: Mesh,
        name: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        var checkedTriangleCount = 0

        for index in stride(from: 0, to: mesh.indices.count, by: 3) {
            let vertexA = mesh.vertices[Int(mesh.indices[index])]
            let vertexB = mesh.vertices[Int(mesh.indices[index + 1])]
            let vertexC = mesh.vertices[Int(mesh.indices[index + 2])]
            let triangleNormal = Vector3.cross(vertexB.position - vertexA.position, vertexC.position - vertexA.position)
            guard triangleNormal.length() > 0.000001 else {
                continue
            }

            let generatedNormal = vertexA.normal + vertexB.normal + vertexC.normal
            XCTAssertGreaterThan(
                Vector3.dot(triangleNormal, generatedNormal),
                0,
                "\(name) triangle at index \(index) is wound against its generated normal",
                file: file,
                line: line
            )
            checkedTriangleCount += 1
        }

        XCTAssertGreaterThan(checkedTriangleCount, 0, "\(name) should contain non-degenerate triangles", file: file, line: line)
    }
}
