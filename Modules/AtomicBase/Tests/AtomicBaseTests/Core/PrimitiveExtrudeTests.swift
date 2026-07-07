import XCTest
@testable import AtomicBase

final class PrimitiveExtrudeTests: XCTestCase {
    // MARK: - Fixtures

    /// Right triangle profile (CCW), a gable roof cross-section.
    private let gable: [Vector2] = [
        Vector2(-1, 0), Vector2(1, 0), Vector2(0, 1)
    ]

    /// A concave L-shape (CCW).
    private let lShape: [Vector2] = [
        Vector2(0, 0), Vector2(2, 0), Vector2(2, 1),
        Vector2(1, 1), Vector2(1, 2), Vector2(0, 2)
    ]

    /// A concave U-shape (CCW): 8 vertices with a notch.
    private let uShape: [Vector2] = [
        Vector2(0, 0), Vector2(3, 0), Vector2(3, 3), Vector2(2, 3),
        Vector2(2, 1), Vector2(1, 1), Vector2(1, 3), Vector2(0, 3)
    ]

    // MARK: - Triangulation cases

    func testTriangleProfileProducesClosedPrism() throws {
        let mesh = try Primitives.extrude(profile: gable, depth: 2)
        // 3 side quads (12 verts) + 2 caps (3 verts each) = 18 verts.
        XCTAssertEqual(mesh.vertices.count, 3 * 4 + 3 * 2)
        // 3 side quads (6 idx) + 2 caps (1 tri each = 3 idx) = 24 indices.
        XCTAssertEqual(mesh.indices.count, 3 * 6 + 2 * 3)
        XCTAssertEqual(mesh.indices.count % 3, 0)
    }

    func testLShapeConcaveTriangulates() throws {
        let mesh = try Primitives.extrude(profile: lShape, depth: 1)
        let n = lShape.count
        // Sides: n quads. Caps: 2 × n verts. Cap triangles: (n - 2) each.
        XCTAssertEqual(mesh.vertices.count, n * 4 + n * 2)
        XCTAssertEqual(mesh.indices.count, n * 6 + 2 * (n - 2) * 3)
    }

    func testUShapeConcaveTriangulates() throws {
        let mesh = try Primitives.extrude(profile: uShape, depth: 1)
        let n = uShape.count
        XCTAssertEqual(mesh.vertices.count, n * 4 + n * 2)
        XCTAssertEqual(mesh.indices.count, n * 6 + 2 * (n - 2) * 3)
        // All indices in range.
        for index in mesh.indices { XCTAssertLessThan(Int(index), mesh.vertices.count) }
    }

    func testNearDegenerateThinSliverStillTriangulates() throws {
        // A very thin but non-zero-area triangle.
        let sliver: [Vector2] = [Vector2(0, 0), Vector2(1, 0), Vector2(0.5, 0.001)]
        let mesh = try Primitives.extrude(profile: sliver, depth: 1)
        XCTAssertEqual(mesh.indices.count, 3 * 6 + 2 * 3)
    }

    func testWindingIsAcceptedRegardlessOfProfileOrientation() throws {
        let ccw = try Primitives.extrude(profile: gable, depth: 1)
        let cw = try Primitives.extrude(profile: gable.reversed(), depth: 1)
        // Both normalize to CCW internally → identical topology.
        XCTAssertEqual(ccw.vertices.count, cw.vertices.count)
        XCTAssertEqual(ccw.indices.count, cw.indices.count)
    }

    // MARK: - Winding / normals outward

    func testAllTriangleWindingMatchesVertexNormals() throws {
        // Extends PrimitiveWindingTests convention: triangle normal must align with the shared vertex
        // normal for every face (caps + sides).
        for (name, mesh) in try [
            ("gable", Primitives.extrude(profile: gable, depth: 2)),
            ("l-shape", Primitives.extrude(profile: lShape, depth: 1)),
            ("u-shape", Primitives.extrude(profile: uShape, depth: 1.5))
        ] {
            var checked = 0
            for i in stride(from: 0, to: mesh.indices.count, by: 3) {
                let va = mesh.vertices[Int(mesh.indices[i])]
                let vb = mesh.vertices[Int(mesh.indices[i + 1])]
                let vc = mesh.vertices[Int(mesh.indices[i + 2])]
                let triNormal = Vector3.cross(vb.position - va.position, vc.position - va.position)
                guard triNormal.length() > 1e-6 else { continue }
                let vertexNormal = va.normal + vb.normal + vc.normal
                XCTAssertGreaterThan(
                    Vector3.dot(triNormal, vertexNormal), 0,
                    "\(name): triangle at \(i) wound against its normal"
                )
                checked += 1
            }
            XCTAssertGreaterThan(checked, 0, "\(name) should have non-degenerate triangles")
        }
    }

    func testSideNormalsPointOutwardFromCentroid() throws {
        // For a convex profile (gable), each side face's normal should point away from the mesh center.
        let mesh = try Primitives.extrude(profile: gable, depth: 2)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        let center = bounds.center
        var sideChecked = 0
        for i in stride(from: 0, to: mesh.indices.count, by: 3) {
            let va = mesh.vertices[Int(mesh.indices[i])]
            // Side faces have a normal with zero z; caps have |z| = 1.
            guard abs(va.normal.z) < 0.001 else { continue }
            let faceCenter = (va.position
                + mesh.vertices[Int(mesh.indices[i + 1])].position
                + mesh.vertices[Int(mesh.indices[i + 2])].position) / 3
            let outward = faceCenter - center
            XCTAssertGreaterThan(Vector3.dot(va.normal, outward), 0,
                                 "side normal at \(i) does not point outward")
            sideChecked += 1
        }
        XCTAssertGreaterThan(sideChecked, 0)
    }

    func testCapNormalsFaceZAxes() throws {
        let mesh = try Primitives.extrude(profile: lShape, depth: 3)
        var front = 0, back = 0
        for v in mesh.vertices {
            if v.normal.z > 0.999 { front += 1 }
            if v.normal.z < -0.999 { back += 1 }
        }
        XCTAssertEqual(front, lShape.count)
        XCTAssertEqual(back, lShape.count)
    }

    // MARK: - Centering & dimensions

    func testMeshIsCenteredOnOrigin() throws {
        // Profile intentionally offset from origin; result must recenter its bbox to (0,0,0).
        let offset: [Vector2] = [Vector2(5, 5), Vector2(7, 5), Vector2(6, 6)]
        let mesh = try Primitives.extrude(profile: offset, depth: 4)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        XCTAssertEqual(bounds.center.x, 0, accuracy: 1e-5)
        XCTAssertEqual(bounds.center.y, 0, accuracy: 1e-5)
        XCTAssertEqual(bounds.center.z, 0, accuracy: 1e-5)
    }

    func testDepthControlsZExtent() throws {
        let mesh = try Primitives.extrude(profile: gable, depth: 6)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        XCTAssertEqual(bounds.max.z - bounds.min.z, 6, accuracy: 1e-5)
        XCTAssertEqual(bounds.max.z, 3, accuracy: 1e-5)
        XCTAssertEqual(bounds.min.z, -3, accuracy: 1e-5)
    }

    func testProfileExtentControlsXY() throws {
        // Gable spans x ∈ [-1, 1] (width 2), y ∈ [0, 1] (height 1).
        let mesh = try Primitives.extrude(profile: gable, depth: 1)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        XCTAssertEqual(bounds.max.x - bounds.min.x, 2, accuracy: 1e-5)
        XCTAssertEqual(bounds.max.y - bounds.min.y, 1, accuracy: 1e-5)
    }

    // MARK: - UVs

    func testUV1MirrorsUV0() throws {
        let mesh = try Primitives.extrude(profile: uShape, depth: 2)
        for v in mesh.vertices {
            XCTAssertEqual(v.uv.x, v.uv1.x, accuracy: 1e-6)
            XCTAssertEqual(v.uv.y, v.uv1.y, accuracy: 1e-6)
        }
    }

    // MARK: - Invalid input rejection

    func testRejectsTooFewPoints() {
        XCTAssertThrowsError(try Primitives.extrude(profile: [Vector2(0, 0), Vector2(1, 0)], depth: 1)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .tooFewPoints(2))
        }
    }

    func testRejectsNonPositiveDepth() {
        XCTAssertThrowsError(try Primitives.extrude(profile: gable, depth: 0)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .invalidDepth(0))
        }
        XCTAssertThrowsError(try Primitives.extrude(profile: gable, depth: -2)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .invalidDepth(-2))
        }
    }

    func testRejectsCollinearDegenerateProfile() {
        let collinear: [Vector2] = [Vector2(0, 0), Vector2(1, 0), Vector2(2, 0)]
        XCTAssertThrowsError(try Primitives.extrude(profile: collinear, depth: 1)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .degenerate)
        }
    }

    func testRejectsNonFinitePoint() {
        let bad: [Vector2] = [Vector2(0, 0), Vector2(.nan, 0), Vector2(0, 1)]
        XCTAssertThrowsError(try Primitives.extrude(profile: bad, depth: 1)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .nonFinitePoint(1))
        }
    }

    func testRejectsSelfIntersectingProfile() {
        // A figure-eight / bowtie is not a simple polygon.
        let bowtie: [Vector2] = [
            Vector2(0, 0), Vector2(2, 2), Vector2(2, 0), Vector2(0, 2)
        ]
        XCTAssertThrowsError(try Primitives.extrude(profile: bowtie, depth: 1)) { error in
            // Either rejected as self-intersecting during ear clipping, or (depending on winding
            // cancellation) as degenerate — both are valid "no garbage mesh" outcomes.
            let extrudeError = error as? Primitives.ExtrudeError
            XCTAssertTrue(extrudeError == .selfIntersecting || extrudeError == .degenerate,
                          "unexpected error \(String(describing: extrudeError))")
        }
    }
}
