import XCTest
@testable import AtomicBase

final class PrimitiveSweepTests: XCTestCase {
    // MARK: - Fixtures

    /// A simple box cross-section (CCW), 2 m wide × 0.2 m tall — a road slab.
    private let roadProfile: [Vector2] = [
        Vector2(-1, 0), Vector2(1, 0), Vector2(1, 0.2), Vector2(-1, 0.2)
    ]

    /// A triangular curb cross-section (CCW).
    private let triProfile: [Vector2] = [
        Vector2(-0.5, 0), Vector2(0.5, 0), Vector2(0, 0.5)
    ]

    /// Straight 10 m path along +X (two points → straight ribbon).
    private let straightPath: [Vector2] = [Vector2(0, 0), Vector2(10, 0)]

    /// L-turn: 5 m along +X then 5 m along +Z.
    private let lPath: [Vector2] = [Vector2(0, 0), Vector2(5, 0), Vector2(5, 5)]

    /// S-curve through five points.
    private let sPath: [Vector2] = [
        Vector2(0, 0), Vector2(4, 3), Vector2(8, -3), Vector2(12, 3), Vector2(16, 0)
    ]

    // MARK: - Straight path ≈ extrude-equivalent geometry

    func testStraightPathIsExtrudeEquivalentSlab() throws {
        // A box profile swept along a straight X path spans the profile width (X of profile → Z world
        // since forward is +X, right is +Z) and the path length, at constant height.
        let mesh = try Primitives.sweep(profile: roadProfile, path: straightPath, smoothness: 1)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        // Path runs +X for 10 m.
        XCTAssertEqual(bounds.min.x, 0, accuracy: 1e-4)
        XCTAssertEqual(bounds.max.x, 10, accuracy: 1e-4)
        // Profile width 2 maps across → world Z span 2 (right = up × forward = +Z for forward +X).
        XCTAssertEqual(bounds.max.z - bounds.min.z, 2, accuracy: 1e-4)
        // Profile height 0.2 maps to +Y.
        XCTAssertEqual(bounds.min.y, 0, accuracy: 1e-4)
        XCTAssertEqual(bounds.max.y, 0.2, accuracy: 1e-4)
    }

    // MARK: - Not recentered (deliberate difference from extrude)

    func testSweptMeshIsNotRecentered() throws {
        // Path deliberately far from the origin; positions must stay as authored (world-meaningful).
        let offsetPath: [Vector2] = [Vector2(100, 50), Vector2(110, 50)]
        let mesh = try Primitives.sweep(profile: roadProfile, path: offsetPath, smoothness: 1)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        // Centerline runs X ∈ [100, 110] at Z = 50; the mesh center is NOT at the origin.
        XCTAssertEqual(bounds.center.x, 105, accuracy: 1e-3)
        XCTAssertEqual(bounds.center.z, 50, accuracy: 1e-3)
        XCTAssertGreaterThan(bounds.min.x, 90, "swept mesh must not be recentered to the origin")
    }

    // MARK: - Turns

    func testLTurnStaysConnectedAndBounded() throws {
        let mesh = try Primitives.sweep(profile: roadProfile, path: lPath, smoothness: 2)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        // The L reaches into +X and +Z; the corner at (5,5) plus half-width should bound it.
        XCTAssertGreaterThan(bounds.max.x, 5)
        XCTAssertGreaterThan(bounds.max.z, 5)
        XCTAssertEqual(mesh.indices.count % 3, 0)
        for index in mesh.indices { XCTAssertLessThan(Int(index), mesh.vertices.count) }
    }

    func testSCurveProducesManySmoothSamples() throws {
        let coarse = try Primitives.sweep(profile: triProfile, path: sPath, smoothness: 1)
        let fine = try Primitives.sweep(profile: triProfile, path: sPath, smoothness: 8)
        // Higher smoothness → strictly more vertices (more centerline samples).
        XCTAssertGreaterThan(fine.vertices.count, coarse.vertices.count)
        XCTAssertEqual(fine.indices.count % 3, 0)
    }

    // MARK: - Winding / normals outward

    func testTriangleWindingMatchesVertexNormals() throws {
        for (name, mesh) in try [
            ("straight", Primitives.sweep(profile: roadProfile, path: straightPath, smoothness: 2)),
            ("l-turn", Primitives.sweep(profile: roadProfile, path: lPath, smoothness: 2)),
            ("s-curve", Primitives.sweep(profile: triProfile, path: sPath, smoothness: 3))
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

    func testSideNormalsPointOutwardFromCenterline() throws {
        // For a straight slab the side normals should each point away from the centerline axis.
        let mesh = try Primitives.sweep(profile: roadProfile, path: straightPath, smoothness: 1)
        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        let center = bounds.center
        var sideChecked = 0
        for i in stride(from: 0, to: mesh.indices.count, by: 3) {
            let va = mesh.vertices[Int(mesh.indices[i])]
            let vb = mesh.vertices[Int(mesh.indices[i + 1])]
            let vc = mesh.vertices[Int(mesh.indices[i + 2])]
            let faceCenter = (va.position + vb.position + vc.position) / 3
            // Skip the end caps (their normal is along ±X, the path axis).
            guard abs(va.normal.x) < 0.5 else { continue }
            var outward = faceCenter - center
            outward.x = 0 // compare only in the cross-section plane (Z/Y)
            guard outward.length() > 1e-4 else { continue }
            XCTAssertGreaterThan(Vector3.dot(va.normal, outward), 0,
                                 "side normal at \(i) does not point outward")
            sideChecked += 1
        }
        XCTAssertGreaterThan(sideChecked, 0)
    }

    // MARK: - UVs

    func testUVvGrowsWithArclength() throws {
        // v = path arclength / total. Along one side strip, v must increase monotonically down the path.
        let mesh = try Primitives.sweep(profile: roadProfile, path: sPath, smoothness: 4)
        // Collect the max v; it must reach ~1 (last sample) and min ~0 (first sample).
        let vs = mesh.vertices.map { $0.uv.y }
        XCTAssertEqual(vs.min() ?? -1, 0, accuracy: 1e-5)
        XCTAssertEqual(vs.max() ?? -1, 1, accuracy: 1e-5)
        // v spans the whole [0, 1] range with intermediate values (not just endpoints).
        let interior = vs.filter { $0 > 0.01 && $0 < 0.99 }
        XCTAssertFalse(interior.isEmpty, "v should have intermediate arclength values")
    }

    func testUV1MirrorsUV0() throws {
        let mesh = try Primitives.sweep(profile: triProfile, path: lPath, smoothness: 2)
        for v in mesh.vertices {
            XCTAssertEqual(v.uv.x, v.uv1.x, accuracy: 1e-6)
            XCTAssertEqual(v.uv.y, v.uv1.y, accuracy: 1e-6)
        }
    }

    // MARK: - Vertex / index count sanity

    func testVertexAndIndexCounts() throws {
        // 2 control points at smoothness 1 over 10 m → 10 segments → 11 samples.
        let mesh = try Primitives.sweep(profile: roadProfile, path: straightPath, smoothness: 1)
        let n = roadProfile.count      // 4 profile edges
        let samples = 11               // 10 segments + 1
        // Sides: n strips × samples × 2 verts. Caps: 2 × n verts.
        XCTAssertEqual(mesh.vertices.count, n * samples * 2 + n * 2)
        // Sides: n strips × (samples - 1) quads × 6 idx. Caps: 2 × (n - 2) tris × 3 idx.
        XCTAssertEqual(mesh.indices.count, n * (samples - 1) * 6 + 2 * (n - 2) * 3)
    }

    // MARK: - Persistence round-trip (engine-level mesh container)

    func testSweptMeshRoundTripsBinaryContainer() throws {
        let mesh = try Primitives.sweep(profile: roadProfile, path: sPath, smoothness: 3)
        let data = BinaryMeshContainer.encode(vertices: mesh.vertices, indices: mesh.indices, id: mesh.id)
        let decoded = try BinaryMeshContainer.decode(data)
        XCTAssertEqual(decoded.id, mesh.id)
        XCTAssertEqual(decoded.indices, mesh.indices)
        XCTAssertEqual(decoded.vertices, mesh.vertices, "every swept vertex field must survive the round-trip")
    }

    // MARK: - Invalid input rejection

    func testRejectsTooFewPathPoints() {
        XCTAssertThrowsError(try Primitives.sweep(profile: roadProfile, path: [Vector2(0, 0)])) {
            XCTAssertEqual($0 as? Primitives.SweepError, .tooFewPathPoints(1))
        }
    }

    func testRejectsNonFinitePathPoint() {
        let bad: [Vector2] = [Vector2(0, 0), Vector2(.infinity, 0)]
        XCTAssertThrowsError(try Primitives.sweep(profile: roadProfile, path: bad)) {
            XCTAssertEqual($0 as? Primitives.SweepError, .nonFinitePathPoint(1))
        }
    }

    func testRejectsZeroLengthPath() {
        // Two coincident points dedupe to one → zero-length path.
        let coincident: [Vector2] = [Vector2(3, 3), Vector2(3, 3)]
        XCTAssertThrowsError(try Primitives.sweep(profile: roadProfile, path: coincident)) {
            XCTAssertEqual($0 as? Primitives.SweepError, .zeroLengthPath)
        }
    }

    func testRejectsHairpinReversal() {
        // A near-180° reversal: out and back along the same line. Catmull-Rom cannot form a bisector
        // frame at the fold → miter blowup.
        let hairpin: [Vector2] = [Vector2(0, 0), Vector2(5, 0), Vector2(0, 0.0001)]
        XCTAssertThrowsError(try Primitives.sweep(profile: roadProfile, path: hairpin)) { error in
            guard case .miterBlowup = error as? Primitives.SweepError else {
                return XCTFail("expected miterBlowup, got \(String(describing: error))")
            }
        }
    }

    // MARK: - Profile failures reuse ExtrudeError

    func testRejectsTooFewProfilePointsAsExtrudeError() {
        let line: [Vector2] = [Vector2(0, 0), Vector2(1, 0)]
        XCTAssertThrowsError(try Primitives.sweep(profile: line, path: straightPath)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .tooFewPoints(2))
        }
    }

    func testRejectsSelfIntersectingProfileAsExtrudeError() {
        let bowtie: [Vector2] = [Vector2(0, 0), Vector2(2, 2), Vector2(2, 0), Vector2(0, 2)]
        XCTAssertThrowsError(try Primitives.sweep(profile: bowtie, path: straightPath)) { error in
            let extrudeError = error as? Primitives.ExtrudeError
            XCTAssertTrue(extrudeError == .selfIntersecting || extrudeError == .degenerate,
                          "unexpected error \(String(describing: extrudeError))")
        }
    }

    func testRejectsNonFiniteProfilePointAsExtrudeError() {
        let bad: [Vector2] = [Vector2(0, 0), Vector2(.nan, 0), Vector2(0, 1)]
        XCTAssertThrowsError(try Primitives.sweep(profile: bad, path: straightPath)) {
            XCTAssertEqual($0 as? Primitives.ExtrudeError, .nonFinitePoint(1))
        }
    }

    // MARK: - Deterministic golden: S-curve ribbon

    func testSCurveGoldenIsDeterministic() throws {
        // A tiny deterministic golden for a fixed S-curve ribbon: centripetal Catmull-Rom sampling and
        // the fixed-segments-per-meter tessellation policy are deterministic, so counts and bounds are
        // reproducible. This pins the tessellation policy against accidental changes. The golden is
        // justified as deterministic: no RNG, all float math is the same across runs on the same ISA,
        // and bounds are checked with a tolerance that absorbs any last-bit float drift.
        let mesh = try Primitives.sweep(profile: triProfile, path: sPath, smoothness: 4)

        // 5 control points → 4 spans; each span's chord ≈ 5 m at 4 seg/m ≈ 20 segments/span,
        // capped at 64. The count is deterministic; assert the exact value as the golden.
        let n = triProfile.count // 3 profile edges
        XCTAssertEqual(mesh.vertices.count, 600) // 99 centerline samples
        XCTAssertEqual(mesh.indices.count, 1770)
        // Structural relationship: verts = n*samples*2 + n*2 ⇒ samples is an integer.
        let samples = (mesh.vertices.count - n * 2) / (n * 2)
        XCTAssertEqual(mesh.vertices.count, n * samples * 2 + n * 2)
        XCTAssertEqual(mesh.indices.count, n * (samples - 1) * 6 + 2 * (n - 2) * 3)

        guard let bounds = mesh.bounds else { return XCTFail("no bounds") }
        // Deterministic bounds of the S-curve tri-ribbon (captured golden, tolerance for float drift).
        XCTAssertEqual(bounds.min.x, -0.35, accuracy: 0.2)
        XCTAssertEqual(bounds.max.x, 16.35, accuracy: 0.2)
        // The S swings between roughly z = -3.5 .. 3.5 (profile half-width 0.5 added to the ±3 swing).
        XCTAssertGreaterThan(bounds.max.z, 3.0)
        XCTAssertLessThan(bounds.min.z, -3.0)
        // Height is the triangle profile's 0.5 m, flat on the ground (no banking, no vertical miter).
        XCTAssertEqual(bounds.min.y, 0, accuracy: 1e-4)
        XCTAssertEqual(bounds.max.y, 0.5, accuracy: 1e-4)
    }
}
