import XCTest
@testable import AtomicBase
import simd

final class QuaternionTests: XCTestCase {

    // MARK: - Helpers

    /// Reference rotation matrix using the engine's Z·Y·X Euler convention.
    private func eulerMatrix(_ e: Vector3) -> Matrix4x4 {
        Matrix4x4.rotationZ(e.z) * Matrix4x4.rotationY(e.y) * Matrix4x4.rotationX(e.x)
    }

    private func assertMatrixEqual(_ a: Matrix4x4, _ b: Matrix4x4, accuracy: Float = 1e-5, _ msg: String = "") {
        for i in 0..<16 {
            XCTAssertEqual(a[i], b[i], accuracy: accuracy, "element \(i) \(msg)")
        }
    }

    // MARK: - Euler ↔ quaternion ↔ matrix consistency

    func testEulerToQuaternionMatchesEulerMatrix() {
        let samples: [Vector3] = [
            Vector3(0, 0, 0),
            Vector3(0.3, 0, 0),
            Vector3(0, 0.7, 0),
            Vector3(0, 0, 1.1),
            Vector3(0.3, -0.7, 1.1),
            Vector3(-1.2, 0.4, -0.9)
        ]
        for e in samples {
            let q = Quaternion(eulerZYX: e)
            assertMatrixEqual(q.matrix, eulerMatrix(e), "euler \(e)")
        }
    }

    func testEulerRoundTripAwayFromPoles() {
        let samples: [Vector3] = [
            Vector3(0.3, -0.7, 1.1),
            Vector3(-1.2, 0.4, -0.9),
            Vector3(0.1, 1.3, -2.0)
        ]
        for e in samples {
            let back = Quaternion(eulerZYX: e).eulerZYX
            // Angles themselves should match away from the poles.
            XCTAssertEqual(back.x, e.x, accuracy: 1e-4, "roll \(e)")
            XCTAssertEqual(back.y, e.y, accuracy: 1e-4, "pitch \(e)")
            XCTAssertEqual(back.z, e.z, accuracy: 1e-4, "yaw \(e)")
        }
    }

    func testEulerRoundTripPreservesRotationAtGimbalPoles() {
        // At |pitch| = π/2 the X/Z split is ambiguous; the *rotation* must still round-trip even if
        // the individual angles differ.
        let poles: [Vector3] = [
            Vector3(0.6, .pi / 2, 0.9),
            Vector3(-0.4, -(.pi / 2), 1.3),
            Vector3(0, .pi / 2, 0)
        ]
        for e in poles {
            let q = Quaternion(eulerZYX: e)
            let requantized = Quaternion(eulerZYX: q.eulerZYX)
            assertMatrixEqual(requantized.matrix, q.matrix, accuracy: 1e-4, "pole \(e)")
        }
    }

    // MARK: - Axis-angle

    func testAxisAngleRotatesVector() {
        // 90° about +Y takes +Z to +X (right-handed, engine convention).
        let q = Quaternion(axis: Vector3(0, 1, 0), angle: .pi / 2)
        let v = Vector4(0, 0, 1, 0)
        let r = q.matrix * v
        XCTAssertEqual(r.x, 1, accuracy: 1e-5)
        XCTAssertEqual(r.y, 0, accuracy: 1e-5)
        XCTAssertEqual(r.z, 0, accuracy: 1e-5)
    }

    func testZeroAxisYieldsIdentity() {
        let q = Quaternion(axis: .zero, angle: 1.0)
        XCTAssertEqual(q, .identity)
    }

    // MARK: - Multiplication order

    func testMultiplicationComposesLikeMatrices() {
        let a = Quaternion(axis: Vector3(0, 1, 0), angle: 0.7)
        let b = Quaternion(axis: Vector3(1, 0, 0), angle: -0.4)
        assertMatrixEqual((a * b).matrix, a.matrix * b.matrix, "compose")
    }

    // MARK: - Matrix round-trip

    func testMatrixRoundTrip() {
        let q = Quaternion(eulerZYX: Vector3(0.3, -0.7, 1.1))
        let back = Quaternion(rotationMatrix: q.matrix)
        // Quaternions q and -q are the same rotation; compare via matrices.
        assertMatrixEqual(back.matrix, q.matrix, "matrix round-trip")
    }

    // MARK: - Slerp

    func testSlerpEndpoints() {
        let a = Quaternion(axis: Vector3(0, 1, 0), angle: 0.0)
        let b = Quaternion(axis: Vector3(0, 1, 0), angle: 1.0)
        assertMatrixEqual(Quaternion.slerp(a, b, 0).matrix, a.matrix, "slerp t=0")
        assertMatrixEqual(Quaternion.slerp(a, b, 1).matrix, b.matrix, "slerp t=1")
    }

    func testSlerpMidpointIsHalfAngle() {
        let a = Quaternion(axis: Vector3(0, 1, 0), angle: 0.0)
        let b = Quaternion(axis: Vector3(0, 1, 0), angle: 1.2)
        let mid = Quaternion.slerp(a, b, 0.5)
        let expected = Quaternion(axis: Vector3(0, 1, 0), angle: 0.6)
        assertMatrixEqual(mid.matrix, expected.matrix, accuracy: 1e-5, "slerp midpoint")
    }

    func testNormalizedIsUnit() {
        let q = Quaternion(2, 0, 0, 2).normalized()
        XCTAssertEqual(q.length(), 1, accuracy: 1e-6)
    }
}
