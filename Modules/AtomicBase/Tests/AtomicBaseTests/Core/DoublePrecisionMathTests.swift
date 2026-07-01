import XCTest
@testable import AtomicBase

/// Large-coordinate precision: generic double-precision
/// math types. These assert exact round-trips and that double holds large world coordinates a single
/// `Float` cannot — the basis for camera-relative (floating-origin) rendering.
final class DoublePrecisionMathTests: XCTestCase {
    private let au = 1.495978707e11 // 1 astronomical unit in metres — a representative large coordinate.

    func testVector3WidenNarrowRoundTripIsExact() {
        let f = Vector3(1.5, -2.25, 3.75) // exactly representable in Float
        XCTAssertEqual(Vector3(Vector3D(f)), f, "float → double → float must be lossless")
    }

    func testDoubleRebasingHoldsPrecisionWhereFloatCollapses() {
        let point = Vector3D(au + 1, au + 2, au + 3)
        let origin = Vector3D(au, au, au)

        // Rebasing onto a nearby origin is exact in double.
        let rel = point - origin
        XCTAssertEqual(rel.x, 1, accuracy: 1e-6)
        XCTAssertEqual(rel.y, 2, accuracy: 1e-6)
        XCTAssertEqual(rel.z, 3, accuracy: 1e-6)

        // A single Float cannot even distinguish `au + 1` from `au` (ULP at ~1.5e11 is ~16384):
        XCTAssertEqual(Float(au + 1), Float(au), "Float precision has collapsed at this magnitude")

        // The whole point: narrow to Float AFTER rebasing → small, accurate coordinates.
        XCTAssertEqual(Vector3(rel), Vector3(1, 2, 3))
    }

    func testCameraRelativeTransformStaysAccurateAtScale() {
        // A world-space object far from the origin, then a camera-relative rebase (move the origin to
        // the camera) — the resulting Float matrix has small, accurate translation near the camera.
        let world = Matrix4x4D.translation(Vector3D(au + 5, au - 7, au + 11))
        let worldToCamera = Matrix4x4D.translation(Vector3D(-au, -au, -au))
        let relative = Matrix4x4(worldToCamera * world)

        XCTAssertEqual(relative[3], 5, accuracy: 1e-3)
        XCTAssertEqual(relative[7], -7, accuracy: 1e-3)
        XCTAssertEqual(relative[11], 11, accuracy: 1e-3)
    }

    func testIdentityMultiplyAndTransformPoint() {
        let identity = Matrix4x4D.identity()
        let translate = Matrix4x4D.translation(Vector3D(1, 2, 3))
        XCTAssertEqual((identity * translate).m, translate.m, "identity * M == M")
        XCTAssertEqual(translate.transformPoint(Vector3D(10, 20, 30)), Vector3D(11, 22, 33))
    }

    func testVectorArithmeticAtDoublePrecision() {
        let a = Vector3D(au, 0, 0)
        let b = Vector3D(0, au, 0)
        XCTAssertEqual(a.cross(b), Vector3D(0, 0, au * au))
        XCTAssertEqual(a.dot(b), 0, accuracy: 1e-3)
        XCTAssertEqual(Vector3D(3, 4, 0).length, 5, accuracy: 1e-12)
    }

    func testCameraRelativeHelperRebasesAndNarrows() {
        let world = Matrix4x4D.translation(Vector3D(au + 12, au - 8, au + 3))
        let cameraWorld = Vector3D(au, au, au)
        let m = Matrix4x4.cameraRelative(world: world, origin: cameraWorld)
        XCTAssertEqual(m[3], 12, accuracy: 1e-3)
        XCTAssertEqual(m[7], -8, accuracy: 1e-3)
        XCTAssertEqual(m[11], 3, accuracy: 1e-3)
        XCTAssertEqual(Vector3.cameraRelative(world: Vector3D(au + 1, au + 2, au + 3), origin: cameraWorld),
                       Vector3(1, 2, 3))
    }

    func testCameraRelativeHasNoDriftAsOriginMoves() {
        // The same far world point, with the origin (camera) marching along: the relative position
        // tracks (world - origin) accurately at every step — no accumulated drift.
        let world = Vector3D(au + 100, au, au)
        for step in 0..<6 {
            let origin = Vector3D(au + Double(step), au, au)
            let rel = Vector3.cameraRelative(world: world, origin: origin)
            XCTAssertEqual(rel.x, Float(100 - step), accuracy: 1e-2)
            XCTAssertEqual(rel.y, 0, accuracy: 1e-2)
        }
    }
}
