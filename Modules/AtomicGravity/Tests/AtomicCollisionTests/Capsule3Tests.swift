import AtomicBase
import AtomicCollision
import XCTest

final class Capsule3Tests: XCTestCase {
    func testAcceptsPositiveAndZeroRadiusAndZeroLengthAxis() {
        XCTAssertNotNil(Capsule3(
            start: Vector3(1, 2, 3),
            end: Vector3(4, 5, 6),
            radius: 0.75
        ))
        XCTAssertNotNil(Capsule3(
            start: Vector3(1, 2, 3),
            end: Vector3(4, 5, 6),
            radius: 0
        ))
        XCTAssertNotNil(Capsule3(
            start: Vector3(-2, 0.5, 4),
            end: Vector3(-2, 0.5, 4),
            radius: 1
        ))
    }

    func testRejectsNegativeAndNonfiniteRadius() {
        let start = Vector3.zero
        let end = Vector3(1, 0, 0)
        for radius in [-Float.leastNonzeroMagnitude, -.infinity, .infinity, .nan] {
            XCTAssertNil(Capsule3(start: start, end: end, radius: radius))
        }
    }

    func testRejectsEveryNonfiniteEndpointComponent() {
        let finiteStart = Vector3(1, 2, 3)
        let finiteEnd = Vector3(4, 5, 6)
        let cases: [(Vector3, Vector3)] = [
            (Vector3(.nan, 2, 3), finiteEnd),
            (Vector3(1, .infinity, 3), finiteEnd),
            (Vector3(1, 2, -.infinity), finiteEnd),
            (finiteStart, Vector3(.infinity, 5, 6)),
            (finiteStart, Vector3(4, .nan, 6)),
            (finiteStart, Vector3(4, 5, -.infinity))
        ]
        for (start, end) in cases {
            XCTAssertNil(Capsule3(start: start, end: end, radius: 0.5))
        }
    }

    func testPreservesAuthoredEndpointOrder() throws {
        let start = Vector3(7, -2, 4)
        let end = Vector3(-3, 8, 1)
        let capsule = try XCTUnwrap(Capsule3(start: start, end: end, radius: 0.25))
        XCTAssertEqual(capsule.start, start)
        XCTAssertEqual(capsule.end, end)
        XCTAssertEqual(capsule.radius, 0.25)
    }
}
