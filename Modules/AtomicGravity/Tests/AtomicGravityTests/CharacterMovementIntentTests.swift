import XCTest
import AtomicBase
import AtomicGravity

final class CharacterMovementIntentTests: XCTestCase {
    func testIdleRequestsNothing() {
        let idle = CharacterMovementIntent.idle

        XCTAssertEqual(idle.direction, .zero)
        XCTAssertFalse(idle.isMoving)
        XCTAssertFalse(idle.isSprinting)
        XCTAssertFalse(idle.jumpRequested)
        XCTAssertFalse(idle.isJumpHeld)
    }

    func testDirectionIsFlattenedOntoTheHorizontalPlane() {
        let intent = CharacterMovementIntent(direction: Vector3(0.3, 5, -0.4))

        XCTAssertEqual(intent.direction, Vector3(0.3, 0, -0.4))
        XCTAssertTrue(intent.isMoving)
    }

    func testDirectionLongerThanOneIsScaledToUnitLength() {
        let intent = CharacterMovementIntent(direction: Vector3(3, 0, -4))

        XCTAssertEqual(intent.direction.x, 0.6, accuracy: 1e-6)
        XCTAssertEqual(intent.direction.y, 0)
        XCTAssertEqual(intent.direction.z, -0.8, accuracy: 1e-6)
    }

    func testNonFiniteDirectionBecomesZero() {
        XCTAssertEqual(CharacterMovementIntent(direction: Vector3(.nan, 0, 1)).direction, .zero)
        XCTAssertEqual(CharacterMovementIntent(direction: Vector3(1, 0, .infinity)).direction, .zero)
        // A non-finite vertical component is dropped with the rest of the vertical axis.
        XCTAssertEqual(CharacterMovementIntent(direction: Vector3(0.5, .nan, 0)).direction, Vector3(0.5, 0, 0))
    }
}
