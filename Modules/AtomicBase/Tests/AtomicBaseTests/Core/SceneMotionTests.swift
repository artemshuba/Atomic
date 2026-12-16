import XCTest
@testable import AtomicBase

final class SceneMotionTests: XCTestCase {
    func testASceneMovesFromItsFirstStepToAMomentAfterItsLast() {
        var motion = SceneMotion()

        XCTAssertFalse(motion.isMoving(to: 1, at: 0), "a first frame is no movement")
        XCTAssertFalse(motion.isMoving(to: 1, at: 0.1))
        XCTAssertTrue(motion.isMoving(to: 2, at: 0.2))
        XCTAssertTrue(motion.isMoving(to: 2, at: 0.2 + CameraMotion.restDelay * 0.9))
        XCTAssertFalse(motion.isMoving(to: 2, at: 0.2 + CameraMotion.restDelay * 1.1))
    }
}
