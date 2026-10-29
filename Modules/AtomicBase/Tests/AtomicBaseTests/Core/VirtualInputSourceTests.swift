import XCTest
@testable import AtomicBase

final class VirtualInputSourceTests: XCTestCase {
    /// `Input.shared` is a process-wide singleton; each test starts from a clean baseline. XCTest's
    /// `setUp()` is nonisolated, so reset here (on the main actor) rather than overriding it.
    @MainActor
    private func freshInput() -> VirtualInputSource {
        let input = VirtualInputSource()
        input.releaseAll()
        return input
    }

    @MainActor
    func testKeyDownPersistsUntilKeyUp() {
        let input = freshInput()
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))

        input.keyDown(KeyCode.w)
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.w))
        // A held key is not transient: repeated reads keep observing it.
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.w))

        input.keyUp(KeyCode.w)
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
    }

    @MainActor
    func testMouseButtonsReflectHeldStateIndependently() {
        let input = freshInput()

        input.setMouseButton(.left, pressed: true)
        input.setMouseButton(.right, pressed: true)
        XCTAssertTrue(Input.shared.isLeftMouseButtonPressed)
        XCTAssertTrue(Input.shared.isRightMouseButtonPressed)

        input.setMouseButton(.left, pressed: false)
        XCTAssertFalse(Input.shared.isLeftMouseButtonPressed)
        XCTAssertTrue(Input.shared.isRightMouseButtonPressed)
    }

    @MainActor
    func testMouseDeltaAccumulatesWithinTickAndClearsOnRead() {
        let input = freshInput()

        input.addMouseDelta(Vector2(3, -2))
        input.addMouseDelta(Vector2(1, 5))
        XCTAssertEqual(Input.shared.getMouseDelta(), Vector2(4, 3))

        // Get-and-clear contract: a second read sees no leftover motion.
        XCTAssertEqual(Input.shared.getMouseDelta(), Vector2(0, 0))
    }

    @MainActor
    func testScrollDeltaAccumulatesAndClearsOnRead() {
        let input = freshInput()

        input.addScrollDelta(2.5)
        input.addScrollDelta(1.5)
        XCTAssertEqual(Input.shared.getScrollDelta(), 4.0)
        XCTAssertEqual(Input.shared.getScrollDelta(), 0)
    }

    @MainActor
    func testPostClickIsReturnedOnceThenCleared() {
        let input = freshInput()
        let click = PointerClick(position: Vector2(10, 20), viewportSize: Vector2(100, 100), clickCount: 2)

        input.postClick(click)
        XCTAssertEqual(Input.shared.getPrimaryClick(), click)
        XCTAssertNil(Input.shared.getPrimaryClick())
    }

    @MainActor
    func testReleaseAllClearsKeysButtonsAndTransientState() {
        let input = freshInput()
        input.keyDown(KeyCode.w)
        input.keyDown(KeyCode.space)
        input.setMouseButton(.left, pressed: true)
        input.setMouseButton(.right, pressed: true)
        input.addMouseDelta(Vector2(9, 9))
        input.addScrollDelta(3)
        input.postClick(PointerClick(position: .zero, viewportSize: Vector2(1, 1)))

        input.releaseAll()

        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.space))
        XCTAssertFalse(Input.shared.isLeftMouseButtonPressed)
        XCTAssertFalse(Input.shared.isRightMouseButtonPressed)
        XCTAssertEqual(Input.shared.getMouseDelta(), Vector2(0, 0))
        XCTAssertEqual(Input.shared.getScrollDelta(), 0)
        XCTAssertNil(Input.shared.getPrimaryClick())
    }

    @MainActor
    func testPointerLockedStateIsOffByDefaultAndEndsOnReleaseAll() {
        let scope = Input()
        let input = VirtualInputSource(input: scope)
        XCTAssertFalse(scope.isPointerLocked)

        input.setPointerLocked(true)
        XCTAssertTrue(scope.isPointerLocked)
        XCTAssertTrue(scope.isPointerLocked, "Pointer lock is a mode, not a transient value.")

        input.releaseAll()
        XCTAssertFalse(scope.isPointerLocked)
    }

    func testNamedKeysResolveQEAndArrows() {
        XCTAssertEqual(KeyCode.named("Q"), KeyCode.q)
        XCTAssertEqual(KeyCode.named("e"), KeyCode.e)
        XCTAssertEqual(KeyCode.named("upArrow"), 126)
        XCTAssertEqual(KeyCode.named("downarrow"), 125)
        XCTAssertEqual(KeyCode.named("leftArrow"), 123)
        XCTAssertEqual(KeyCode.named("rightArrow"), 124)
        XCTAssertEqual([KeyCode.q, KeyCode.e], [12, 14])
    }
}
