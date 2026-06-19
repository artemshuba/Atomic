import XCTest
@testable import AtomicBase

#if os(macOS)
import AppKit
#endif

@MainActor
final class InputCaptureViewContractTests: XCTestCase {
    func testPointerHoverCarriesViewportDeltaAndModifiers() {
        let hover = PointerHover(
            position: Vector2(12, 34),
            viewportSize: Vector2(640, 480),
            delta: Vector2(3, -2),
            modifiers: [.shift, .option]
        )

        XCTAssertEqual(hover.position, Vector2(12, 34))
        XCTAssertEqual(hover.viewportSize, Vector2(640, 480))
        XCTAssertEqual(hover.delta, Vector2(3, -2))
        XCTAssertEqual(hover.modifiers, [.shift, .option])
    }

#if os(macOS)
    func testEscapeKeyInvokesCancelCallbackAfterInputStateUpdates() throws {
        resetInputState()
        defer { resetInputState() }
        var cancelCount = 0
        var callbackObservedEscapePressed = false
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onPointerMove: nil,
            onCancelGesture: {
                cancelCount += 1
                callbackObservedEscapePressed = Input.shared.isKeyPressed(KeyCode.escape)
                return true
            },
            onSecondaryClick: nil,
            onPrimaryDrag: nil,
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil
        )
        let escapeDown = try XCTUnwrap(keyEvent(type: .keyDown, keyCode: KeyCode.escape, isARepeat: false))
        let repeatedEscapeDown = try XCTUnwrap(keyEvent(type: .keyDown, keyCode: KeyCode.escape, isARepeat: true))
        let escapeUp = try XCTUnwrap(keyEvent(type: .keyUp, keyCode: KeyCode.escape, isARepeat: false))

        view.keyDown(with: escapeDown)
        view.keyDown(with: repeatedEscapeDown)

        XCTAssertEqual(cancelCount, 1)
        XCTAssertTrue(callbackObservedEscapePressed)
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.escape))

        view.keyUp(with: escapeUp)

        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.escape))
    }

    private func keyEvent(type: NSEvent.EventType, keyCode: UInt16, isARepeat: Bool) -> NSEvent? {
        NSEvent.keyEvent(
            with: type,
            location: .zero,
            modifierFlags: [],
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "\u{1B}",
            charactersIgnoringModifiers: "\u{1B}",
            isARepeat: isARepeat,
            keyCode: keyCode
        )
    }
#endif

    private func resetInputState() {
        Input.shared.setKeyPressed(KeyCode.escape, pressed: false)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: false)
        Input.shared.setKeyPressed(KeyCode.command, pressed: false)
        Input.shared.setKeyPressed(KeyCode.option, pressed: false)
        Input.shared.setKeyPressed(KeyCode.control, pressed: false)
        Input.shared.resetTransientState()
    }
}
