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
            onNavigationInput: nil,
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
            onRotate: nil,
            onKeyDown: nil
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

    func testCopyPasteActionsRouteThroughResponderChainAndValidate() throws {
        resetInputState()
        defer { resetInputState() }
        var copyCount = 0
        var pasteCount = 0
        var pasteAvailable = false
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onNavigationInput: nil,
            onPointerMove: nil,
            onCancelGesture: { true },
            onSecondaryClick: nil,
            onPrimaryDrag: nil,
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: nil,
            onCopyCommand: { copyCount += 1 },
            onPasteCommand: { pasteCount += 1 },
            canCopy: { true },
            canPaste: { pasteAvailable }
        )

        // `copy:` / `paste:` fire the host closures (the standard Edit menu items route here).
        view.copy(nil)
        view.paste(nil)
        XCTAssertEqual(copyCount, 1)
        XCTAssertEqual(pasteCount, 1)

        // Menu-item validation reflects canCopy / canPaste so the items grey out appropriately.
        let copyItem = NSMenuItem(title: "Copy", action: #selector(InputCaptureNSView.copy(_:)), keyEquivalent: "c")
        let pasteItem = NSMenuItem(title: "Paste", action: #selector(InputCaptureNSView.paste(_:)), keyEquivalent: "v")
        XCTAssertTrue(view.validateMenuItem(copyItem))
        XCTAssertFalse(view.validateMenuItem(pasteItem))
        pasteAvailable = true
        XCTAssertTrue(view.validateMenuItem(pasteItem))
    }

    func testKeyDownForwardsNonEscapeKeysToOnKeyDownButNotEscape() throws {
        resetInputState()
        defer { resetInputState() }
        var observedKeyCodes: [UInt16] = []
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onNavigationInput: nil,
            onPointerMove: nil,
            onCancelGesture: { true },
            onSecondaryClick: nil,
            onPrimaryDrag: nil,
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: { keyCode in
                observedKeyCodes.append(keyCode)
                return true
            }
        )

        let deleteDown = try XCTUnwrap(keyEvent(type: .keyDown, keyCode: KeyCode.delete, isARepeat: false))
        view.keyDown(with: deleteDown)
        // Escape is consumed by onCancelGesture and must not be delivered to onKeyDown.
        let escapeDown = try XCTUnwrap(keyEvent(type: .keyDown, keyCode: KeyCode.escape, isARepeat: false))
        view.keyDown(with: escapeDown)

        XCTAssertEqual(observedKeyCodes, [KeyCode.delete])
    }

    /// `onKeyDown` is a press callback: auto-repeat neither calls it again nor reaches Escape's
    /// path, the held state stays current, and a repeat goes up the responder chain only when its
    /// press did.
    func testKeyRepeatIsNotAPressAndFollowsItsPressThroughTheResponderChain() throws {
        resetInputState()
        defer { resetInputState() }
        var observedKeyCodes: [UInt16] = []
        var cancelCount = 0
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onNavigationInput: nil,
            onPointerMove: nil,
            onCancelGesture: {
                cancelCount += 1
                return true
            },
            onSecondaryClick: nil,
            onPrimaryDrag: nil,
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: { keyCode in
                observedKeyCodes.append(keyCode)
                return keyCode == KeyCode.f
            }
        )
        let responderChain = KeyDownRecorder()
        view.nextResponder = responderChain
        func send(_ keyCode: UInt16, repeat isARepeat: Bool, _ modifierFlags: NSEvent.ModifierFlags = []) throws {
            view.keyDown(with: try XCTUnwrap(keyEvent(
                type: .keyDown, keyCode: keyCode, isARepeat: isARepeat, modifierFlags: modifierFlags)))
        }

        // A consumed toggle key held down: one callback, still held, nothing forwarded.
        try send(KeyCode.f, repeat: false)
        try send(KeyCode.f, repeat: true)
        try send(KeyCode.f, repeat: true)
        XCTAssertEqual(observedKeyCodes, [KeyCode.f])
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.f))

        // A consumed Command key stays consumed while repeating.
        try send(KeyCode.f, repeat: false, [.command])
        try send(KeyCode.f, repeat: true, [.command])
        XCTAssertEqual(observedKeyCodes, [KeyCode.f, KeyCode.f])

        // Escape repeats reach neither onCancelGesture nor onKeyDown.
        try send(KeyCode.escape, repeat: false)
        try send(KeyCode.escape, repeat: true)
        XCTAssertEqual(cancelCount, 1)
        XCTAssertEqual(observedKeyCodes, [KeyCode.f, KeyCode.f])

        // An unhandled Command key: the host sees the press; press and repeat go up the chain.
        try send(KeyCode.w, repeat: false, [.command])
        try send(KeyCode.w, repeat: true, [.command])
        XCTAssertEqual(observedKeyCodes, [KeyCode.f, KeyCode.f, KeyCode.w])
        XCTAssertEqual(responderChain.keyCodes, [KeyCode.w, KeyCode.w])

        // Release and press again: a new press.
        view.keyUp(with: try XCTUnwrap(keyEvent(type: .keyUp, keyCode: KeyCode.f, isARepeat: false)))
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.f))
        try send(KeyCode.f, repeat: false)
        XCTAssertEqual(observedKeyCodes, [KeyCode.f, KeyCode.f, KeyCode.w, KeyCode.f])
        XCTAssertEqual(responderChain.keyCodes, [KeyCode.w, KeyCode.w])
    }

    func testUnhandledNormalKeyDownIsConsumedButCommandKeyDownForwards() throws {
        resetInputState()
        defer { resetInputState() }
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onNavigationInput: nil,
            onPointerMove: nil,
            onCancelGesture: nil,
            onSecondaryClick: nil,
            onPrimaryDrag: nil,
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: nil
        )
        let wDown = try XCTUnwrap(keyEvent(type: .keyDown, keyCode: KeyCode.w, isARepeat: false))
        let commandWDown = try XCTUnwrap(keyEvent(
            type: .keyDown,
            keyCode: KeyCode.w,
            isARepeat: false,
            modifierFlags: [.command]
        ))

        XCTAssertFalse(view.shouldForwardUnhandledKeyDown(wDown))
        XCTAssertTrue(view.shouldForwardUnhandledKeyDown(commandWDown))

        view.keyDown(with: wDown)

        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.w))
    }

    func testPassivePointerMoveDoesNotReportInputEventButPreservesRawMouseDelta() {
        resetInputState()
        defer { resetInputState() }
        var inputEventCount = 0
        var observedHovers: [PointerHover] = []
        let view = InputCaptureNSView(
            onInputEvent: {
                inputEventCount += 1
            },
            onNavigationInput: nil,
            onPointerMove: { hover in
                observedHovers.append(hover)
                return false
            },
            onCancelGesture: nil,
            onSecondaryClick: nil,
            onPrimaryDrag: nil,
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: nil
        )
        view.frame = CGRect(x: 0, y: 0, width: 100, height: 80)

        view.handlePointerMove(
            point: CGPoint(x: 10, y: 20),
            modifierFlags: [.shift],
            rawMouseDelta: Vector2(1, 2)
        )
        view.handlePointerMove(
            point: CGPoint(x: 14, y: 25),
            modifierFlags: [.shift],
            rawMouseDelta: Vector2(3, -4)
        )

        XCTAssertEqual(inputEventCount, 0)
        XCTAssertEqual(observedHovers.count, 2)
        XCTAssertEqual(observedHovers.last?.position, Vector2(14, 55))
        XCTAssertEqual(observedHovers.last?.viewportSize, Vector2(100, 80))
        XCTAssertEqual(observedHovers.last?.delta, Vector2(4, -5))
        XCTAssertEqual(observedHovers.last?.modifiers, [.shift])
        XCTAssertTrue(Input.shared.isModifierPressed(.shift))
        XCTAssertEqual(Input.shared.mousePosition, Vector2(14, 55))
        XCTAssertEqual(Input.shared.viewportSize, Vector2(100, 80))
        XCTAssertEqual(Input.shared.getMouseDelta(), Vector2(4, -2))
    }

    func testCapturedPrimaryMouseWithoutDragStillPublishesClickOnMouseUp() throws {
        resetInputState()
        defer { resetInputState() }
        var phases: [PointerDragPhase] = []
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onNavigationInput: nil,
            onPointerMove: nil,
            onCancelGesture: nil,
            onSecondaryClick: nil,
            onPrimaryDrag: { drag in
                phases.append(drag.phase)
                return drag.phase == .began
            },
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: nil
        )
        view.frame = CGRect(x: 0, y: 0, width: 100, height: 80)
        let down = try XCTUnwrap(mouseEvent(type: .leftMouseDown, point: CGPoint(x: 12, y: 20), clickCount: 2))
        let up = try XCTUnwrap(mouseEvent(type: .leftMouseUp, point: CGPoint(x: 12, y: 20), clickCount: 2))

        view.mouseDown(with: down)
        view.mouseUp(with: up)

        let click = try XCTUnwrap(Input.shared.getPrimaryClick())
        XCTAssertEqual(phases, [.began, .ended])
        XCTAssertEqual(click.position, Vector2(12, 60))
        XCTAssertEqual(click.viewportSize, Vector2(100, 80))
        XCTAssertEqual(click.clickCount, 2)
    }

    func testCapturedPrimaryMouseWithoutDragDoesNotPublishClickWhenEndConsumesGesture() throws {
        resetInputState()
        defer { resetInputState() }
        let view = InputCaptureNSView(
            onInputEvent: nil,
            onNavigationInput: nil,
            onPointerMove: nil,
            onCancelGesture: nil,
            onSecondaryClick: nil,
            onPrimaryDrag: { _ in true },
            onTrackpadPan: nil,
            onMagnify: nil,
            onRotate: nil,
            onKeyDown: nil
        )
        view.frame = CGRect(x: 0, y: 0, width: 100, height: 80)
        let down = try XCTUnwrap(mouseEvent(type: .leftMouseDown, point: CGPoint(x: 12, y: 20)))
        let up = try XCTUnwrap(mouseEvent(type: .leftMouseUp, point: CGPoint(x: 12, y: 20)))

        view.mouseDown(with: down)
        view.mouseUp(with: up)

        XCTAssertNil(Input.shared.getPrimaryClick())
    }

    func testMouseMovedDoesNotWakeOnDemandRenderingSourceTripwire() throws {
        let source = try String(contentsOf: inputCaptureSourceURL(), encoding: .utf8)
        let mouseMovedRange = try XCTUnwrap(source.range(of: "override func mouseMoved"))
        let mouseDraggedRange = try XCTUnwrap(source.range(of: "override func mouseDragged"))
        let mouseMovedBody = String(source[mouseMovedRange.lowerBound..<mouseDraggedRange.lowerBound])

        XCTAssertFalse(mouseMovedBody.contains("notifyInputEvent()"))
        XCTAssertTrue(mouseMovedBody.contains("event.deltaX"))
        XCTAssertTrue(mouseMovedBody.contains("event.deltaY"))
    }

    func testNavigationInputFiresExactlyWhereEventsFeedCameraInputTripwire() throws {
        let source = try String(contentsOf: inputCaptureSourceURL(), encoding: .utf8)
        let dragged = try XCTUnwrap(source.range(of: "override func mouseDragged"))
        let rightDragged = try XCTUnwrap(source.range(of: "override func rightMouseDragged"))
        let scroll = try XCTUnwrap(source.range(of: "override func scrollWheel"))
        let magnify = try XCTUnwrap(source.range(of: "override func magnify"))
        let draggedBody = String(source[dragged.lowerBound..<rightDragged.lowerBound])
        let rightBody = String(source[rightDragged.lowerBound..<scroll.lowerBound])
        let scrollBody = String(source[scroll.lowerBound..<magnify.lowerBound])

        // The three paths that feed the shared camera-navigation input must notify the host; a
        // captured primary drag is a gizmo/marquee gesture and must not.
        XCTAssertTrue(draggedBody.contains("onNavigationInput?()"))
        XCTAssertTrue(draggedBody.contains("if primaryDragIsCaptured"))
        XCTAssertTrue(rightBody.contains("onNavigationInput?()"))
        XCTAssertTrue(scrollBody.contains("onNavigationInput?()"))
    }

    func testCapturedPrimaryDragWaitsForDragThresholdTripwire() throws {
        let source = try String(contentsOf: inputCaptureSourceURL(), encoding: .utf8)
        let dragged = try XCTUnwrap(source.range(of: "override func mouseDragged"))
        let rightDragged = try XCTUnwrap(source.range(of: "override func rightMouseDragged"))
        let draggedBody = String(source[dragged.lowerBound..<rightDragged.lowerBound])

        XCTAssertTrue(draggedBody.contains("if primaryDragIsCaptured"))
        XCTAssertTrue(draggedBody.contains("guard didDragLeftMouse else { return }"))
    }

    private func keyEvent(
        type: NSEvent.EventType,
        keyCode: UInt16,
        isARepeat: Bool,
        modifierFlags: NSEvent.ModifierFlags = []
    ) -> NSEvent? {
        NSEvent.keyEvent(
            with: type,
            location: .zero,
            modifierFlags: modifierFlags,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "\u{1B}",
            charactersIgnoringModifiers: "\u{1B}",
            isARepeat: isARepeat,
            keyCode: keyCode
        )
    }

    private func mouseEvent(
        type: NSEvent.EventType,
        point: CGPoint,
        clickCount: Int = 1,
        modifierFlags: NSEvent.ModifierFlags = []
    ) -> NSEvent? {
        NSEvent.mouseEvent(
            with: type,
            location: point,
            modifierFlags: modifierFlags,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            eventNumber: 0,
            clickCount: clickCount,
            pressure: 0
        )
    }

    private func inputCaptureSourceURL() -> URL {
        var directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while directory.lastPathComponent != "AtomicBase" {
            let parent = directory.deletingLastPathComponent()
            precondition(parent != directory, "Could not locate AtomicBase package root")
            directory = parent
        }
        return directory.appendingPathComponent("Sources/Input/InputCaptureView.swift")
    }
#endif

    private func resetInputState() {
        Input.shared.setKeyPressed(KeyCode.escape, pressed: false)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: false)
        Input.shared.setKeyPressed(KeyCode.command, pressed: false)
        Input.shared.setKeyPressed(KeyCode.option, pressed: false)
        Input.shared.setKeyPressed(KeyCode.control, pressed: false)
        Input.shared.setKeyPressed(KeyCode.w, pressed: false)
        Input.shared.setKeyPressed(KeyCode.f, pressed: false)
        Input.shared.resetTransientState()
    }
}

#if os(macOS)
/// Stands in for the responder chain above a capture view and records the key-downs forwarded to it.
private final class KeyDownRecorder: NSResponder {
    private(set) var keyCodes: [UInt16] = []

    override func keyDown(with event: NSEvent) {
        keyCodes.append(event.keyCode)
    }
}
#endif
