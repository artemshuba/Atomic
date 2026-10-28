#if os(macOS)
import AppKit
import SwiftUI
import XCTest
@testable import AtomicBase

@MainActor
final class InputAppKitLifecycleTests: XCTestCase {
    private final class KeySink: NSView {
        var allowsResigning = true
        override func resignFirstResponder() -> Bool { allowsResigning }
        var releases = 0
        override var acceptsFirstResponder: Bool { true }
        override func keyUp(with event: NSEvent) { releases += 1 }
    }

    private func capture() -> InputCaptureNSView {
        InputCaptureNSView(onInputEvent: nil, onNavigationInput: nil, onPointerMove: nil,
                           onCancelGesture: nil, onSecondaryClick: nil, onPrimaryDrag: nil,
                           onTrackpadPan: nil, onMagnify: nil, onRotate: nil, onKeyDown: nil)
    }

    private func window() -> NSWindow {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: 100, y: 100, width: 320, height: 240),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        return window
    }

    private func send(_ type: NSEvent.EventType, to window: NSWindow,
                      modifiers: NSEvent.ModifierFlags = []) throws {
        let event = try XCTUnwrap(NSEvent.keyEvent(with: type, location: .zero,
            modifierFlags: modifiers, timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: window.windowNumber, context: nil, characters: "w",
            charactersIgnoringModifiers: "w", isARepeat: false, keyCode: KeyCode.w))
        window.sendEvent(event)
    }

    func testKeyReleasedInDifferentResponderDoesNotRemainHeld() throws {
        Input.shared.releaseAllInputs()
        let window = window()
        let view = capture()
        let sink = KeySink()
        window.contentView?.addSubview(view)
        window.contentView?.addSubview(sink)
        defer { window.close(); Input.shared.releaseAllInputs() }
        XCTAssertTrue(window.makeFirstResponder(view))
        try send(.keyDown, to: window)
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.w), "AppKit dispatched key-down to capture")
        XCTAssertTrue(window.makeFirstResponder(sink))
        try send(.keyUp, to: window)
        XCTAssertEqual(sink.releases, 1, "AppKit dispatched key-up to the other responder")
        XCTAssertTrue(window.makeFirstResponder(view))
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
    }

    func testDetachReleasesScopeAndDoesNotRetainCapture() throws {
        weak var weakView: InputCaptureNSView?
        try autoreleasepool {
            let window = window()
            let view = capture()
            weakView = view
            window.contentView?.addSubview(view)
            XCTAssertTrue(window.makeFirstResponder(view))
            try send(.keyDown, to: window)
            view.removeFromSuperview()
            XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
            window.makeFirstResponder(nil)
            window.close()
        }
        XCTAssertNil(weakView)
    }

    func testInactiveSharedCaptureCannotClearNewOwnersKeys() throws {
        let window = window()
        let first = capture(), second = capture()
        window.contentView?.addSubview(first)
        window.contentView?.addSubview(second)
        defer { window.close(); Input.shared.releaseAllInputs() }
        window.makeFirstResponder(first)
        try send(.keyDown, to: window)
        window.makeFirstResponder(second)
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
        try send(.keyDown, to: window)
        first.removeFromSuperview()
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.w))
        window.makeFirstResponder(nil)
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
    }

    func testInterruptedPrimaryGestureDoesNotPublishClickOrInvokeEscape() throws {
        let window = window()
        let view = capture()
        window.contentView = view
        let sink = KeySink()
        view.addSubview(sink)
        var focusLosses = 0
        var escapes = 0
        view.onFocusLost = { focusLosses += 1 }
        view.onCancelGesture = { escapes += 1; return true }
        defer { window.close(); Input.shared.releaseAllInputs() }
        window.makeFirstResponder(view)
        let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown,
            location: NSPoint(x: 40, y: 50), modifierFlags: [], timestamp: 1,
            windowNumber: window.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
        // Gesture-state fixture; real foreground pointer dispatch is checked by InputLifecycleProbe.
        view.mouseDown(with: down)
        XCTAssertTrue(Input.shared.isLeftMouseButtonPressed)
        window.makeFirstResponder(sink)
        XCTAssertEqual(focusLosses, 1)
        XCTAssertEqual(escapes, 0)
        XCTAssertFalse(Input.shared.isLeftMouseButtonPressed)
        let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp,
            location: NSPoint(x: 40, y: 50), modifierFlags: [], timestamp: 2,
            windowNumber: window.windowNumber, context: nil, eventNumber: 2, clickCount: 1, pressure: 0))
        view.mouseUp(with: up)
        XCTAssertNil(Input.shared.getPrimaryClick())
    }

    func testPassiveHoverCannotRestoreModifiersAfterTextFocus() throws {
        let window = window()
        let view = capture()
        let sink = KeySink()
        window.contentView = view
        view.addSubview(sink)
        defer { window.close(); Input.shared.releaseAllInputs() }
        window.makeFirstResponder(view)
        window.makeFirstResponder(sink)
        var observed: PointerHover?
        view.onPointerMove = { observed = $0; return false }
        view.handlePointerMove(point: NSPoint(x: 20, y: 30), modifierFlags: [.shift],
                               rawMouseDelta: Vector2(3, 2))
        XCTAssertEqual(observed?.modifiers, [.shift])
        XCTAssertFalse(Input.shared.isModifierPressed(.shift))
        XCTAssertEqual(Input.shared.getMouseDelta(), .zero)
    }

    func testRefusedFocusTransferDoesNotCaptureMouseInput() throws {
        let window = window()
        let view = capture(), sink = KeySink()
        window.contentView = view
        view.addSubview(sink)
        window.makeFirstResponder(sink)
        sink.allowsResigning = false
        defer { sink.allowsResigning = true; window.close(); Input.shared.releaseAllInputs() }
        let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown,
            location: NSPoint(x: 40, y: 50), modifierFlags: [], timestamp: 1,
            windowNumber: window.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
        view.mouseDown(with: down)
        XCTAssertTrue(window.firstResponder === sink)
        XCTAssertFalse(Input.shared.isLeftMouseButtonPressed)
    }

    func testLegacyTrailingClosureStillReceivesInputEvents() throws {
        let window = window()
        var inputEvents = 0
        let hosting = NSHostingView(rootView: InputCaptureView { inputEvents += 1 })
        window.contentView = hosting
        defer { window.close(); Input.shared.releaseAllInputs() }
        hosting.layoutSubtreeIfNeeded()
        func findCapture(_ view: NSView) -> InputCaptureNSView? {
            if let capture = view as? InputCaptureNSView { return capture }
            for child in view.subviews {
                if let capture = findCapture(child) { return capture }
            }
            return nil
        }
        let view = try XCTUnwrap(findCapture(hosting))
        window.makeFirstResponder(view)
        try send(.keyDown, to: window)
        XCTAssertEqual(inputEvents, 1, "The legacy unlabeled closure remains onInputEvent")
    }

    func testFirstKeyDownAfterFocusSynchronizesEventModifiersBeforeShortcut() throws {
        let window = window()
        let view = capture()
        window.contentView = view
        defer { window.close(); Input.shared.releaseAllInputs() }
        window.makeFirstResponder(view)
        var observedCommand = false
        view.onKeyDown = { _ in
            observedCommand = Input.shared.isModifierPressed(.command)
            return true
        }
        try send(.keyDown, to: window, modifiers: [.command])
        XCTAssertTrue(observedCommand, "A Command shortcut must not become an unmodified editor tool key")
    }

    func testSelectionKeepsLastControllersScopeAfterControllerRelease() {
        let a = Input(), b = Input()
        let first = OrbitCameraControllerComponent(cameraPosition: Vector3(0, 0, 10), target: .zero, input: a)
        var replacement: OrbitCameraControllerComponent? = OrbitCameraControllerComponent(
            cameraPosition: Vector3(0, 0, 10), target: .zero, input: b)
        let selection = ObjectFocusSelectionComponent(sceneRoot: Node(), cameraController: first)
        selection.cameraController = replacement
        replacement = nil
        XCTAssertNil(selection.cameraController)
        let oldClick = PointerClick(position: Vector2(10, 20), viewportSize: Vector2(100, 100))
        let currentClick = PointerClick(position: Vector2(30, 40), viewportSize: Vector2(100, 100))
        VirtualInputSource(input: a).postClick(oldClick)
        VirtualInputSource(input: b).postClick(currentClick)
        selection.update(deltaTime: 1 / 60)
        XCTAssertEqual(a.getPrimaryClick(), oldClick, "A released replacement must not restore the old input scope")
        XCTAssertNil(b.getPrimaryClick(), "Selection continues consuming its last scope")
    }

    func testScopeReplacementReleasesOldKeysAndRoutesNewEvents() throws {
        let window = window()
        let view = capture()
        let replacement = Input()
        window.contentView = view
        defer { window.close(); Input.shared.releaseAllInputs() }
        XCTAssertTrue(window.makeFirstResponder(view))
        try send(.keyDown, to: window)
        view.replaceInput(replacement)
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
        try send(.keyDown, to: window)
        XCTAssertTrue(replacement.isKeyPressed(KeyCode.w))
        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w))
    }

    /// `replaceInput` runs inside `updateNSView`, i.e. during a SwiftUI update pass; the host's
    /// focus-loss handler resets `@State` there, so it must be delivered on a later main-queue turn
    /// — synchronously it is a "Modifying state during view update" violation. The input scope
    /// itself is still released immediately.
    func testScopeReplacementDefersTheHostFocusLossNotification() throws {
        let window = window()
        let view = capture()
        let replacement = Input()
        window.contentView = view
        defer { window.close(); Input.shared.releaseAllInputs() }
        XCTAssertTrue(window.makeFirstResponder(view))
        try send(.keyDown, to: window)
        XCTAssertTrue(Input.shared.isKeyPressed(KeyCode.w))
        var focusLosses = 0
        view.onFocusLost = { focusLosses += 1 }

        view.replaceInput(replacement)

        XCTAssertFalse(Input.shared.isKeyPressed(KeyCode.w), "the old scope is released synchronously")
        XCTAssertEqual(focusLosses, 0, "the host must not be notified inside the update pass")
        let delivered = expectation(description: "deferred focus loss")
        DispatchQueue.main.async { delivered.fulfill() }
        wait(for: [delivered], timeout: 2)
        XCTAssertEqual(focusLosses, 1, "the host is notified on the next main-queue turn")
    }

    func testScopedCameraConsumersCannotStealOtherViewportScrollOrClick() {
        let first = Input()
        let second = Input()
        let cameraA = OrbitCameraControllerComponent(cameraPosition: Vector3(0, 0, 10), target: .zero, input: first)
        let cameraB = OrbitCameraControllerComponent(cameraPosition: Vector3(0, 0, 10), target: .zero, input: second)
        cameraA.motionSettings = .reduced
        cameraB.motionSettings = .reduced
        let driver = VirtualInputSource(input: second)
        driver.addScrollDelta(2)
        let click = PointerClick(position: Vector2(20, 30), viewportSize: Vector2(100, 100))
        driver.postClick(click)
        cameraA.update(deltaTime: 1 / 60)
        XCTAssertEqual(cameraA.rig.distance, 10)
        XCTAssertNil(first.getPrimaryClick())
        var expected = cameraB.rig
        expected.zoom(scrollDelta: 2)
        cameraB.update(deltaTime: 1 / 60)
        XCTAssertEqual(cameraB.rig.distance, expected.distance, accuracy: 0.00001)
        XCTAssertEqual(second.getPrimaryClick(), click)
    }

    func testLifecycleReleaseStopsCameraMomentum() throws {
        let window = window()
        let view = capture()
        window.contentView = view
        defer { window.close(); Input.shared.releaseAllInputs() }
        window.makeFirstResponder(view)
        let camera = OrbitCameraControllerComponent(cameraPosition: Vector3(0, 0, 10), target: .zero)
        VirtualInputSource().setMouseButton(.left, pressed: true)
        VirtualInputSource().addMouseDelta(Vector2(10, 0))
        camera.update(deltaTime: 1 / 60)
        let yaw = camera.rig.yaw
        let sink = KeySink()
        window.contentView?.addSubview(sink)
        window.makeFirstResponder(sink)
        camera.update(deltaTime: 1 / 60)
        XCTAssertEqual(camera.rig.yaw, yaw)
        XCTAssertFalse(Input.shared.isLeftMouseButtonPressed)
    }
}
#endif
