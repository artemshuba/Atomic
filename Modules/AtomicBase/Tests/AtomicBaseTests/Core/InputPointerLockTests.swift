#if os(macOS)
import AppKit
import SwiftUI
import XCTest
@testable import AtomicBase

/// Pointer lock on `InputCaptureNSView`, with the system cursor replaced by a recorder so no real
/// cursor is hidden, warped or captured. Native dispatch while locked is the owner's smoke check.
@MainActor
final class InputPointerLockTests: XCTestCase {
    private final class CursorRecorder: PointerLockSystem {
        var allowsLock = true
        var cursorLocation = CGPoint(x: 10, y: 20)
        private(set) var locks: [CGPoint] = []
        private(set) var unlocks = 0

        func canLock(in window: NSWindow) -> Bool { allowsLock }
        func cursorLocation(in window: NSWindow) -> CGPoint { cursorLocation }
        func lock(warpingTo screenPoint: CGPoint) { locks.append(screenPoint) }
        func unlock() { unlocks += 1 }
    }

    private final class Responder: NSView {
        override var acceptsFirstResponder: Bool { true }
    }

    /// Host-side lock state, standing in for SwiftUI `@State`. Read and written on the main thread
    /// only; `Binding`'s accessors are `@Sendable`.
    private final class LockRequest: @unchecked Sendable {
        var isLocked = false
        var binding: Binding<Bool> {
            Binding(get: { self.isLocked }, set: { self.isLocked = $0 })
        }
    }

    private struct Fixture {
        let window: NSWindow
        let view: InputCaptureNSView
        let input: Input
        let cursor: CursorRecorder
        let request: LockRequest
    }

    private var cancelGestures = 0
    private var primaryDragPhases: [PointerDragPhase] = []
    private var capturesPrimaryDrag = false
    private var secondaryClicks = 0

    private func makeFixture() -> Fixture {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: 100, y: 100, width: 320, height: 240),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        let input = Input()
        let view = InputCaptureNSView(input: input, onInputEvent: nil, onNavigationInput: nil,
                                      onPointerMove: nil, onCancelGesture: { [unowned self] in
                                          cancelGestures += 1
                                          return true
                                      }, onSecondaryClick: { [unowned self] _ in
                                          secondaryClicks += 1
                                      }, onPrimaryDrag: { [unowned self] drag in
                                          primaryDragPhases.append(drag.phase)
                                          return capturesPrimaryDrag
                                      },
                                      onTrackpadPan: nil, onMagnify: nil, onRotate: nil, onKeyDown: nil)
        let cursor = CursorRecorder()
        view.pointerLockSystem = cursor
        window.contentView = view
        view.addSubview(Responder(frame: NSRect(x: 0, y: 0, width: 10, height: 10)))
        return Fixture(window: window, view: view, input: input, cursor: cursor, request: LockRequest())
    }

    private func requestLock(_ fixture: Fixture, _ locked: Bool) {
        fixture.request.isLocked = locked
        fixture.view.updatePointerLockRequest(fixture.request.binding)
    }

    /// Runs the main queue past the view's deferred write-back.
    private func drainMainQueue() {
        let drained = expectation(description: "main queue drained")
        DispatchQueue.main.async { drained.fulfill() }
        wait(for: [drained], timeout: 1)
    }

    private func mouseEvent(_ type: CGEventType, delta: (x: Int64, y: Int64)) throws -> NSEvent {
        let cgEvent = try XCTUnwrap(CGEvent(mouseEventSource: nil, mouseType: type,
                                            mouseCursorPosition: .zero, mouseButton: .left))
        cgEvent.setIntegerValueField(.mouseEventDeltaX, value: delta.x)
        cgEvent.setIntegerValueField(.mouseEventDeltaY, value: delta.y)
        let event = try XCTUnwrap(NSEvent(cgEvent: cgEvent))
        XCTAssertEqual(event.deltaX, CGFloat(delta.x), "fixture: NSEvent reads the Quartz delta")
        return event
    }

    private func click(_ type: NSEvent.EventType, at point: NSPoint, in window: NSWindow) throws -> NSEvent {
        try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
            context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
    }

    private func escapeKeyDown(in window: NSWindow) throws -> NSEvent {
        try XCTUnwrap(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
            context: nil, characters: "\u{1b}", charactersIgnoringModifiers: "\u{1b}",
            isARepeat: false, keyCode: KeyCode.escape))
    }

    func testPointerLockIsOffUnlessRequested() {
        let fixture = makeFixture()
        defer { fixture.window.close() }

        XCTAssertFalse(fixture.input.isPointerLocked)
        fixture.view.updatePointerLockRequest(nil)
        requestLock(fixture, false)

        XCTAssertEqual(fixture.cursor.locks, [])
        XCTAssertEqual(fixture.cursor.unlocks, 0)
        XCTAssertFalse(fixture.input.isPointerLocked)
    }

    func testRequestEngagesLockAtViewCenterAndTakesFocus() {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        fixture.window.makeFirstResponder(fixture.view.subviews[0])

        requestLock(fixture, true)

        let center = fixture.window.convertPoint(toScreen: NSPoint(x: 160, y: 120))
        XCTAssertEqual(fixture.cursor.locks, [center])
        XCTAssertTrue(fixture.view.isPointerLockEngaged)
        XCTAssertTrue(fixture.input.isPointerLocked)
        XCTAssertTrue(fixture.window.firstResponder === fixture.view)
        XCTAssertEqual(fixture.input.mousePosition, Vector2(160, 120))

        requestLock(fixture, true)
        XCTAssertEqual(fixture.cursor.locks.count, 1, "A repeated request does not lock twice.")
    }

    func testHostReleaseUnlocksExactlyOnce() {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        requestLock(fixture, true)

        requestLock(fixture, false)
        requestLock(fixture, false)

        XCTAssertEqual(fixture.cursor.unlocks, 1)
        XCTAssertFalse(fixture.view.isPointerLockEngaged)
        XCTAssertFalse(fixture.input.isPointerLocked)
        XCTAssertFalse(fixture.request.isLocked)
    }

    func testEscapeReleasesTheLockInsteadOfCancellingAndReportsToHost() throws {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        requestLock(fixture, true)

        fixture.view.keyDown(with: try escapeKeyDown(in: fixture.window))

        XCTAssertEqual(fixture.cursor.unlocks, 1)
        XCTAssertFalse(fixture.input.isPointerLocked)
        XCTAssertEqual(cancelGestures, 0, "The Escape that releases the lock is consumed.")
        // A SwiftUI update that still carries the stale `true` must not re-engage.
        fixture.view.updatePointerLockRequest(fixture.request.binding)
        XCTAssertEqual(fixture.cursor.locks.count, 1)

        drainMainQueue()
        XCTAssertFalse(fixture.request.isLocked, "The release is written back to the host.")
        fixture.view.updatePointerLockRequest(fixture.request.binding)
        requestLock(fixture, true)
        XCTAssertEqual(fixture.cursor.locks.count, 2, "A fresh request after the write-back locks again.")

        requestLock(fixture, false)
        fixture.view.keyDown(with: try escapeKeyDown(in: fixture.window))
        XCTAssertEqual(cancelGestures, 1, "Unlocked, Escape cancels gestures as before.")
    }

    func testFocusLossReleasesTheLockAndReportsToHost() {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        requestLock(fixture, true)

        fixture.window.makeFirstResponder(fixture.view.subviews[0])

        XCTAssertEqual(fixture.cursor.unlocks, 1)
        XCTAssertFalse(fixture.input.isPointerLocked)
        drainMainQueue()
        XCTAssertFalse(fixture.request.isLocked)
    }

    func testRemovalFromWindowReleasesTheLock() {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        requestLock(fixture, true)

        fixture.window.contentView = NSView()

        XCTAssertEqual(fixture.cursor.unlocks, 1)
        XCTAssertFalse(fixture.input.isPointerLocked)
    }

    func testRefusedRequestIsReportedBackWithoutLocking() {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        fixture.cursor.allowsLock = false

        requestLock(fixture, true)

        XCTAssertEqual(fixture.cursor.locks, [])
        XCTAssertFalse(fixture.input.isPointerLocked)
        drainMainQueue()
        XCTAssertFalse(fixture.request.isLocked)
    }

    func testVirtualReleaseAllReturnsTheSystemCursor() {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        requestLock(fixture, true)

        VirtualInputSource(input: fixture.input).releaseAll()

        XCTAssertEqual(fixture.cursor.unlocks, 1)
        XCTAssertFalse(fixture.view.isPointerLockEngaged)
        XCTAssertFalse(fixture.input.isPointerLocked)
        drainMainQueue()
        XCTAssertFalse(fixture.request.isLocked)
    }

    func testLockedMotionUsesRawDeltasWithoutTheWarp() throws {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        // Motion before the lock is pointer travel and is dropped when the lock engages.
        fixture.input.setMouseDelta(Vector2(50, 50))
        fixture.cursor.cursorLocation = CGPoint(x: 10, y: 20)
        requestLock(fixture, true)
        XCTAssertEqual(fixture.input.getMouseDelta(), .zero)

        // The warp from (10, 20) to the center (160, 120) is +150 right and -100 down (view y is up).
        // AppKit folds it into the next delta; the view subtracts it once.
        fixture.view.handleLockedPointerMotion(
            try mouseEvent(.mouseMoved, delta: (151, -98)))
        fixture.view.handleLockedPointerMotion(
            try mouseEvent(.leftMouseDragged, delta: (3, 4)))

        XCTAssertEqual(fixture.input.getMouseDelta(), Vector2(4, 6))
    }

    func testThePressThatEngagesTheLockIsNotAClick() throws {
        let fixture = makeFixture()
        defer { fixture.window.close() }
        let window = fixture.window
        let offCenter = NSPoint(x: 40, y: 50)
        let center = NSPoint(x: 160, y: 120)

        // A captured primary drag still ends, but the activating press reports no click.
        capturesPrimaryDrag = true
        fixture.view.mouseDown(with: try click(.leftMouseDown, at: offCenter, in: window))
        requestLock(fixture, true)
        fixture.view.mouseUp(with: try click(.leftMouseUp, at: center, in: window))
        XCTAssertEqual(primaryDragPhases, [.began, .ended])
        XCTAssertNil(fixture.input.getPrimaryClick())

        // Uncaptured, the activating press reports no click either.
        requestLock(fixture, false)
        capturesPrimaryDrag = false
        fixture.view.mouseDown(with: try click(.leftMouseDown, at: offCenter, in: window))
        requestLock(fixture, true)
        fixture.view.mouseUp(with: try click(.leftMouseUp, at: center, in: window))
        XCTAssertNil(fixture.input.getPrimaryClick())

        // A secondary press that engages the lock reports no secondary click.
        requestLock(fixture, false)
        fixture.view.rightMouseDown(with: try click(.rightMouseDown, at: offCenter, in: window))
        requestLock(fixture, true)
        fixture.view.rightMouseUp(with: try click(.rightMouseUp, at: center, in: window))
        XCTAssertEqual(secondaryClicks, 0)

        // Clicks pressed while locked arrive as usual, at the view's center.
        fixture.view.mouseDown(with: try click(.leftMouseDown, at: center, in: window))
        fixture.view.mouseUp(with: try click(.leftMouseUp, at: center, in: window))
        XCTAssertEqual(fixture.input.getPrimaryClick()?.position, Vector2(160, 120))
        fixture.view.rightMouseDown(with: try click(.rightMouseDown, at: center, in: window))
        fixture.view.rightMouseUp(with: try click(.rightMouseUp, at: center, in: window))
        XCTAssertEqual(secondaryClicks, 1)
    }
}
#endif
