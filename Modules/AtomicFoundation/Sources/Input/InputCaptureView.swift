import SwiftUI

#if os(macOS)
import AppKit
#endif

public struct InputCaptureView: View {
    public init() {}

    public var body: some View {
        PlatformInputCaptureView()
    }
}

#if os(macOS)
private struct PlatformInputCaptureView: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        InputCaptureNSView()
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}

private final class InputCaptureNSView: NSView {
    private var leftMouseDownPoint: CGPoint?
    private var didDragLeftMouse = false

    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        Input.shared.setKeyPressed(event.keyCode, pressed: true)
    }

    override func keyUp(with event: NSEvent) {
        Input.shared.setKeyPressed(event.keyCode, pressed: false)
    }

    override func flagsChanged(with event: NSEvent) {
        Input.shared.setKeyPressed(KeyCode.shift, pressed: event.modifierFlags.contains(.shift))
    }

    override func mouseDown(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        leftMouseDownPoint = point
        didDragLeftMouse = false
        updatePointerPosition(point)
        Input.shared.setLeftMouseButtonPressed(true)
        window?.makeFirstResponder(self)
    }

    override func mouseUp(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)
        Input.shared.setLeftMouseButtonPressed(false)
        if !didDragLeftMouse {
            let pointer = pointerPosition(from: point)
            Input.shared.addPrimaryClick(position: pointer.position, viewportSize: pointer.viewportSize)
        }
        leftMouseDownPoint = nil
        didDragLeftMouse = false
    }

    override func rightMouseDown(with event: NSEvent) {
        updatePointerPosition(convert(event.locationInWindow, from: nil))
        Input.shared.setRightMouseButtonPressed(true)
        window?.makeFirstResponder(self)
    }

    override func rightMouseUp(with event: NSEvent) {
        updatePointerPosition(convert(event.locationInWindow, from: nil))
        Input.shared.setRightMouseButtonPressed(false)
    }

    override func mouseMoved(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        updatePointerPosition(convert(event.locationInWindow, from: nil))
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }

    override func mouseDragged(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)
        if let leftMouseDownPoint, distanceSquared(from: leftMouseDownPoint, to: point) > 16 {
            didDragLeftMouse = true
        }
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }

    override func rightMouseDragged(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        updatePointerPosition(convert(event.locationInWindow, from: nil))
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }

    override func scrollWheel(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        updatePointerPosition(convert(event.locationInWindow, from: nil))
        Input.shared.addScrollDelta(Float(event.scrollingDeltaY))
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.acceptsMouseMovedEvents = true
        window?.makeFirstResponder(self)
    }

    private func updatePointerPosition(_ point: CGPoint) {
        let pointer = pointerPosition(from: point)
        Input.shared.setMousePosition(pointer.position, viewportSize: pointer.viewportSize)
    }

    private func pointerPosition(from point: CGPoint) -> (position: Vector2, viewportSize: Vector2) {
        let width = max(Float(bounds.width), 1)
        let height = max(Float(bounds.height), 1)
        let x = min(max(Float(point.x), 0), width)
        let y = min(max(Float(bounds.height - point.y), 0), height)
        return (Vector2(x, y), Vector2(width, height))
    }

    private func distanceSquared(from a: CGPoint, to b: CGPoint) -> CGFloat {
        let dx = a.x - b.x
        let dy = a.y - b.y
        return dx * dx + dy * dy
    }
}
#else
private struct PlatformInputCaptureView: View {
    var body: some View {
        Color.clear
    }
}
#endif
