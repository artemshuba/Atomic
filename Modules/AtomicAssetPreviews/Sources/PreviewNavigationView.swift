import AppKit
import AtomicBase
import SwiftUI

/// Canvas hosts its view in a remote window that need not become the key window. Consume only
/// events delivered to this preview instead of borrowing an editor-wide keyboard/input scope.
struct PreviewNavigationView: NSViewRepresentable {
    let session: AssetPreviewSession

    func makeNSView(context: Context) -> PreviewNavigationNSView {
        let view = PreviewNavigationNSView()
        view.session = session
        return view
    }

    func updateNSView(_ view: PreviewNavigationNSView, context: Context) { view.session = session }
}

final class PreviewNavigationNSView: NSView {
    weak var session: AssetPreviewSession?
    private var lastPoint: NSPoint?
    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func mouseDown(with event: NSEvent) {
        lastPoint = convert(event.locationInWindow, from: nil)
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        guard let previous = lastPoint else { return }
        lastPoint = point
        session?.drag(Vector2(Float(point.x - previous.x), Float(point.y - previous.y)),
                      pan: event.modifierFlags.contains(.shift))
    }

    override func mouseUp(with event: NSEvent) { lastPoint = nil }

    override func scrollWheel(with event: NSEvent) {
        session?.zoom(Float(event.scrollingDeltaY) * 0.01)
    }

    override func magnify(with event: NSEvent) { session?.zoom(Float(event.magnification)) }
}
