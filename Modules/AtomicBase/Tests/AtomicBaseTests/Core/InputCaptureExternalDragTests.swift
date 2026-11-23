import XCTest
@testable import AtomicBase

#if os(macOS)
import AppKit

/// Drags from elsewhere in the host over the viewport: the capture view registers for the host's
/// types, reports the drop point in viewport points (origin top-left, like `PointerDrag`), and hides
/// the drag image only while the host takes the drag.
@MainActor
final class InputCaptureExternalDragTests: XCTestCase {
    private let itemType = NSPasteboard.PasteboardType("com.example.library-item")

    private func makeView() -> InputCaptureNSView {
        let view = InputCaptureNSView(onInputEvent: nil, onNavigationInput: nil, onPointerMove: nil,
                                      onCancelGesture: nil, onSecondaryClick: nil, onPrimaryDrag: nil,
                                      onTrackpadPan: nil, onMagnify: nil, onRotate: nil, onKeyDown: nil)
        view.frame = NSRect(x: 0, y: 0, width: 400, height: 300)
        return view
    }

    func testAcceptedDragReportsViewportPointsAndHidesTheDragImage() {
        let view = makeView()
        var updates: [Vector2] = []
        var drops: [Vector2] = []
        var exits = 0
        view.externalDrags = ExternalDragHandlers(
            types: [itemType],
            onUpdate: { updates.append($0.position); return true },
            onExit: { exits += 1 },
            onDrop: { drops.append($0.position); return true })
        XCTAssertEqual(view.registeredDraggedTypes, [itemType])

        let drag = FakeDraggingInfo(location: NSPoint(x: 120, y: 100))
        XCTAssertEqual(view.draggingEntered(drag), .copy)
        XCTAssertEqual(updates, [Vector2(120, 200)])
        XCTAssertEqual(drag.enumerations, 1)
        XCTAssertFalse(drag.animatesToDestination)

        XCTAssertTrue(view.performDragOperation(drag))
        XCTAssertEqual(drops, [Vector2(120, 200)])
        view.draggingExited(drag)
        XCTAssertEqual(exits, 1)

        view.externalDrags = nil
        XCTAssertTrue(view.registeredDraggedTypes.isEmpty)
    }

    func testRefusedDragKeepsItsImage() {
        let view = makeView()
        view.externalDrags = ExternalDragHandlers(types: [itemType], onUpdate: { _ in false },
                                                  onExit: {}, onDrop: { _ in false })
        let drag = FakeDraggingInfo(location: NSPoint(x: 10, y: 10))
        XCTAssertEqual(view.draggingUpdated(drag), [])
        XCTAssertEqual(drag.enumerations, 0)
    }

    /// Undo and the keys go to the viewport after a drop, and stay where they are after a refused one.
    func testDropTakesTheKeyboard() {
        for accepts in [true, false] {
            let view = makeView()
            view.externalDrags = ExternalDragHandlers(types: [itemType], onUpdate: { _ in accepts },
                                                      onExit: {}, onDrop: { _ in accepts })
            let window = KeyNotingWindow(contentRect: view.frame, styleMask: [.titled],
                                         backing: .buffered, defer: true)
            window.contentView = view
            window.makeFirstResponder(nil)
            let drag = FakeDraggingInfo(location: NSPoint(x: 10, y: 10))

            XCTAssertEqual(view.performDragOperation(drag), accepts)

            XCTAssertEqual(window.keyRequests, accepts ? 1 : 0)
            XCTAssertEqual(window.firstResponder === view, accepts)
        }
    }
}

/// Notes being asked to become the key window.
private final class KeyNotingWindow: NSWindow {
    var keyRequests = 0

    override func makeKey() { keyRequests += 1 }
}

private final class FakeDraggingInfo: NSObject, NSDraggingInfo {
    let draggingLocation: NSPoint
    let draggingPasteboard = NSPasteboard(name: NSPasteboard.Name("com.example.input-capture-drag-tests"))
    var enumerations = 0
    var draggingFormation: NSDraggingFormation = .default
    var animatesToDestination = true
    var numberOfValidItemsForDrop = 1

    init(location: NSPoint) { draggingLocation = location }

    var draggingDestinationWindow: NSWindow? { nil }
    var draggingSourceOperationMask: NSDragOperation { .copy }
    var draggedImageLocation: NSPoint { draggingLocation }
    var draggedImage: NSImage? { nil }
    var draggingSource: Any? { nil }
    var draggingSequenceNumber: Int { 1 }
    var springLoadingHighlight: NSSpringLoadingHighlight { .none }

    func slideDraggedImage(to screenPoint: NSPoint) {}
    func resetSpringLoading() {}

    func enumerateDraggingItems(options enumOpts: NSDraggingItemEnumerationOptions = [],
                                for view: NSView?,
                                classes classArray: [AnyClass],
                                searchOptions: [NSPasteboard.ReadingOptionKey: Any] = [:],
                                using block: (NSDraggingItem, Int, UnsafeMutablePointer<ObjCBool>) -> Void) {
        enumerations += 1
    }
}
#endif
