import CoreGraphics
import Testing
@testable import AtomicBase

@MainActor
@Suite("Touch gestures as pointer input")
struct TouchGestureTranslatorTests {
    private let input = Input()
    private let gestures: TouchGestureTranslator

    init() {
        gestures = TouchGestureTranslator(input: input)
        gestures.viewSize = CGSize(width: 200, height: 100)
    }

    @Test("A free drag moves the camera as the primary button does")
    func freeDragFeedsMouseDelta() {
        gestures.dragBegan(at: CGPoint(x: 10, y: 10))
        #expect(input.isLeftMouseButtonPressed)

        gestures.dragMoved(to: CGPoint(x: 25, y: 14))
        gestures.dragMoved(to: CGPoint(x: 30, y: 20))
        #expect(input.getMouseDelta() == Vector2(20, 10))
        #expect(input.mousePosition == Vector2(30, 20))

        gestures.dragEnded(at: CGPoint(x: 30, y: 20))
        #expect(!input.isLeftMouseButtonPressed)
        #expect(input.getPrimaryClick() == nil)
    }

    @Test("A drag the host takes reports every phase and leaves the camera alone")
    func capturedDragGoesToHost() {
        var drags: [PointerDrag] = []
        gestures.handlers.onPrimaryDrag = { drags.append($0); return true }

        gestures.dragBegan(at: CGPoint(x: 10, y: 10))
        gestures.dragMoved(to: CGPoint(x: 15, y: 12))
        gestures.dragEnded(at: CGPoint(x: 15, y: 12))

        #expect(drags.map(\.phase) == [.began, .changed, .ended])
        #expect(drags.map(\.delta) == [.zero, Vector2(5, 2), .zero])
        #expect(input.getMouseDelta() == .zero)
    }

    @Test("A tap is a click, unless the host takes its release", arguments: [true, false])
    func tapClicks(hostTakesRelease: Bool) {
        gestures.handlers.onPrimaryDrag = { $0.phase == .began || hostTakesRelease }

        gestures.tap(at: CGPoint(x: 50, y: 60), count: 2)

        let click = PointerClick(position: Vector2(50, 60), viewportSize: Vector2(200, 100), clickCount: 2)
        #expect(input.getPrimaryClick() == (hostTakesRelease ? nil : click))
        #expect(!input.isLeftMouseButtonPressed)
    }

    @Test("Two fingers pan against their movement, or slide the camera when the host does not")
    func twoFingerPan() {
        var pan: PointerDrag?
        gestures.handlers.onTrackpadPan = { pan = $0; return true }
        gestures.pan(at: CGPoint(x: 50, y: 50), by: CGPoint(x: 6, y: -4))
        #expect(pan?.delta == Vector2(-6, 4))
        #expect(input.getShiftScrollPan() == .zero)

        gestures.handlers.onTrackpadPan = { _ in false }
        gestures.pan(at: CGPoint(x: 50, y: 50), by: CGPoint(x: 6, y: -4))
        #expect(input.getShiftScrollPan() == Vector2(6, -4))
    }

    @Test("A pinch without a handler zooms an orbit camera with the fingers")
    func pinchZooms() {
        var rig = OrbitCameraRig()
        let distance = rig.distance

        gestures.magnify(at: CGPoint(x: 50, y: 50), by: 0.1)
        rig.zoom(scrollDelta: input.getScrollDelta())

        #expect(abs(rig.distance / distance - 0.9) < 0.001)
    }

    @Test("A clockwise turn is negative, as from a trackpad")
    func rotationSign() {
        var degrees: Float?
        gestures.handlers.onRotate = { degrees = $0.rotationDegrees; return true }

        gestures.rotate(at: .zero, by: .pi / 2)

        #expect(degrees.map { abs($0 + 90) < 0.001 } == true)
    }

    @Test("After a reset the rest of an interrupted drag is ignored")
    func resetDropsDrag() {
        gestures.dragBegan(at: .zero)
        gestures.reset()
        gestures.dragMoved(to: CGPoint(x: 40, y: 0))

        #expect(input.getMouseDelta() == .zero)
    }

    @Test("Hardware keyboard usages give the key codes hosts bind", arguments: [
        (0x04, KeyCode.a), (0x1A, KeyCode.w), (0x16, KeyCode.s), (0x07, KeyCode.d), (0x2C, KeyCode.space),
        (0x29, KeyCode.escape), (0x50, KeyCode.leftArrow), (0x52, KeyCode.upArrow), (0xE1, KeyCode.shift),
        (0xE5, KeyCode.shift), (0xE3, KeyCode.command),
    ])
    func hidUsages(usage: Int, code: UInt16) {
        #expect(KeyCode.code(forHIDUsage: usage) == code)
    }

    @Test("An unknown key has no code")
    func unknownHIDUsage() {
        #expect(KeyCode.code(forHIDUsage: 0x9999) == nil)
    }
}
