import CoreGraphics

/// Turns touch gestures into the pointer events that a mouse or a trackpad produces, so a host's
/// handlers and the camera controllers work on a touch screen unchanged.
///
/// One finger is the primary button: it drags, and a tap is a click. A long press is a secondary click.
/// Two fingers pan, pinch and rotate. A gesture no handler takes moves the camera through ``Input``.
///
/// Points are in the view's own space (origin top-left, in points), as ``PointerDrag`` reports them.
/// It has no UIKit types, so its rules are tested on every platform.
@MainActor
final class TouchGestureTranslator {
    /// The host's handlers, as ``InputCaptureView`` takes them.
    struct Handlers {
        var onInputEvent: (() -> Void)?
        var onNavigationInput: (() -> Void)?
        var onPointerMove: ((PointerHover) -> Bool)?
        var onSecondaryClick: ((PointerClick) -> Void)?
        var onPrimaryDrag: ((PointerDrag) -> Bool)?
        var onTrackpadPan: ((PointerDrag) -> Bool)?
        var onMagnify: ((PointerMagnification) -> Bool)?
        var onRotate: ((PointerRotation) -> Bool)?
    }

    /// Scroll points that zoom an orbit camera as much as a magnification of 1: the inverse of its
    /// default `zoomSensitivity`, so the scene keeps up with the fingers.
    private static let scrollPerMagnification: Float = 25

    var input: Input
    var handlers = Handlers()
    /// The view's size in points.
    var viewSize = CGSize.zero

    private var lastDragPoint: CGPoint?
    private var lastHoverPoint: CGPoint?
    private var primaryDragIsCaptured = false

    init(input: Input) {
        self.input = input
    }

    // MARK: - One finger

    func tap(at point: CGPoint, count: Int = 1) {
        press(at: point)
        input.setLeftMouseButtonPressed(false)

        // The host sees a press and a release, as from a mouse, and can take the click with the release.
        let hostTookClick = primaryDragIsCaptured && reportPrimaryDrag(at: point, delta: .zero, phase: .ended)
        primaryDragIsCaptured = false
        lastDragPoint = nil
        guard !hostTookClick else { return }

        input.addPrimaryClick(click(at: point, count: count))
    }

    /// A long press, or the second button of a mouse.
    func secondaryClick(at point: CGPoint) {
        handlers.onInputEvent?()
        updatePointer(point)
        handlers.onSecondaryClick?(click(at: point, count: 1))
    }

    /// - Parameter point: Where the finger came down, before it moved far enough to be a drag.
    func dragBegan(at point: CGPoint) {
        press(at: point)
    }

    func dragMoved(to point: CGPoint) {
        guard let lastDragPoint else { return }

        handlers.onInputEvent?()
        updatePointer(point)
        let delta = Self.delta(from: lastDragPoint, to: point)
        self.lastDragPoint = point

        if primaryDragIsCaptured {
            _ = reportPrimaryDrag(at: point, delta: delta, phase: .changed)
        } else {
            input.setMouseDelta(delta)
            handlers.onNavigationInput?()
        }
    }

    func dragEnded(at point: CGPoint) {
        guard lastDragPoint != nil else { return }

        handlers.onInputEvent?()
        updatePointer(point)
        input.setLeftMouseButtonPressed(false)
        if primaryDragIsCaptured { _ = reportPrimaryDrag(at: point, delta: .zero, phase: .ended) }

        lastDragPoint = nil
        primaryDragIsCaptured = false
    }

    // MARK: - Two fingers

    /// - Parameter translation: How far the fingers moved since the last call.
    func pan(at point: CGPoint, by translation: CGPoint) {
        handlers.onInputEvent?()
        updatePointer(point)
        let movement = Self.delta(from: .zero, to: translation)
        guard movement != .zero else { return }

        // A trackpad pan reports how far the view moves over the content, against the fingers.
        let pointer = position(of: point)
        let drag = PointerDrag(
            position: pointer.position, viewportSize: pointer.viewportSize,
            delta: Vector2(-movement.x, -movement.y), phase: .changed)
        if handlers.onTrackpadPan?(drag) == true { return }

        input.addShiftScrollPan(movement)
        handlers.onNavigationInput?()
    }

    /// - Parameter magnification: The change of the pinch's scale since the last call. Positive zooms in.
    func magnify(at point: CGPoint, by magnification: CGFloat) {
        handlers.onInputEvent?()
        updatePointer(point)
        let pointer = position(of: point)
        let sample = PointerMagnification(
            position: pointer.position, viewportSize: pointer.viewportSize, magnification: Float(magnification))
        if handlers.onMagnify?(sample) == true { return }

        input.addScrollDelta(Float(magnification) * Self.scrollPerMagnification)
        handlers.onNavigationInput?()
    }

    /// - Parameter radians: The turn since the last call, clockwise on screen.
    func rotate(at point: CGPoint, by radians: CGFloat) {
        handlers.onInputEvent?()
        updatePointer(point)

        // A trackpad reports counterclockwise turns as positive.
        let pointer = position(of: point)
        _ = handlers.onRotate?(PointerRotation(
            position: pointer.position, viewportSize: pointer.viewportSize,
            rotationDegrees: Float(-radians * 180 / .pi)))
    }

    // MARK: - Pointer and focus

    func hover(at point: CGPoint, modifiers: Set<InputModifier>) {
        updatePointer(point)
        let delta = lastHoverPoint.map { Self.delta(from: $0, to: point) } ?? .zero
        lastHoverPoint = point
        let pointer = position(of: point)
        _ = handlers.onPointerMove?(PointerHover(
            position: pointer.position, viewportSize: pointer.viewportSize, delta: delta, modifiers: modifiers))
    }

    func hoverEnded() {
        lastHoverPoint = nil
    }

    /// Forgets the gesture in progress, whose end will not arrive.
    func reset() {
        lastDragPoint = nil
        lastHoverPoint = nil
        primaryDragIsCaptured = false
    }

    // MARK: - Shared steps

    private func press(at point: CGPoint) {
        handlers.onInputEvent?()
        input.resetTransientState()
        updatePointer(point)
        input.setLeftMouseButtonPressed(true)
        lastDragPoint = point
        primaryDragIsCaptured = reportPrimaryDrag(at: point, delta: .zero, phase: .began)
    }

    private func reportPrimaryDrag(at point: CGPoint, delta: Vector2, phase: PointerDragPhase) -> Bool {
        let pointer = position(of: point)
        return handlers.onPrimaryDrag?(PointerDrag(
            position: pointer.position, viewportSize: pointer.viewportSize, delta: delta, phase: phase)) ?? false
    }

    private func click(at point: CGPoint, count: Int) -> PointerClick {
        let pointer = position(of: point)
        return PointerClick(position: pointer.position, viewportSize: pointer.viewportSize, clickCount: count)
    }

    private func updatePointer(_ point: CGPoint) {
        let pointer = position(of: point)
        input.setMousePosition(pointer.position, viewportSize: pointer.viewportSize)
    }

    private func position(of point: CGPoint) -> (position: Vector2, viewportSize: Vector2) {
        let width = max(Float(viewSize.width), 1)
        let height = max(Float(viewSize.height), 1)
        return (
            Vector2(min(max(Float(point.x), 0), width), min(max(Float(point.y), 0), height)),
            Vector2(width, height)
        )
    }

    private static func delta(from start: CGPoint, to end: CGPoint) -> Vector2 {
        Vector2(Float(end.x - start.x), Float(end.y - start.y))
    }
}
