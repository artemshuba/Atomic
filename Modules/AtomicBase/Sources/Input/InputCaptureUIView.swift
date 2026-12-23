#if os(iOS)
import SwiftUI
import UIKit

/// The iOS and iPadOS side of ``InputCaptureView``.
struct PlatformInputCaptureView: UIViewRepresentable {
    let input: Input
    let onFocusLost: (() -> Void)?
    let onInputEvent: (() -> Void)?
    let onNavigationInput: (() -> Void)?
    let onPointerMove: ((PointerHover) -> Bool)?
    let onCancelGesture: (() -> Bool)?
    let onSecondaryClick: ((PointerClick) -> Void)?
    let onPrimaryDrag: ((PointerDrag) -> Bool)?
    let onTrackpadPan: ((PointerDrag) -> Bool)?
    let onMagnify: ((PointerMagnification) -> Bool)?
    let onRotate: ((PointerRotation) -> Bool)?
    let onKeyDown: ((UInt16) -> Bool)?
    let onCopyCommand: (() -> Void)?
    let onPasteCommand: (() -> Void)?
    let canCopy: (() -> Bool)?
    let canPaste: (() -> Bool)?
    /// Drags from elsewhere and pointer lock are macOS features.
    let externalDrags: Void?
    let pointerLock: Void?

    func makeUIView(context: Context) -> InputCaptureUIView {
        let view = InputCaptureUIView(input: input)
        configure(view)
        return view
    }

    func updateUIView(_ view: InputCaptureUIView, context: Context) {
        view.replaceInput(input)
        configure(view)
    }

    private func configure(_ view: InputCaptureUIView) {
        view.gestures.handlers = TouchGestureTranslator.Handlers(
            onInputEvent: onInputEvent, onNavigationInput: onNavigationInput, onPointerMove: onPointerMove,
            onSecondaryClick: onSecondaryClick, onPrimaryDrag: onPrimaryDrag, onTrackpadPan: onTrackpadPan,
            onMagnify: onMagnify, onRotate: onRotate)
        view.onFocusLost = onFocusLost
        view.onCancelGesture = onCancelGesture
        view.onKeyDown = onKeyDown
        view.onCopyCommand = onCopyCommand
        view.onPasteCommand = onPasteCommand
        view.canCopy = canCopy
        view.canPaste = canPaste
    }
}

/// Recognizes touches, an iPad's pointer and a hardware keyboard, and passes them on as engine input.
final class InputCaptureUIView: UIView, UIGestureRecognizerDelegate {
    let gestures: TouchGestureTranslator
    var onFocusLost: (() -> Void)?
    var onCancelGesture: (() -> Bool)?
    var onKeyDown: ((UInt16) -> Bool)?
    var onCopyCommand: (() -> Void)?
    var onPasteCommand: (() -> Void)?
    var canCopy: (() -> Bool)?
    var canPaste: (() -> Bool)?

    private lazy var twoFingerPan = UIPanGestureRecognizer(target: self, action: #selector(panned))
    private lazy var pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinched))
    private lazy var rotation = UIRotationGestureRecognizer(target: self, action: #selector(rotated))

    override var canBecomeFirstResponder: Bool { true }

    private var input: Input { gestures.input }

    init(input: Input) {
        gestures = TouchGestureTranslator(input: input)
        super.init(frame: .zero)

        backgroundColor = .clear
        isMultipleTouchEnabled = true
        addGestures()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("InputCaptureUIView is created in code")
    }

    // MARK: - Focus

    /// Takes another scope. The host's `onFocusLost` can write view state, so it waits for the end of the
    /// SwiftUI update that calls this.
    func replaceInput(_ newInput: Input) {
        guard input !== newInput else { return }

        let ownedInput = input.captureOwner === self
        releaseCapturedInput(notifyingHost: false)
        gestures.input = newInput
        if isFirstResponder { claimInput() }
        if ownedInput {
            DispatchQueue.main.async { [weak self] in self?.onFocusLost?() }
        }
    }

    override func becomeFirstResponder() -> Bool {
        guard super.becomeFirstResponder() else { return false }

        claimInput()
        return true
    }

    override func resignFirstResponder() -> Bool {
        guard super.resignFirstResponder() else { return false }

        releaseCapturedInput()
        return true
    }

    override func willMove(toWindow newWindow: UIWindow?) {
        NotificationCenter.default.removeObserver(self)
        releaseCapturedInput()
        super.willMove(toWindow: newWindow)
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        guard window != nil else { return }

        // The releases of keys and touches held now go to whoever comes to the front.
        NotificationCenter.default.addObserver(
            self, selector: #selector(focusWasLost), name: UIApplication.willResignActiveNotification, object: nil)
        _ = becomeFirstResponder()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        gestures.viewSize = bounds.size
    }

    private func focus() {
        if !isFirstResponder { _ = becomeFirstResponder() }
        claimInput()
    }

    private func claimInput() {
        guard input.captureOwner !== self else { return }

        (input.captureOwner as? InputCaptureUIView)?.releaseCapturedInput()
        input.captureOwner = self
    }

    private func releaseCapturedInput(notifyingHost: Bool = true) {
        gestures.reset()
        guard input.captureOwner === self else { return }

        input.releaseAllInputs()
        input.captureOwner = nil
        if notifyingHost { onFocusLost?() }
    }

    @objc private func focusWasLost() {
        releaseCapturedInput()
    }

    // MARK: - Keyboard

    override func pressesBegan(_ presses: Set<UIPress>, with event: UIPressesEvent?) {
        let unhandled = presses.filter { !keyWentDown($0) }
        if !unhandled.isEmpty { super.pressesBegan(unhandled, with: event) }
    }

    override func pressesEnded(_ presses: Set<UIPress>, with event: UIPressesEvent?) {
        releaseKeys(of: presses)
        super.pressesEnded(presses, with: event)
    }

    override func pressesCancelled(_ presses: Set<UIPress>, with event: UIPressesEvent?) {
        releaseKeys(of: presses)
        super.pressesCancelled(presses, with: event)
    }

    /// Returns whether the key stops here. Like on macOS, only unused Command shortcuts go on.
    private func keyWentDown(_ press: UIPress) -> Bool {
        guard let key = press.key, let code = KeyCode.code(forHIDUsage: key.keyCode.rawValue) else { return false }

        claimInput()
        gestures.handlers.onInputEvent?()
        input.setKeyPressed(code, pressed: true)
        if code == KeyCode.escape {
            _ = onCancelGesture?()
            return true
        }

        return onKeyDown?(code) == true || !key.modifierFlags.contains(.command)
    }

    private func releaseKeys(of presses: Set<UIPress>) {
        for press in presses {
            guard let key = press.key, let code = KeyCode.code(forHIDUsage: key.keyCode.rawValue) else { continue }

            gestures.handlers.onInputEvent?()
            input.setKeyPressed(code, pressed: false)
        }
    }

    // MARK: - Clipboard

    override func canPerformAction(_ action: Selector, withSender sender: Any?) -> Bool {
        switch action {
        case #selector(copy(_:)): onCopyCommand != nil && canCopy?() ?? true
        case #selector(paste(_:)): onPasteCommand != nil && canPaste?() ?? true
        default: super.canPerformAction(action, withSender: sender)
        }
    }

    override func copy(_ sender: Any?) {
        onCopyCommand?()
    }

    override func paste(_ sender: Any?) {
        onPasteCommand?()
    }

    // MARK: - Gestures

    private func addGestures() {
        let doubleTap = UITapGestureRecognizer(target: self, action: #selector(tapped))
        doubleTap.numberOfTapsRequired = 2
        let drag = UIPanGestureRecognizer(target: self, action: #selector(dragged))
        drag.maximumNumberOfTouches = 1
        // The right button of a mouse on an iPad.
        let secondaryClick = UITapGestureRecognizer(target: self, action: #selector(secondaryClicked))
        secondaryClick.buttonMaskRequired = .secondary

        // A trackpad or a wheel on an iPad scrolls without a touch.
        twoFingerPan.minimumNumberOfTouches = 2
        twoFingerPan.maximumNumberOfTouches = 2
        twoFingerPan.allowedScrollTypesMask = .all

        let recognizers = [
            UITapGestureRecognizer(target: self, action: #selector(tapped)), doubleTap, drag, secondaryClick,
            UILongPressGestureRecognizer(target: self, action: #selector(longPressed)),
            twoFingerPan, pinch, rotation,
            UIHoverGestureRecognizer(target: self, action: #selector(hovered)),
        ]
        for recognizer in recognizers {
            recognizer.delegate = self
            addGestureRecognizer(recognizer)
        }
    }

    /// Two fingers can pan, pinch and turn at once. A single tap also comes before a double one, as with a mouse.
    func gestureRecognizer(
        _ first: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith second: UIGestureRecognizer
    ) -> Bool {
        let twoFingered: [UIGestureRecognizer] = [twoFingerPan, pinch, rotation]
        if twoFingered.contains(first) && twoFingered.contains(second) { return true }

        return first is UITapGestureRecognizer && second is UITapGestureRecognizer
    }

    @objc private func tapped(_ recognizer: UITapGestureRecognizer) {
        focus()
        gestures.tap(at: recognizer.location(in: self), count: recognizer.numberOfTapsRequired)
    }

    @objc private func longPressed(_ recognizer: UILongPressGestureRecognizer) {
        guard recognizer.state == .began else { return }

        focus()
        gestures.secondaryClick(at: recognizer.location(in: self))
    }

    @objc private func secondaryClicked(_ recognizer: UITapGestureRecognizer) {
        focus()
        gestures.secondaryClick(at: recognizer.location(in: self))
    }

    @objc private func dragged(_ recognizer: UIPanGestureRecognizer) {
        let point = recognizer.location(in: self)
        switch recognizer.state {
        case .began:
            // The finger has already moved by now. A handle under its first point is the one it means.
            let moved = recognizer.translation(in: self)
            focus()
            gestures.dragBegan(at: CGPoint(x: point.x - moved.x, y: point.y - moved.y))
            gestures.dragMoved(to: point)
        case .changed:
            gestures.dragMoved(to: point)
        case .ended, .cancelled, .failed:
            gestures.dragEnded(at: point)
        default:
            break
        }
    }

    @objc private func panned(_ recognizer: UIPanGestureRecognizer) {
        guard isMoving(recognizer) else { return }

        gestures.pan(at: recognizer.location(in: self), by: recognizer.translation(in: self))
        recognizer.setTranslation(.zero, in: self)
    }

    @objc private func pinched(_ recognizer: UIPinchGestureRecognizer) {
        guard isMoving(recognizer) else { return }

        gestures.magnify(at: recognizer.location(in: self), by: recognizer.scale - 1)
        recognizer.scale = 1
    }

    @objc private func rotated(_ recognizer: UIRotationGestureRecognizer) {
        guard isMoving(recognizer) else { return }

        gestures.rotate(at: recognizer.location(in: self), by: recognizer.rotation)
        recognizer.rotation = 0
    }

    @objc private func hovered(_ recognizer: UIHoverGestureRecognizer) {
        guard recognizer.state == .began || recognizer.state == .changed else {
            gestures.hoverEnded()
            return
        }

        gestures.hover(at: recognizer.location(in: self), modifiers: Self.modifiers(of: recognizer.modifierFlags))
    }

    /// Whether a two-finger gesture moved, taking the focus when it starts.
    private func isMoving(_ recognizer: UIGestureRecognizer) -> Bool {
        if recognizer.state == .began { focus() }
        return recognizer.state == .began || recognizer.state == .changed
    }

    private static func modifiers(of flags: UIKeyModifierFlags) -> Set<InputModifier> {
        var modifiers = Set<InputModifier>()
        if flags.contains(.shift) { modifiers.insert(.shift) }
        if flags.contains(.command) { modifiers.insert(.command) }
        if flags.contains(.alternate) { modifiers.insert(.option) }
        if flags.contains(.control) { modifiers.insert(.control) }
        return modifiers
    }
}
#endif
