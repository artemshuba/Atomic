import SwiftUI

#if os(macOS)
import AppKit
#endif

/// A transparent SwiftUI view that captures mouse/trackpad input over the viewport and forwards it
/// as engine pointer events. Gesture callbacks return `Bool` — `true` means the gesture was handled
/// (consumed), so the host can fall back to other behavior when it returns `false`.
public struct InputCaptureView: View {
    private let input: Input
    private let onFocusLost: (() -> Void)?
    private let onInputEvent: (() -> Void)?
    private let onNavigationInput: (() -> Void)?
    private let onPointerMove: ((PointerHover) -> Bool)?
    private let onCancelGesture: (() -> Bool)?
    private let onSecondaryClick: ((PointerClick) -> Void)?
    private let onPrimaryDrag: ((PointerDrag) -> Bool)?
    private let onTrackpadPan: ((PointerDrag) -> Bool)?
    private let onMagnify: ((PointerMagnification) -> Bool)?
    private let onRotate: ((PointerRotation) -> Bool)?
    private let onKeyDown: ((UInt16) -> Bool)?
    private let onCopyCommand: (() -> Void)?
    private let onPasteCommand: (() -> Void)?
    private let canCopy: (() -> Bool)?
    private let canPaste: (() -> Bool)?
    #if os(macOS)
    private var externalDrags: ExternalDragHandlers?
    private var pointerLockRequest: Binding<Bool>?
    #endif

    /// Creates a capture view for the legacy single-viewport ``Input/shared`` scope.
    /// The original callback order is preserved, including an unlabeled `onInputEvent` trailing closure.
    /// Use the scoped initializer to receive focus-loss callbacks or isolate multiple viewports.
    public init(
        onInputEvent: (() -> Void)? = nil,
        onNavigationInput: (() -> Void)? = nil,
        onPointerMove: ((PointerHover) -> Bool)? = nil,
        onCancelGesture: (() -> Bool)? = nil,
        onSecondaryClick: ((PointerClick) -> Void)? = nil,
        onPrimaryDrag: ((PointerDrag) -> Bool)? = nil,
        onTrackpadPan: ((PointerDrag) -> Bool)? = nil,
        onMagnify: ((PointerMagnification) -> Bool)? = nil,
        onRotate: ((PointerRotation) -> Bool)? = nil,
        onKeyDown: ((UInt16) -> Bool)? = nil,
        onCopyCommand: (() -> Void)? = nil,
        onPasteCommand: (() -> Void)? = nil,
        canCopy: (() -> Bool)? = nil,
        canPaste: (() -> Bool)? = nil
    ) {
        self.init(input: .shared, onInputEvent: onInputEvent, onNavigationInput: onNavigationInput,
            onPointerMove: onPointerMove, onCancelGesture: onCancelGesture,
            onSecondaryClick: onSecondaryClick, onPrimaryDrag: onPrimaryDrag,
            onTrackpadPan: onTrackpadPan, onMagnify: onMagnify, onRotate: onRotate,
            onKeyDown: onKeyDown, onCopyCommand: onCopyCommand, onPasteCommand: onPasteCommand,
            canCopy: canCopy, canPaste: canPaste)
    }

    /// Creates a scoped input-capture view. Each closure is optional; omit unneeded gestures.
    ///
    /// - Parameter input: Reused scope paired with this viewport’s camera/selection; independent
    ///   viewports need separate scopes. Pass `.shared` for a legacy single-viewport host.
    /// - Parameter onFocusLost: Called after held/transient input is released on focus loss or detach.
    ///   End host gestures here; this does not invoke the Escape/deselect callback.
    /// - Parameter onKeyDown: Called once per key press with the platform `keyCode` (see ``KeyCode``)
    ///   while the capture view is first responder. Auto-repeat while the key is held does not call it
    ///   again, so a toggle bound here flips once per press; poll ``Input/isKeyPressed(_:)`` for
    ///   behavior that lasts while a key is held. Return `true` to consume the key. Returning `false` or
    ///   omitting the closure consumes normal keys after updating the supplied `Input` so AppKit does not
    ///   treat WASD-style camera controls as invalid text input; unhandled Command-modified events
    ///   still forward to the responder chain for menu shortcuts. A repeat is consumed or forwarded
    ///   the way its press was. `Escape` is handled by `onCancelGesture` and is not delivered here,
    ///   repeats included.
    /// - Parameters onCopyCommand/onPasteCommand: Wired to the responder-chain `copy:`/`paste:` actions
    ///   so the host's standard Edit ▸ Copy / Paste menu items (and ⌘C / ⌘V) drive a viewport clipboard
    ///   while the capture view is first responder — without stealing those shortcuts from text fields,
    ///   which sit closer in the responder chain. `canCopy`/`canPaste` back the menu-item validation
    ///   (enabled/greyed state).
    public init(
        input: Input,
        onFocusLost: (() -> Void)? = nil,
        onInputEvent: (() -> Void)? = nil,
        onNavigationInput: (() -> Void)? = nil,
        onPointerMove: ((PointerHover) -> Bool)? = nil,
        onCancelGesture: (() -> Bool)? = nil,
        onSecondaryClick: ((PointerClick) -> Void)? = nil,
        onPrimaryDrag: ((PointerDrag) -> Bool)? = nil,
        onTrackpadPan: ((PointerDrag) -> Bool)? = nil,
        onMagnify: ((PointerMagnification) -> Bool)? = nil,
        onRotate: ((PointerRotation) -> Bool)? = nil,
        onKeyDown: ((UInt16) -> Bool)? = nil,
        onCopyCommand: (() -> Void)? = nil,
        onPasteCommand: (() -> Void)? = nil,
        canCopy: (() -> Bool)? = nil,
        canPaste: (() -> Bool)? = nil
    ) {
        self.input = input
        self.onFocusLost = onFocusLost
        self.onInputEvent = onInputEvent
        self.onNavigationInput = onNavigationInput
        self.onPointerMove = onPointerMove
        self.onCancelGesture = onCancelGesture
        self.onSecondaryClick = onSecondaryClick
        self.onPrimaryDrag = onPrimaryDrag
        self.onTrackpadPan = onTrackpadPan
        self.onMagnify = onMagnify
        self.onRotate = onRotate
        self.onKeyDown = onKeyDown
        self.onCopyCommand = onCopyCommand
        self.onPasteCommand = onPasteCommand
        self.canCopy = canCopy
        self.canPaste = canPaste
    }

    /// SwiftUI body that installs the platform input-capture view.
    public var body: some View {
        PlatformInputCaptureView(
            input: input,
            onFocusLost: onFocusLost,
            onInputEvent: onInputEvent,
            onNavigationInput: onNavigationInput,
            onPointerMove: onPointerMove,
            onCancelGesture: onCancelGesture,
            onSecondaryClick: onSecondaryClick,
            onPrimaryDrag: onPrimaryDrag,
            onTrackpadPan: onTrackpadPan,
            onMagnify: onMagnify,
            onRotate: onRotate,
            onKeyDown: onKeyDown,
            onCopyCommand: onCopyCommand,
            onPasteCommand: onPasteCommand,
            canCopy: canCopy,
            canPaste: canPaste,
            externalDrags: platformExternalDrags,
            pointerLock: platformPointerLock
        )
    }

    #if os(macOS)
    private var platformExternalDrags: ExternalDragHandlers? { externalDrags }
    private var platformPointerLock: Binding<Bool>? { pointerLockRequest }
    #else
    private var platformExternalDrags: Void? { nil }
    private var platformPointerLock: Void? { nil }
    #endif
}

#if os(macOS)
/// A drag from elsewhere in the app (a library panel) over an ``InputCaptureView``. `position` and
/// `viewportSize` are in viewport points, origin top-left — the same space as ``PointerDrag``.
public struct ExternalDragEvent {
    public let position: Vector2
    public let viewportSize: Vector2
    public let pasteboard: NSPasteboard
}

struct ExternalDragHandlers {
    let types: [NSPasteboard.PasteboardType]
    let onUpdate: (ExternalDragEvent) -> Bool
    let onExit: () -> Void
    let onDrop: (ExternalDragEvent) -> Bool
}

public extension InputCaptureView {
    /// Accepts drags of `types` from elsewhere in the app. `onUpdate` answers whether a drop at that
    /// point would be taken; while it would, the host previews the drop itself (the object in the
    /// scene) and the dragging image is hidden — AppKit restores it when the drag leaves. `onExit`
    /// fires when the drag leaves or ends without a drop here; `onDrop` takes the drop.
    func acceptingExternalDrags(of types: [NSPasteboard.PasteboardType],
                                onUpdate: @escaping (ExternalDragEvent) -> Bool,
                                onExit: @escaping () -> Void,
                                onDrop: @escaping (ExternalDragEvent) -> Bool) -> InputCaptureView {
        var view = self
        view.externalDrags = ExternalDragHandlers(types: types, onUpdate: onUpdate, onExit: onExit, onDrop: onDrop)
        return view
    }

    /// Requests relative-mouse mode (pointer lock) while `isLocked` is `true`. Off unless a host
    /// applies this modifier.
    ///
    /// While the lock is engaged the system cursor is hidden and held at the view's center, the view
    /// is first responder, ``Input/isPointerLocked`` reports `true`, and every mouse movement — with or
    /// without a button held — reaches ``Input/getMouseDelta()`` as raw motion (x right, y down, in
    /// points). Clicks and scroll still arrive as usual, at the view's center. The press that engages
    /// the lock — a click whose handler sets `isLocked` — is not reported as a click when it is
    /// released, although a captured `onPrimaryDrag` still receives `.ended`. Releasing restores the
    /// cursor where it was before the lock.
    ///
    /// Release is explicit: the host sets `isLocked` to `false`. The view also releases on its own when
    /// keeping the lock would trap the cursor — Escape (consumed, so `onCancelGesture` does not run for
    /// that press), focus loss to another responder, window, or app, removal from the window, and
    /// ``VirtualInputSource/releaseAll()`` on the same scope — and then writes `false` back to
    /// `isLocked` on the next main-queue turn. A request made while the view is not in the key window
    /// of the active app is refused the same way, so request the lock in response to a user action in
    /// the viewport, such as a click.
    ///
    /// - Parameter isLocked: Host-owned lock request; the view writes only `false` back.
    func pointerLock(_ isLocked: Binding<Bool>) -> InputCaptureView {
        var view = self
        view.pointerLockRequest = isLocked
        return view
    }
}

private struct PlatformInputCaptureView: NSViewRepresentable {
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
    let externalDrags: ExternalDragHandlers?
    let pointerLock: Binding<Bool>?

    func makeNSView(context: Context) -> NSView {
        let view = InputCaptureNSView(
            input: input,
            onFocusLost: onFocusLost,
            onInputEvent: onInputEvent,
            onNavigationInput: onNavigationInput,
            onPointerMove: onPointerMove,
            onCancelGesture: onCancelGesture,
            onSecondaryClick: onSecondaryClick,
            onPrimaryDrag: onPrimaryDrag,
            onTrackpadPan: onTrackpadPan,
            onMagnify: onMagnify,
            onRotate: onRotate,
            onKeyDown: onKeyDown,
            onCopyCommand: onCopyCommand,
            onPasteCommand: onPasteCommand,
            canCopy: canCopy,
            canPaste: canPaste
        )
        view.externalDrags = externalDrags
        view.updatePointerLockRequest(pointerLock)
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        (nsView as? InputCaptureNSView)?.replaceInput(input)
        (nsView as? InputCaptureNSView)?.onFocusLost = onFocusLost
        (nsView as? InputCaptureNSView)?.onInputEvent = onInputEvent
        (nsView as? InputCaptureNSView)?.onNavigationInput = onNavigationInput
        (nsView as? InputCaptureNSView)?.onPointerMove = onPointerMove
        (nsView as? InputCaptureNSView)?.onCancelGesture = onCancelGesture
        (nsView as? InputCaptureNSView)?.onSecondaryClick = onSecondaryClick
        (nsView as? InputCaptureNSView)?.onPrimaryDrag = onPrimaryDrag
        (nsView as? InputCaptureNSView)?.onTrackpadPan = onTrackpadPan
        (nsView as? InputCaptureNSView)?.onMagnify = onMagnify
        (nsView as? InputCaptureNSView)?.onRotate = onRotate
        (nsView as? InputCaptureNSView)?.onKeyDown = onKeyDown
        (nsView as? InputCaptureNSView)?.onCopyCommand = onCopyCommand
        (nsView as? InputCaptureNSView)?.onPasteCommand = onPasteCommand
        (nsView as? InputCaptureNSView)?.canCopy = canCopy
        (nsView as? InputCaptureNSView)?.canPaste = canPaste
        (nsView as? InputCaptureNSView)?.externalDrags = externalDrags
        (nsView as? InputCaptureNSView)?.updatePointerLockRequest(pointerLock)
    }
}

// atomic-feature: editor.viewport_input_lifecycle
final class InputCaptureNSView: NSView, NSMenuItemValidation, PointerLockHolder {
    private(set) var input: Input = .shared
    var onFocusLost: (() -> Void)?
    private var leftMouseDownPoint: CGPoint?
    private var rightMouseDownPoint: CGPoint?
    private var lastPointerMovePoint: CGPoint?
    private var lastLeftDragPoint: CGPoint?
    private var lastRightDragPoint: CGPoint?
    private var didDragLeftMouse = false
    private var didDragRightMouse = false
    private var primaryDragIsCaptured = false
    var onInputEvent: (() -> Void)?
    /// Fired when an event feeds this scope’s `Input` camera-navigation state (an uncaptured primary
    /// drag, a secondary drag, or scroll) — the input the orbit camera consumes. Hosts that maintain
    /// a "look through camera" mode use this to hand control back to their navigable rig.
    var onNavigationInput: (() -> Void)?
    var onPointerMove: ((PointerHover) -> Bool)?
    var onCancelGesture: (() -> Bool)?
    var onSecondaryClick: ((PointerClick) -> Void)?
    var onPrimaryDrag: ((PointerDrag) -> Bool)?
    var onTrackpadPan: ((PointerDrag) -> Bool)?
    var onMagnify: ((PointerMagnification) -> Bool)?
    var onRotate: ((PointerRotation) -> Bool)?
    var onKeyDown: ((UInt16) -> Bool)?
    /// Responder-chain `copy:` / `paste:` handlers (see ``InputCaptureView``). Present only for the host
    /// that wants the standard Edit ▸ Copy/Paste menu items routed to a viewport clipboard.
    var onCopyCommand: (() -> Void)?
    var onPasteCommand: (() -> Void)?
    var canCopy: (() -> Bool)?
    var canPaste: (() -> Bool)?
    /// Drags from elsewhere this viewport accepts (see ``InputCaptureView/acceptingExternalDrags``).
    var externalDrags: ExternalDragHandlers? {
        didSet {
            let types = externalDrags?.types ?? []
            guard types != (oldValue?.types ?? []) else { return }
            unregisterDraggedTypes()
            if !types.isEmpty {
                registerForDraggedTypes(types)
            }
        }
    }

    /// System-cursor operations behind pointer lock; tests substitute a recorder.
    var pointerLockSystem: any PointerLockSystem = SystemPointerLock()
    private var pointerLockRequest: Binding<Bool>?
    /// Whether this view holds the system pointer lock.
    private(set) var isPointerLockEngaged = false
    /// Set when the lock ends without the host asking (Escape, focus loss, refusal). A `true` request
    /// is ignored until the host's binding reads `false`, so a stale `true` seen before the deferred
    /// write-back lands cannot re-engage the lock.
    private var awaitsHostPointerUnlock = false
    /// How far engaging the lock warped the cursor, in points (x right, y down). AppKit folds a warp
    /// into the next mouse event's delta, so the first locked motion subtracts it.
    private var pendingPointerWarpDelta: Vector2 = .zero
    /// Keys whose latest press went up the responder chain; their repeats follow it there.
    private var forwardedKeyDowns: Set<UInt16> = []

    init(
        input: Input = .shared,
        onFocusLost: (() -> Void)? = nil,
        onInputEvent: (() -> Void)?,
        onNavigationInput: (() -> Void)?,
        onPointerMove: ((PointerHover) -> Bool)?,
        onCancelGesture: (() -> Bool)?,
        onSecondaryClick: ((PointerClick) -> Void)?,
        onPrimaryDrag: ((PointerDrag) -> Bool)?,
        onTrackpadPan: ((PointerDrag) -> Bool)?,
        onMagnify: ((PointerMagnification) -> Bool)?,
        onRotate: ((PointerRotation) -> Bool)?,
        onKeyDown: ((UInt16) -> Bool)?,
        onCopyCommand: (() -> Void)? = nil,
        onPasteCommand: (() -> Void)? = nil,
        canCopy: (() -> Bool)? = nil,
        canPaste: (() -> Bool)? = nil
    ) {
        self.input = input
        self.onFocusLost = onFocusLost
        self.onInputEvent = onInputEvent
        self.onNavigationInput = onNavigationInput
        self.onPointerMove = onPointerMove
        self.onCancelGesture = onCancelGesture
        self.onSecondaryClick = onSecondaryClick
        self.onPrimaryDrag = onPrimaryDrag
        self.onTrackpadPan = onTrackpadPan
        self.onMagnify = onMagnify
        self.onRotate = onRotate
        self.onKeyDown = onKeyDown
        self.onCopyCommand = onCopyCommand
        self.onPasteCommand = onPasteCommand
        self.canCopy = canCopy
        self.canPaste = canPaste
        super.init(frame: .zero)
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
    }

    /// The window's title bar is the window's, though the view goes on under it (``NSView/liesUnderTitleBar(_:)``).
    override func hitTest(_ point: NSPoint) -> NSView? {
        liesUnderTitleBar(point) ? nil : super.hitTest(point)
    }

    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        claimInput()
        updateModifierKeys(with: event)
        notifyInputEvent()
        input.setKeyPressed(event.keyCode, pressed: true)
        // Auto-repeat is not a new press: host callbacks run once per press, and a repeat is consumed
        // or forwarded the way its press was.
        if event.isARepeat {
            if forwardedKeyDowns.contains(event.keyCode) {
                super.keyDown(with: event)
            }
            return
        }
        forwardedKeyDowns.remove(event.keyCode)
        if event.keyCode == KeyCode.escape {
            if isPointerLockEngaged {
                releasePointerLock(reportingToHost: true)
                return
            }
            _ = onCancelGesture?()
            return
        }
        if onKeyDown?(event.keyCode) == true {
            return
        }
        if shouldForwardUnhandledKeyDown(event) {
            forwardedKeyDowns.insert(event.keyCode)
            super.keyDown(with: event)
        }
    }

    override func keyUp(with event: NSEvent) {
        notifyInputEvent()
        input.setKeyPressed(event.keyCode, pressed: false)
        forwardedKeyDowns.remove(event.keyCode)
    }

    // MARK: - Clipboard (responder chain)

    // `copy:` / `paste:` fire from the host's standard Edit menu items (and their ⌘C / ⌘V key
    // equivalents) only while this view is first responder. A focused text field sits closer in the
    // responder chain and keeps its own copy/paste, so the viewport clipboard never shadows text editing.

    @objc func copy(_ sender: Any?) {
        onCopyCommand?()
    }

    @objc func paste(_ sender: Any?) {
        onPasteCommand?()
    }

    /// A host that wires neither leaves the commands to whoever is next in the responder chain.
    override func responds(to selector: Selector!) -> Bool {
        switch selector {
        case #selector(copy(_:)): isWired { onCopyCommand != nil }
        case #selector(paste(_:)): isWired { onPasteCommand != nil }
        default: super.responds(to: selector)
        }
    }

    /// Whether the host wired a command. Asked off the main thread, where no command is sent, it says no.
    private nonisolated func isWired(_ isWired: @MainActor () -> Bool) -> Bool {
        Thread.isMainThread && MainActor.assumeIsolated(isWired)
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(copy(_:)):
            return canCopy?() ?? (onCopyCommand != nil)
        case #selector(paste(_:)):
            return canPaste?() ?? (onPasteCommand != nil)
        default:
            return true
        }
    }

    override func flagsChanged(with event: NSEvent) {
        claimInput()
        notifyInputEvent()
        updateModifierKeys(with: event)
        replayPrimaryDrag()
    }

    /// Reports a captured drag again where it is, so what a held key changes shows at once and not with the next move.
    private func replayPrimaryDrag() {
        guard primaryDragIsCaptured, didDragLeftMouse, let point = lastLeftDragPoint else { return }

        let pointer = pointerPosition(from: point)
        _ = onPrimaryDrag?(PointerDrag(
            position: pointer.position,
            viewportSize: pointer.viewportSize,
            delta: .zero,
            phase: .changed
        ))
    }

    func shouldForwardUnhandledKeyDown(_ event: NSEvent) -> Bool {
        event.modifierFlags.contains(.command)
    }

    override func mouseDown(with event: NSEvent) {
        guard focusForNavigation() else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        leftMouseDownPoint = point
        lastLeftDragPoint = point
        didDragLeftMouse = false
        // Under pointer lock a click lands mid-motion; keep this tick's look delta.
        if !isPointerLockEngaged { input.resetTransientState() }
        updatePointerPosition(point)
        input.setLeftMouseButtonPressed(true)
        let pointer = pointerPosition(from: point)
        primaryDragIsCaptured = onPrimaryDrag?(PointerDrag(
            position: pointer.position,
            viewportSize: pointer.viewportSize,
            delta: .zero,
            phase: .began
        )) ?? false
    }

    override func mouseUp(with event: NSEvent) {
        guard leftMouseDownPoint != nil else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)
        input.setLeftMouseButtonPressed(false)
        if primaryDragIsCaptured {
            let pointer = pointerPosition(from: point)
            let didHandleEnd = onPrimaryDrag?(PointerDrag(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                delta: .zero,
                phase: .ended
            )) ?? false
            if !didDragLeftMouse && !didHandleEnd {
                input.addPrimaryClick(
                    position: pointer.position,
                    viewportSize: pointer.viewportSize,
                    clickCount: event.clickCount
                )
            }
        } else if !didDragLeftMouse {
            let pointer = pointerPosition(from: point)
            input.addPrimaryClick(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                clickCount: event.clickCount
            )
        }
        leftMouseDownPoint = nil
        lastLeftDragPoint = nil
        didDragLeftMouse = false
        primaryDragIsCaptured = false
    }

    override func rightMouseDown(with event: NSEvent) {
        guard focusForNavigation() else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        rightMouseDownPoint = point
        lastRightDragPoint = point
        didDragRightMouse = false
        if !isPointerLockEngaged { input.resetTransientState() }
        updatePointerPosition(point)
        input.setRightMouseButtonPressed(true)
    }

    override func rightMouseUp(with event: NSEvent) {
        guard rightMouseDownPoint != nil else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)
        input.setRightMouseButtonPressed(false)
        if !didDragRightMouse {
            let pointer = pointerPosition(from: point)
            onSecondaryClick?(PointerClick(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                clickCount: event.clickCount
            ))
        }
        rightMouseDownPoint = nil
        lastRightDragPoint = nil
        didDragRightMouse = false
    }

    override func mouseMoved(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        if isPointerLockEngaged {
            handleLockedPointerMotion(event)
            return
        }
        let point = convert(event.locationInWindow, from: nil)
        handlePointerMove(
            point: point,
            modifierFlags: event.modifierFlags,
            rawMouseDelta: Vector2(Float(event.deltaX), Float(event.deltaY))
        )
    }

    @discardableResult
    func handlePointerMove(
        point: CGPoint,
        modifierFlags: NSEvent.ModifierFlags,
        rawMouseDelta: Vector2? = nil
    ) -> Bool {
        if window == nil || window?.firstResponder === self {
            claimInput()
            updateModifierKeys(with: modifierFlags)
            updatePointerPosition(point)
            if let rawMouseDelta { input.setMouseDelta(rawMouseDelta) }
        }
        let pointer = pointerPosition(from: point)
        let delta = pointerDelta(from: lastPointerMovePoint, to: point)
        lastPointerMovePoint = point
        return onPointerMove?(PointerHover(
            position: pointer.position,
            viewportSize: pointer.viewportSize,
            delta: delta,
            modifiers: modifiers(from: modifierFlags)
        )) ?? false
    }

    override func mouseDragged(with event: NSEvent) {
        guard window?.isKeyWindow == true, leftMouseDownPoint != nil else { return }
        if isPointerLockEngaged {
            handleLockedPointerMotion(event)
            return
        }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)
        if let leftMouseDownPoint, distanceSquared(from: leftMouseDownPoint, to: point) > 16 {
            didDragLeftMouse = true
        }
        let delta = pointerDelta(from: lastLeftDragPoint, to: point)
        lastLeftDragPoint = point
        AtomicInputDiagnostics.log(
            "mouseDragged delta=(\(delta.x), \(delta.y)) eventDelta=(\(Float(event.deltaX)), \(Float(event.deltaY))) point=(\(Float(point.x)), \(Float(point.y))) eventTime=\(event.timestamp)"
        )
        if primaryDragIsCaptured {
            guard didDragLeftMouse else { return }
            let pointer = pointerPosition(from: point)
            _ = onPrimaryDrag?(PointerDrag(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                delta: delta,
                phase: .changed
            ))
        } else {
            input.setMouseDelta(delta)
            onNavigationInput?()
        }
    }

    override func rightMouseDragged(with event: NSEvent) {
        guard window?.isKeyWindow == true, rightMouseDownPoint != nil else { return }
        if isPointerLockEngaged {
            handleLockedPointerMotion(event)
            return
        }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)
        if let rightMouseDownPoint, distanceSquared(from: rightMouseDownPoint, to: point) > 16 {
            didDragRightMouse = true
        }
        let delta = pointerDelta(from: lastRightDragPoint, to: point)
        lastRightDragPoint = point
        AtomicInputDiagnostics.log(
            "rightMouseDragged delta=(\(delta.x), \(delta.y)) eventDelta=(\(Float(event.deltaX)), \(Float(event.deltaY))) eventTime=\(event.timestamp)"
        )
        input.setMouseDelta(delta)
        onNavigationInput?()
    }

    override func scrollWheel(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        guard focusForNavigation() else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)

        // Shift + scroll pans the view in the screen plane (horizontal = strafe, vertical = height) instead
        // of zooming. Precise trackpad deltas already carry true 2D finger motion (AppKit only axis-swaps
        // legacy line-based wheels), so both axes map directly. Consumed here (no zoom).
        if event.modifierFlags.contains(.shift) {
            let pan = Vector2(Float(event.scrollingDeltaX), Float(event.scrollingDeltaY))
            input.addShiftScrollPan(pan)
            if pan.x != 0 || pan.y != 0 { onNavigationInput?() }
            return
        }

        let isTrackpadPan = event.hasPreciseScrollingDeltas
            && !event.modifierFlags.contains(.command)
            && !event.modifierFlags.contains(.control)
            && !event.modifierFlags.contains(.option)

        if isTrackpadPan, let onTrackpadPan {
            let pointer = pointerPosition(from: point)
            let wasHandled = onTrackpadPan(PointerDrag(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                delta: Vector2(Float(-event.scrollingDeltaX), Float(-event.scrollingDeltaY)),
                phase: .changed
            ))
            if wasHandled { return }
        }

        input.addScrollDelta(Float(event.scrollingDeltaY))
        if event.scrollingDeltaY != 0 {
            onNavigationInput?()
        }
    }

    override func magnify(with event: NSEvent) {
        guard window?.isKeyWindow == true, focusForNavigation() else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)

        if let onMagnify {
            let pointer = pointerPosition(from: point)
            let wasHandled = onMagnify(PointerMagnification(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                magnification: Float(event.magnification)
            ))
            if wasHandled { return }
        }

        super.magnify(with: event)
    }

    override func rotate(with event: NSEvent) {
        guard window?.isKeyWindow == true, focusForNavigation() else { return }
        notifyInputEvent()
        updateModifierKeys(with: event)
        let point = convert(event.locationInWindow, from: nil)
        updatePointerPosition(point)

        if let onRotate {
            let pointer = pointerPosition(from: point)
            let wasHandled = onRotate(PointerRotation(
                position: pointer.position,
                viewportSize: pointer.viewportSize,
                rotationDegrees: Float(event.rotation)
            ))
            if wasHandled { return }
        }

        super.rotate(with: event)
    }

    /// Swaps the `Input` scope this view feeds. Called from the representable's `updateNSView`, i.e.
    /// inside a SwiftUI update pass, so the host's `onFocusLost` — which hosts use to reset gesture
    /// state that lives in `@State` — must not run synchronously here (SwiftUI reports "Modifying
    /// state during view update" and the write is undefined). The captured input itself is still
    /// released synchronously; only the host notification is deferred to the next main-queue turn.
    func replaceInput(_ newInput: Input) {
        guard input !== newInput else { return }
        let ownedInput = input.captureOwner === self
        releaseCapturedInput(notifyingHost: false)
        input = newInput
        if window?.firstResponder === self { claimInput() }
        if ownedInput {
            DispatchQueue.main.async { [weak self] in
                self?.onFocusLost?()
            }
        }
    }

    private func focusForNavigation() -> Bool {
        if let window, !window.makeFirstResponder(self) { return false }
        claimInput()
        return true
    }

    private func claimInput() {
        guard input.captureOwner !== self else { return }
        (input.captureOwner as? InputCaptureNSView)?.releaseCapturedInput()
        input.captureOwner = self
    }

    private func releaseCapturedInput(notifyingHost: Bool = true) {
        // Before the scope reset below, so the scope does not route the release back here.
        releasePointerLock(reportingToHost: true)
        let ownsInput = input.captureOwner === self
        if ownsInput {
            input.releaseAllInputs()
            input.captureOwner = nil
        }
        leftMouseDownPoint = nil
        rightMouseDownPoint = nil
        lastPointerMovePoint = nil
        lastLeftDragPoint = nil
        lastRightDragPoint = nil
        didDragLeftMouse = false
        didDragRightMouse = false
        primaryDragIsCaptured = false
        if ownsInput, notifyingHost { onFocusLost?() }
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

    @objc private func focusWasLost(_ notification: Notification) {
        releaseCapturedInput()
    }

    override func viewWillMove(toWindow newWindow: NSWindow?) {
        NotificationCenter.default.removeObserver(self)
        releaseCapturedInput()
        super.viewWillMove(toWindow: newWindow)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard let window else { return }
        window.acceptsMouseMovedEvents = true
        NotificationCenter.default.addObserver(self, selector: #selector(focusWasLost(_:)),
            name: NSWindow.didResignKeyNotification, object: window)
        NotificationCenter.default.addObserver(self, selector: #selector(focusWasLost(_:)),
            name: NSApplication.didResignActiveNotification, object: NSApplication.shared)
        // Preserve initial keyboard navigation without stealing an existing editor/text responder.
        if window.firstResponder == nil || window.firstResponder === window {
            window.makeFirstResponder(self)
        }
    }

    // MARK: - Pointer lock

    /// Applies the host's lock request (see ``InputCaptureView/pointerLock(_:)``). Called on every
    /// SwiftUI update; a missing or `false` request releases a held lock without writing back.
    func updatePointerLockRequest(_ request: Binding<Bool>?) {
        pointerLockRequest = request
        guard request?.wrappedValue == true else {
            awaitsHostPointerUnlock = false
            releasePointerLock(reportingToHost: false)
            return
        }
        guard !isPointerLockEngaged, !awaitsHostPointerUnlock else { return }
        if !engagePointerLock() {
            reportPointerUnlockToHost()
        }
    }

    func inputDidReleasePointerLock() {
        releasePointerLock(reportingToHost: true, updatingInput: false)
    }

    private func engagePointerLock() -> Bool {
        guard let window, pointerLockSystem.canLock(in: window) else { return false }
        guard window.firstResponder === self || window.makeFirstResponder(self) else { return false }
        claimInput()
        let center = CGPoint(x: bounds.midX, y: bounds.midY)
        let cursor = convert(pointerLockSystem.cursorLocation(in: window), from: nil)
        // View coordinates are y-up; mouse event deltas are y-down.
        pendingPointerWarpDelta = Vector2(Float(center.x - cursor.x), Float(cursor.y - center.y))
        pointerLockSystem.lock(warpingTo: window.convertPoint(toScreen: convert(center, to: nil)))
        isPointerLockEngaged = true
        input.setPointerLocked(true)
        // A press still held asked for the lock; its release is not a click at the locked cursor.
        if leftMouseDownPoint != nil { didDragLeftMouse = true }
        if rightMouseDownPoint != nil { didDragRightMouse = true }
        // Motion gathered before the lock is pointer travel, not look input.
        _ = input.getMouseDelta()
        updatePointerPosition(center)
        return true
    }

    private func releasePointerLock(reportingToHost: Bool, updatingInput: Bool = true) {
        guard isPointerLockEngaged else { return }
        isPointerLockEngaged = false
        pendingPointerWarpDelta = .zero
        pointerLockSystem.unlock()
        if updatingInput { input.setPointerLocked(false) }
        if reportingToHost { reportPointerUnlockToHost() }
    }

    /// Writes `false` back to the host's request on the next main-queue turn: this can run inside a
    /// SwiftUI update pass, where a synchronous state write is undefined.
    private func reportPointerUnlockToHost() {
        guard let request = pointerLockRequest else { return }
        awaitsHostPointerUnlock = true
        DispatchQueue.main.async {
            request.wrappedValue = false
        }
    }

    /// Feeds one locked mouse event's raw motion into the scope. The cursor is held in place, so
    /// location-based deltas would read zero.
    func handleLockedPointerMotion(_ event: NSEvent) {
        notifyInputEvent()
        updateModifierKeys(with: event)
        let delta = Vector2(Float(event.deltaX), Float(event.deltaY)) - pendingPointerWarpDelta
        pendingPointerWarpDelta = .zero
        input.setMouseDelta(delta)
        onNavigationInput?()
    }

    private func updatePointerPosition(_ point: CGPoint) {
        let pointer = pointerPosition(from: point)
        input.setMousePosition(pointer.position, viewportSize: pointer.viewportSize)
    }

    private func notifyInputEvent() {
        onInputEvent?()
    }

    private func updateModifierKeys(with event: NSEvent) {
        updateModifierKeys(with: event.modifierFlags)
    }

    private func updateModifierKeys(with flags: NSEvent.ModifierFlags) {
        input.setKeyPressed(KeyCode.shift, pressed: flags.contains(.shift))
        input.setKeyPressed(KeyCode.command, pressed: flags.contains(.command))
        input.setKeyPressed(KeyCode.option, pressed: flags.contains(.option))
        input.setKeyPressed(KeyCode.control, pressed: flags.contains(.control))
    }

    private func modifiers(from flags: NSEvent.ModifierFlags) -> Set<InputModifier> {
        var modifiers = Set<InputModifier>()
        if flags.contains(.shift) {
            modifiers.insert(.shift)
        }
        if flags.contains(.command) {
            modifiers.insert(.command)
        }
        if flags.contains(.option) {
            modifiers.insert(.option)
        }
        if flags.contains(.control) {
            modifiers.insert(.control)
        }
        return modifiers
    }

    // MARK: - External drags

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        updateExternalDrag(sender)
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        updateExternalDrag(sender)
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        externalDrags?.onExit()
    }

    override func draggingEnded(_ sender: NSDraggingInfo) {
        externalDrags?.onExit()
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let externalDrags else { return false }
        return externalDrags.onDrop(externalDragEvent(for: sender))
    }

    private func updateExternalDrag(_ sender: NSDraggingInfo) -> NSDragOperation {
        guard let externalDrags, externalDrags.onUpdate(externalDragEvent(for: sender)) else { return [] }
        // The host previews the drop itself, so the dragging image would only be a second copy.
        // A destination's image changes last while the drag is over it; AppKit restores them after.
        sender.animatesToDestination = false
        sender.enumerateDraggingItems(options: [], for: self, classes: [NSPasteboardItem.self],
                                      searchOptions: [:]) { item, _, _ in
            let frame = NSRect(origin: item.draggingFrame.origin, size: NSSize(width: 1, height: 1))
            item.setDraggingFrame(frame, contents: Self.clearDragImage)
        }
        return Self.operation(allowedBy: sender)
    }

    /// What a drop this view takes does: a copy, or where a held modifier leaves the source no copy (⌘), what it leaves.
    /// AppKit refuses a drop whose operation the source doesn't allow.
    private static func operation(allowedBy sender: NSDraggingInfo) -> NSDragOperation {
        let allowed = sender.draggingSourceOperationMask
        return [.copy, .move, .generic].first { allowed.contains($0) } ?? .copy
    }

    private static let clearDragImage = NSImage(size: NSSize(width: 1, height: 1), flipped: false) { _ in true }

    private func externalDragEvent(for sender: NSDraggingInfo) -> ExternalDragEvent {
        let pointer = pointerPosition(from: convert(sender.draggingLocation, from: nil))
        return ExternalDragEvent(position: pointer.position,
                                 viewportSize: pointer.viewportSize,
                                 pasteboard: sender.draggingPasteboard)
    }

    private func pointerPosition(from point: CGPoint) -> (position: Vector2, viewportSize: Vector2) {
        // NSView bounds and converted event locations are logical points. Do not pass these
        // values into Metal drawable-size math without applying the backing scale.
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

    private func pointerDelta(from previousPoint: CGPoint?, to currentPoint: CGPoint) -> Vector2 {
        guard let previousPoint else { return .zero }

        return Vector2(
            Float(currentPoint.x - previousPoint.x),
            Float(previousPoint.y - currentPoint.y)
        )
    }
}

/// System-cursor operations behind pointer lock, separated so tests can record them without hiding
/// or capturing the real cursor.
@MainActor
protocol PointerLockSystem: AnyObject {
    /// Whether a lock may engage for a view in `window`.
    func canLock(in window: NSWindow) -> Bool
    /// The cursor location in `window`'s base coordinate space.
    func cursorLocation(in window: NSWindow) -> CGPoint
    /// Hides the cursor, warps it to `screenPoint` (AppKit screen space, bottom-left origin) and
    /// detaches it from mouse motion.
    func lock(warpingTo screenPoint: CGPoint)
    /// Reattaches the cursor to mouse motion, returns it to where it was before the lock and shows it.
    func unlock()
}

/// The real cursor: Quartz warp and mouse/cursor association plus `NSCursor` visibility. Each
/// ``lock(warpingTo:)`` is balanced by exactly one ``unlock()``, which keeps `NSCursor`'s hide
/// count balanced.
@MainActor
final class SystemPointerLock: PointerLockSystem {
    private var restoreLocation: CGPoint?

    func canLock(in window: NSWindow) -> Bool {
        NSApplication.shared.isActive && window.isKeyWindow
    }

    func cursorLocation(in window: NSWindow) -> CGPoint {
        window.mouseLocationOutsideOfEventStream
    }

    func lock(warpingTo screenPoint: CGPoint) {
        restoreLocation = NSEvent.mouseLocation
        _ = CGWarpMouseCursorPosition(Self.displayPoint(screenPoint))
        _ = CGAssociateMouseAndMouseCursorPosition(0)
        NSCursor.hide()
    }

    func unlock() {
        _ = CGAssociateMouseAndMouseCursorPosition(1)
        if let restoreLocation {
            _ = CGWarpMouseCursorPosition(Self.displayPoint(restoreLocation))
            // A warp holds back mouse events for a moment; reassociating ends that pause.
            _ = CGAssociateMouseAndMouseCursorPosition(1)
        }
        restoreLocation = nil
        NSCursor.unhide()
    }

    /// AppKit screen space has its origin at the primary display's bottom-left; Quartz display
    /// space at its top-left.
    private static func displayPoint(_ screenPoint: CGPoint) -> CGPoint {
        let primaryHeight = NSScreen.screens.first?.frame.height ?? 0
        return CGPoint(x: screenPoint.x, y: primaryHeight - screenPoint.y)
    }
}
#elseif !os(iOS)
/// Apple TV has neither a pointer nor touches on screen: a host reads its controllers itself.
private struct PlatformInputCaptureView: View {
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
    let externalDrags: Void?
    let pointerLock: Void?

    var body: some View {
        Color.clear
    }
}
#endif
