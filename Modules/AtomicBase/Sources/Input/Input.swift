//
//  Input.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import CoreGraphics

/// A pointer click in viewport point coordinates, with the viewport's point size for picking.
public struct PointerClick: Sendable, Equatable {
    /// Click position in viewport points (origin top-left).
    public var position: Vector2
    /// Viewport size in points at the moment of the click.
    public var viewportSize: Vector2
    /// Consecutive click count reported by the host platform for this pointer event.
    public var clickCount: Int

    /// Creates a pointer click sample.
    public init(position: Vector2, viewportSize: Vector2, clickCount: Int = 1) {
        self.position = position
        self.viewportSize = viewportSize
        self.clickCount = clickCount
    }
}

/// Pointer hover/move sample over a viewport, without starting a drag gesture.
public struct PointerHover: Sendable, Equatable {
    /// Pointer position in viewport points (origin top-left).
    public var position: Vector2
    /// Viewport size in points at the moment of the hover sample.
    public var viewportSize: Vector2
    /// Movement since the previous hover/move sample, in viewport points.
    public var delta: Vector2
    /// Keyboard modifiers held for this pointer event.
    public var modifiers: Set<InputModifier>

    /// Creates a pointer hover/move sample.
    public init(
        position: Vector2,
        viewportSize: Vector2,
        delta: Vector2 = .zero,
        modifiers: Set<InputModifier> = []
    ) {
        self.position = position
        self.viewportSize = viewportSize
        self.delta = delta
        self.modifiers = modifiers
    }
}

/// The lifecycle phase of a pointer drag gesture.
public enum PointerDragPhase: Sendable, Equatable {
    case began
    case changed
    case ended
}

/// A pointer drag sample: current position, per-event movement ``delta``, and gesture ``phase``.
public struct PointerDrag: Sendable, Equatable {
    /// Pointer position in viewport points (origin top-left).
    public var position: Vector2
    /// Viewport size in points at this drag sample.
    public var viewportSize: Vector2
    /// Movement since the previous sample, in viewport points.
    public var delta: Vector2
    /// Gesture lifecycle phase for this drag sample.
    public var phase: PointerDragPhase

    /// Creates a pointer drag sample.
    public init(
        position: Vector2,
        viewportSize: Vector2,
        delta: Vector2,
        phase: PointerDragPhase
    ) {
        self.position = position
        self.viewportSize = viewportSize
        self.delta = delta
        self.phase = phase
    }
}

/// A pinch-to-zoom sample (e.g. trackpad), with the incremental ``magnification``.
public struct PointerMagnification: Sendable, Equatable {
    /// Gesture centroid in viewport points.
    public var position: Vector2
    /// Viewport size in points at this gesture sample.
    public var viewportSize: Vector2
    /// Incremental magnification delta for this sample.
    public var magnification: Float

    /// Creates a magnification gesture sample.
    public init(position: Vector2, viewportSize: Vector2, magnification: Float) {
        self.position = position
        self.viewportSize = viewportSize
        self.magnification = magnification
    }
}

/// A two-finger rotation sample (e.g. trackpad), with the incremental ``rotationDegrees``.
public struct PointerRotation: Sendable, Equatable {
    /// Gesture centroid in viewport points.
    public var position: Vector2
    /// Viewport size in points at this gesture sample.
    public var viewportSize: Vector2
    /// Incremental rotation delta in degrees for this sample.
    public var rotationDegrees: Float

    /// Creates a rotation gesture sample.
    public init(position: Vector2, viewportSize: Vector2, rotationDegrees: Float) {
        self.position = position
        self.viewportSize = viewportSize
        self.rotationDegrees = rotationDegrees
    }
}

/// A keyboard modifier key, abstracted from raw key codes.
public enum InputModifier: Sendable, Equatable, Hashable {
    case shift
    case command
    case option
    case control
}

/// Main-actor input state for one viewport: current keys/mouse buttons/position plus transient
/// per-frame deltas (mouse move, scroll, click). Hosts feed events in; per-frame consumers read the
/// transient values via the `get…` accessors, which clear them after reading.
@MainActor
public final class Input {
    /// Legacy single-viewport default. Independent viewports must use separate ``Input`` instances.
    public static let shared = Input()
    
    private var keysPressed: Set<UInt16> = []
    private var mouseDelta: Vector2 = .zero
    private var scrollDelta: Float = 0
    private var shiftScrollPan: Vector2 = .zero
    private var primaryClick: PointerClick?
    /// Last known pointer position in viewport points.
    public private(set) var mousePosition: Vector2 = .zero
    /// Last known viewport size in points.
    public private(set) var viewportSize: Vector2 = .zero
    /// Whether the primary mouse button is currently held.
    public private(set) var isLeftMouseButtonPressed: Bool = false
    /// Whether the secondary mouse button is currently held.
    public private(set) var isRightMouseButtonPressed: Bool = false
    /// Whether this scope is in relative-mouse (pointer-lock) mode: the system cursor is hidden and
    /// held in place, and every mouse movement reaches ``getMouseDelta()`` as raw motion, with or
    /// without a button held.
    ///
    /// Written by an ``InputCaptureView`` whose `pointerLock(_:)` request is engaged, or by
    /// ``VirtualInputSource/setPointerLocked(_:)`` in headless runs. Off by default. Consumers such as
    /// first-person look read it to apply mouse motion only while the pointer is captured.
    /// ``mousePosition`` stays frozen while the lock is held.
    public private(set) var isPointerLocked: Bool = false

    /// Creates an independent viewport scope. Reuse it for the capture view and its consumers.
    public init() {}

    // A weak owner prevents an inactive capture from clearing a newer capture using the same scope.
    weak var captureOwner: AnyObject?
    private(set) var releaseGeneration: UInt64 = 0

    /// Whether the key with the given ``KeyCode`` is currently held.
    public func isKeyPressed(_ keyCode: UInt16) -> Bool {
        return keysPressed.contains(keyCode)
    }

    /// Whether the given modifier key is currently held.
    public func isModifierPressed(_ modifier: InputModifier) -> Bool {
        switch modifier {
        case .shift:
            return isKeyPressed(KeyCode.shift)
        case .command:
            return isKeyPressed(KeyCode.command)
        case .option:
            return isKeyPressed(KeyCode.option)
        case .control:
            return isKeyPressed(KeyCode.control)
        }
    }
    
    func setKeyPressed(_ keyCode: UInt16, pressed: Bool) {
        if pressed {
            keysPressed.insert(keyCode)
        } else {
            keysPressed.remove(keyCode)
        }
    }
    
    func setMouseDelta(_ delta: Vector2) {
        mouseDelta = mouseDelta + delta
    }

    func setMousePosition(_ position: Vector2, viewportSize: Vector2) {
        mousePosition = position
        self.viewportSize = viewportSize
    }
    
    func setLeftMouseButtonPressed(_ pressed: Bool) {
        isLeftMouseButtonPressed = pressed
    }

    func setRightMouseButtonPressed(_ pressed: Bool) {
        isRightMouseButtonPressed = pressed
    }

    func setPointerLocked(_ locked: Bool) {
        isPointerLocked = locked
    }

    func addScrollDelta(_ delta: Float) {
        scrollDelta += delta
    }

    /// Accumulates a Shift + two-finger scroll amount (x = horizontal, y = vertical) consumed by the camera
    /// controller as a screen-plane pan (strafe + height), kept separate from ``scrollDelta`` (zoom/dolly).
    func addShiftScrollPan(_ delta: Vector2) {
        shiftScrollPan = shiftScrollPan + delta
    }

    func addPrimaryClick(position: Vector2, viewportSize: Vector2, clickCount: Int = 1) {
        primaryClick = PointerClick(position: position, viewportSize: viewportSize, clickCount: clickCount)
    }

    func addPrimaryClick(_ click: PointerClick) {
        primaryClick = click
    }
    
    /// Returns the accumulated mouse movement since the last call and clears it. Call once per frame.
    public func getMouseDelta() -> Vector2 {
        let delta = mouseDelta
        mouseDelta = Vector2(0, 0) // Reset after reading
        return delta
    }

    /// Returns the accumulated scroll amount since the last call and clears it. Call once per frame.
    public func getScrollDelta() -> Float {
        let delta = scrollDelta
        scrollDelta = 0
        return delta
    }

    /// Returns the accumulated Shift+scroll pan (x = horizontal, y = vertical) since the last call, cleared.
    public func getShiftScrollPan() -> Vector2 {
        let delta = shiftScrollPan
        shiftScrollPan = .zero
        return delta
    }

    /// Returns the pending primary click, if any, and clears it.
    public func getPrimaryClick() -> PointerClick? {
        let click = primaryClick
        primaryClick = nil
        return click
    }

    /// Clears all transient per-frame state (mouse delta, scroll, pending click).
    public func resetTransientState() {
        mouseDelta = .zero
        scrollDelta = 0
        shiftScrollPan = .zero
        primaryClick = nil
    }

    /// Releases everything: held keys, both mouse buttons, pointer lock, and all transient per-frame
    /// values. Returns this input to a clean baseline — used when a programmatic driver ends or
    /// aborts (see ``VirtualInputSource/releaseAll()``) and to isolate input state between tests.
    /// A pointer lock held by a capture view is handed back to the system cursor as well.
    /// Does not change ``mousePosition``/``viewportSize``, which are last-known-location, not input.
    func releaseAllInputs() {
        if isPointerLocked {
            isPointerLocked = false
            (captureOwner as? PointerLockHolder)?.inputDidReleasePointerLock()
        }
        releaseGeneration &+= 1
        keysPressed.removeAll(keepingCapacity: true)
        isLeftMouseButtonPressed = false
        isRightMouseButtonPressed = false
        resetTransientState()
    }
}

/// A capture surface that holds the system pointer lock for an ``Input`` scope. When the scope is
/// reset (``Input/releaseAllInputs()``), it releases the system cursor without touching the scope
/// again.
@MainActor
protocol PointerLockHolder: AnyObject {
    func inputDidReleasePointerLock()
}

enum AtomicInputDiagnostics {
    static let isEnabled: Bool = {
        ProcessInfo.processInfo.environment["ATOMIC_CAMERA_DEBUG"] == "1"
    }()

    static func log(_ message: @autoclosure () -> String) {
        guard isEnabled else { return }

        let timestamp = String(format: "%.6f", Date().timeIntervalSince1970)
        let line = "[AtomicCameraDebug \(timestamp)] \(message())\n"
        if let data = line.data(using: .utf8) {
            FileHandle.standardError.write(data)
        }
    }
}

/// Convenience constants for common macOS hardware key codes (as reported by AppKit `keyCode`).
public enum KeyCode {
    /// W key.
    public static let w: UInt16 = 13
    /// A key.
    public static let a: UInt16 = 0
    /// S key.
    public static let s: UInt16 = 1
    /// D key.
    public static let d: UInt16 = 2
    /// Q key.
    public static let q: UInt16 = 12
    /// E key.
    public static let e: UInt16 = 14
    /// F key.
    public static let f: UInt16 = 3
    /// C key.
    public static let c: UInt16 = 8
    /// V key.
    public static let v: UInt16 = 9
    /// R key.
    public static let r: UInt16 = 15
    /// M key.
    public static let m: UInt16 = 46
    /// Space key.
    public static let space: UInt16 = 49
    /// Left Shift key.
    public static let shift: UInt16 = 56 // Left shift
    /// Command key.
    public static let command: UInt16 = 55
    /// Option key.
    public static let option: UInt16 = 58
    /// Control key.
    public static let control: UInt16 = 59
    /// Escape key.
    public static let escape: UInt16 = 53
    /// Backspace / Delete key (deletes backward). The key above Return on Mac keyboards.
    public static let delete: UInt16 = 51
    /// Forward delete key (⌦ / Fn+Delete).
    public static let forwardDelete: UInt16 = 117
    /// Left arrow key.
    public static let leftArrow: UInt16 = 123
    /// Right arrow key.
    public static let rightArrow: UInt16 = 124
    /// Down arrow key.
    public static let downArrow: UInt16 = 125
    /// Up arrow key.
    public static let upArrow: UInt16 = 126

    /// The key code for a symbolic key name (case-insensitive), or `nil` if unrecognized. Used to
    /// resolve keys named in scenario scripts (`"w"`, `"space"`, `"shift"`) into platform key codes.
    public static func named(_ name: String) -> UInt16? {
        switch name.lowercased() {
        case "w": return w
        case "a": return a
        case "s": return s
        case "d": return d
        case "q": return q
        case "e": return e
        case "f": return f
        case "c": return c
        case "v": return v
        case "r": return r
        case "m": return m
        case "space": return space
        case "shift": return shift
        case "command": return command
        case "option": return option
        case "control": return control
        case "escape": return escape
        case "delete": return delete
        case "forwarddelete": return forwardDelete
        case "leftarrow": return leftArrow
        case "rightarrow": return rightArrow
        case "downarrow": return downArrow
        case "uparrow": return upArrow
        default: return nil
        }
    }
}
