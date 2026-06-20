//
//  Input.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import CoreGraphics

/// A pointer click at a viewport position, with the viewport's pixel size for picking.
public struct PointerClick: Sendable, Equatable {
    /// Click position in viewport pixels (origin top-left).
    public var position: Vector2
    public var viewportSize: Vector2

    public init(position: Vector2, viewportSize: Vector2) {
        self.position = position
        self.viewportSize = viewportSize
    }
}

/// Pointer hover/move sample over a viewport, without starting a drag gesture.
public struct PointerHover: Sendable, Equatable {
    /// Pointer position in viewport pixels (origin top-left).
    public var position: Vector2
    public var viewportSize: Vector2
    /// Movement since the previous hover/move sample, in viewport pixels.
    public var delta: Vector2
    /// Keyboard modifiers held for this pointer event.
    public var modifiers: Set<InputModifier>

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
    public var position: Vector2
    public var viewportSize: Vector2
    /// Movement since the previous sample, in viewport pixels.
    public var delta: Vector2
    public var phase: PointerDragPhase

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
    public var position: Vector2
    public var viewportSize: Vector2
    public var magnification: Float

    public init(position: Vector2, viewportSize: Vector2, magnification: Float) {
        self.position = position
        self.viewportSize = viewportSize
        self.magnification = magnification
    }
}

/// A two-finger rotation sample (e.g. trackpad), with the incremental ``rotationDegrees``.
public struct PointerRotation: Sendable, Equatable {
    public var position: Vector2
    public var viewportSize: Vector2
    public var rotationDegrees: Float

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

/// The process-wide, main-actor input state: current keys/mouse buttons/position plus transient
/// per-frame deltas (mouse move, scroll, click). Hosts feed events in; per-frame consumers read the
/// transient values via the `get…` accessors, which clear them after reading.
@MainActor
public final class Input {
    /// The shared input instance.
    public static let shared = Input()
    
    private var keysPressed: Set<UInt16> = []
    private var mouseDelta: Vector2 = .zero
    private var scrollDelta: Float = 0
    private var primaryClick: PointerClick?
    public private(set) var mousePosition: Vector2 = .zero
    public private(set) var viewportSize: Vector2 = .zero
    public private(set) var isLeftMouseButtonPressed: Bool = false
    public private(set) var isRightMouseButtonPressed: Bool = false
    
    private init() {}
    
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

    func addScrollDelta(_ delta: Float) {
        scrollDelta += delta
    }

    func addPrimaryClick(position: Vector2, viewportSize: Vector2) {
        primaryClick = PointerClick(position: position, viewportSize: viewportSize)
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
        primaryClick = nil
    }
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
    public static let w: UInt16 = 13
    public static let a: UInt16 = 0
    public static let s: UInt16 = 1
    public static let d: UInt16 = 2
    public static let space: UInt16 = 49
    public static let shift: UInt16 = 56 // Left shift
    public static let command: UInt16 = 55
    public static let option: UInt16 = 58
    public static let control: UInt16 = 59
    public static let escape: UInt16 = 53
    /// Backspace / Delete key (deletes backward). The key above Return on Mac keyboards.
    public static let delete: UInt16 = 51
    /// Forward delete key (⌦ / Fn+Delete).
    public static let forwardDelete: UInt16 = 117
}
