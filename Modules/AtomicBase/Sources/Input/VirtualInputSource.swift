//
//  VirtualInputSource.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A mouse button, abstracted from platform button numbers.
public enum MouseButton: Sendable, Equatable, Hashable {
    /// Primary (typically left) button.
    case left
    /// Secondary (typically right) button.
    case right
}

/// Programmatic writer for a viewport’s ``Input`` state.
///
/// Mirrors exactly what ``InputCaptureView`` writes from OS events, so host components that poll
/// the same ``Input`` each frame (camera controllers, player controllers) respond identically whether
/// input arrives from a physical device or from this source. It is write-only and grants no
/// capability a device does not have: there is no way to read state through it, only to contribute
/// the same values the capture view contributes.
///
/// This is the supported programmatic input path for headless runs, scripted scenarios, and tests —
/// no OS event synthesis is involved. All writes target the supplied scope on the main actor.
///
/// - Important: Key presses persist until a matching ``keyUp(_:)`` (the held-key set model). Mouse
///   delta, scroll, and clicks are transient per-tick contributions consumed and cleared by the
///   `Input.get…` accessors; contribute them on each tick you want them observed.
@MainActor
public struct VirtualInputSource {
    private let input: Input

    /// Creates a writer for a viewport scope; defaults to the legacy ``Input/shared`` scope.
    public init(input: Input = .shared) { self.input = input }

    /// Presses the key with the given ``KeyCode``. It stays held until ``keyUp(_:)``.
    public func keyDown(_ keyCode: UInt16) {
        input.setKeyPressed(keyCode, pressed: true)
    }

    /// Releases the key with the given ``KeyCode``.
    public func keyUp(_ keyCode: UInt16) {
        input.setKeyPressed(keyCode, pressed: false)
    }

    /// Sets whether a mouse button is currently held.
    public func setMouseButton(_ button: MouseButton, pressed: Bool) {
        switch button {
        case .left:
            input.setLeftMouseButtonPressed(pressed)
        case .right:
            input.setRightMouseButtonPressed(pressed)
        }
    }

    /// Adds to this tick's accumulated mouse movement in viewport points, consumed by
    /// ``Input/getMouseDelta()``. Repeated calls in one tick accumulate.
    public func addMouseDelta(_ delta: Vector2) {
        input.setMouseDelta(delta)
    }

    /// Adds to this tick's accumulated scroll amount, consumed by ``Input/getScrollDelta()``.
    public func addScrollDelta(_ delta: Float) {
        input.addScrollDelta(delta)
    }

    /// Posts a pending primary click, consumed by ``Input/getPrimaryClick()``.
    public func postClick(_ click: PointerClick) {
        input.addPrimaryClick(click)
    }

    /// Sets whether the scope reports relative-mouse mode (``Input/isPointerLocked``), the state a
    /// capture view with an engaged pointer lock reports. It persists until changed or
    /// ``releaseAll()``.
    ///
    /// - Note: Only the scope's reported state changes; the system cursor is neither hidden nor
    ///   captured. Headless runs use it to exercise consumers that look only while locked.
    public func setPointerLocked(_ locked: Bool) {
        input.setPointerLocked(locked)
    }

    /// Releases all held keys and mouse buttons, ends pointer lock and clears every transient value,
    /// returning ``Input`` to a clean baseline. Call on scenario end/abort or to isolate a test.
    public func releaseAll() {
        input.releaseAllInputs()
    }
}
