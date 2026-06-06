//
//  Input.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import CoreGraphics

@MainActor
public final class Input {
    public static let shared = Input()
    
    private var keysPressed: Set<UInt16> = []
    private var mouseDelta: Vector2 = .zero
    private var scrollDelta: Float = 0
    public private(set) var isLeftMouseButtonPressed: Bool = false
    public private(set) var isRightMouseButtonPressed: Bool = false
    
    private init() {}
    
    public func isKeyPressed(_ keyCode: UInt16) -> Bool {
        return keysPressed.contains(keyCode)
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
    
    func setLeftMouseButtonPressed(_ pressed: Bool) {
        isLeftMouseButtonPressed = pressed
    }

    func setRightMouseButtonPressed(_ pressed: Bool) {
        isRightMouseButtonPressed = pressed
    }

    func addScrollDelta(_ delta: Float) {
        scrollDelta += delta
    }
    
    public func getMouseDelta() -> Vector2 {
        let delta = mouseDelta
        mouseDelta = Vector2(0, 0) // Reset after reading
        return delta
    }

    public func getScrollDelta() -> Float {
        let delta = scrollDelta
        scrollDelta = 0
        return delta
    }
}

// Key codes for convenience (macOS)
public enum KeyCode {
    public static let w: UInt16 = 13
    public static let a: UInt16 = 0
    public static let s: UInt16 = 1
    public static let d: UInt16 = 2
    public static let space: UInt16 = 49
    public static let shift: UInt16 = 56 // Left shift
}
