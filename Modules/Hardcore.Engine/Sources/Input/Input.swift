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
    public var mouseDelta: Vector2 = .zero
    public var isLeftMouseButtonPressed: Bool = false
    
    private init() {}
    
    public func isKeyPressed(_ keyCode: UInt16) -> Bool {
        return keysPressed.contains(keyCode)
    }
    
    public func setKeyPressed(_ keyCode: UInt16, pressed: Bool) {
        if pressed {
            keysPressed.insert(keyCode)
        } else {
            keysPressed.remove(keyCode)
        }
    }
    
    public func setMouseDelta(_ delta: Vector2) {
        mouseDelta = delta
    }
    
    public func setLeftMouseButtonPressed(_ pressed: Bool) {
        isLeftMouseButtonPressed = pressed
    }
    
    public func getMouseDelta() -> Vector2 {
        let delta = mouseDelta
        mouseDelta = Vector2(0, 0) // Reset after reading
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
