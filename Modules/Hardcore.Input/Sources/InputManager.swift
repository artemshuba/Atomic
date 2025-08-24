import Foundation
import HardcoreCore

/// Manages all input handling (keyboard, mouse) for the engine
public class InputManager: SceneComponent {
    // MARK: - Properties
    
    /// Track which keys are currently pressed
    private var pressedKeys: Set<String> = []
    
    public var onKeyPressed: ((KeyCode) -> Void)?
    public var onKeyReleased: ((KeyCode) -> Void)?
    public var onMouseMoved: ((Float, Float) -> Void)?
    
    // MARK: - Initialization
    
    public init() {
    }
    
    // MARK: - Input Handling
    
    /// Handle key press event
    public func handleKeyPress(_ key: String) {
        pressedKeys.insert(key.lowercased())
        
        // Convert string key to KeyCode and forward to camera controller
        let keyCode = stringToKeyCode(key.lowercased())
        onKeyPressed?(keyCode)
    }
    
    /// Handle key release event
    public func handleKeyRelease(_ key: String) {
        pressedKeys.remove(key.lowercased())
        
        // Convert string key to KeyCode and forward to camera controller
        let keyCode = stringToKeyCode(key.lowercased())
        onKeyReleased?(keyCode)
    }
    
    /// Handle mouse movement
    public func handleMouseMovement(deltaX: Float, deltaY: Float) {
        onMouseMoved?(deltaX, deltaY)
    }
    
    /// Update input (call every frame)
    public func update(deltaTime: Float, context: SceneContext) {

    }
    
    public func setup(withContext context: HardcoreCore.SceneContext) {
        
    }
    
    // MARK: - Private Helper Methods
    
    /// Convert string key to KeyCode enum
    private func stringToKeyCode(_ key: String) -> KeyCode {
        switch key {
        case "w": return .w
        case "a": return .a
        case "s": return .s
        case "d": return .d
        case " ": return .space
        case "shift": return .shift
        case "escape": return .escape
        default: return .unknown
        }
    }
    
    // MARK: - Utility Methods
    
    /// Check if a specific key is currently pressed
    public func isKeyPressed(_ key: String) -> Bool {
        pressedKeys.contains(key.lowercased())
    }
    
    /// Get all currently pressed keys
    public var currentPressedKeys: Set<String> {
        pressedKeys
    }
    
    /// Clear all pressed keys (useful for resetting input state)
    public func clearAllKeys() {
        pressedKeys.removeAll()
    }
}
