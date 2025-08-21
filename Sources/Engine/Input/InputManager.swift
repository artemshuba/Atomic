import Foundation

/// Manages all input handling (keyboard, mouse) for the engine
class InputManager {
    // MARK: - Properties
    
    /// Reference to the camera for movement updates
    private weak var camera: Camera?
    
    /// Track which keys are currently pressed
    private var pressedKeys: Set<String> = []
    
    // MARK: - Initialization
    
    init(camera: Camera) {
        self.camera = camera
    }
    
    // MARK: - Input Handling
    
    /// Handle key press event
    func handleKeyPress(_ key: String) {
        pressedKeys.insert(key.lowercased())
    }
    
    /// Handle key release event
    func handleKeyRelease(_ key: String) {
        pressedKeys.remove(key.lowercased())
    }
    
    /// Handle mouse movement
    func handleMouseMovement(deltaX: Float, deltaY: Float) {
        camera?.handleMouseMovement(horizontalDelta: deltaX, verticalDelta: deltaY)
    }
    
    /// Update movement input based on currently pressed keys (call every frame)
    func updateMovementInput() {
        guard let camera = camera else { return }
        
        var forward: Float = 0
        var right: Float = 0
        var up: Float = 0
        
        // Check which keys are pressed and set movement direction
        if pressedKeys.contains("w") { forward += 1 }
        if pressedKeys.contains("s") { forward -= 1 }
        if pressedKeys.contains("a") { right -= 1 }
        if pressedKeys.contains("d") { right += 1 }
        if pressedKeys.contains("q") { up += 1 }
        if pressedKeys.contains("e") { up -= 1 }
        if pressedKeys.contains("r") { up += 1 }
        if pressedKeys.contains("f") { up -= 1 }
        
        // Set movement input for smooth movement
        camera.setMovementInput(forward: forward, right: right, up: up)
    }
    
    // MARK: - Utility Methods
    
    /// Check if a specific key is currently pressed
    func isKeyPressed(_ key: String) -> Bool {
        return pressedKeys.contains(key.lowercased())
    }
    
    /// Get all currently pressed keys
    var currentPressedKeys: Set<String> {
        return pressedKeys
    }
    
    /// Clear all pressed keys (useful for resetting input state)
    func clearAllKeys() {
        pressedKeys.removeAll()
    }
}
