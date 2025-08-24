import Foundation
import HardcoreRender
import HardcoreCore

/// Manages all input handling (keyboard, mouse) for the engine
class InputManager: SceneComponent {
    let id = UUID()
    
    // MARK: - Properties
    
    /// Reference to the current camera controller
//    private var cameraController: CameraController?
    
    /// Track which keys are currently pressed
    private var pressedKeys: Set<String> = []
    
    var onKeyPressed: ((KeyCode) -> Void)?
    var onKeyReleased: ((KeyCode) -> Void)?
    
    // MARK: - Initialization
    
    init(/*cameraController: CameraController? = nil*/) {
//        self.cameraController = cameraController
    }
    
    /// Set the active camera controller
    func setCameraController(_ controller: CameraController) {
//        self.cameraController = controller
    }
    
    // MARK: - Input Handling
    
    /// Handle key press event
    func handleKeyPress(_ key: String) {
        pressedKeys.insert(key.lowercased())
        
        // Convert string key to KeyCode and forward to camera controller
        let keyCode = stringToKeyCode(key.lowercased())
//        cameraController?.handleKeyPress(keyCode)
        onKeyPressed?(keyCode)
    }
    
    /// Handle key release event
    func handleKeyRelease(_ key: String) {
        pressedKeys.remove(key.lowercased())
        
        // Convert string key to KeyCode and forward to camera controller
        let keyCode = stringToKeyCode(key.lowercased())
//        cameraController?.handleKeyRelease(keyCode)
        onKeyReleased?(keyCode)
    }
    
    /// Handle mouse movement
    func handleMouseMovement(deltaX: Float, deltaY: Float) {
//        cameraController?.handleMouseMovement(deltaX: deltaX, deltaY: deltaY)
    }
    
    /// Update input (call every frame)
    func update(deltaTime: Float, context: SceneContext) {
//        cameraController?.update(deltaTime: deltaTime, context: context)
    }
    
    func setup(withContext context: HardcoreCore.SceneContext) {
        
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
    func isKeyPressed(_ key: String) -> Bool {
        pressedKeys.contains(key.lowercased())
    }
    
    /// Get all currently pressed keys
    var currentPressedKeys: Set<String> {
        pressedKeys
    }
    
    /// Clear all pressed keys (useful for resetting input state)
    func clearAllKeys() {
        pressedKeys.removeAll()
    }
}
