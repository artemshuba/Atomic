import Foundation
import HardcoreCore

/// Abstract camera controller protocol
/// Defines how camera responds to input and updates over time
public protocol CameraController: SceneComponent {
    /// The camera this controller manages
    var camera: Camera { get }
    
    /// Update camera.
    func update(deltaTime: Float, context: SceneContext)
    
    /// Handle mouse movement (for look controls)
    func handleMouseMovement(deltaX: Float, deltaY: Float)
    
    /// Handle keyboard input (for movement controls)
    func handleKeyPress(_ key: KeyCode)
    func handleKeyRelease(_ key: KeyCode)
}

/// Key codes for camera input
public enum KeyCode {
    case w, a, s, d
    case space, shift
    case escape
    case unknown
}
