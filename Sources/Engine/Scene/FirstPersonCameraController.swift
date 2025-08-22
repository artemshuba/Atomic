import Foundation
import HardcoreCore

/// First-person camera controller for FPS-style games
/// Provides mouse look and WASD movement controls
class FirstPersonCameraController: CameraController {
    // MARK: - Properties
    
    /// The camera this controller manages
    let camera: Camera
    
    /// Mouse sensitivity for look controls
    var mouseSensitivity: Float = 0.002
    
    /// Movement speed in units per second
    var movementSpeed: Float = 10.0
    
    /// Whether to constrain vertical look (prevent flipping upside down)
    var constrainPitch: Bool = true
    
    /// Maximum pitch angle in radians (when constrainPitch is true)
    var maxPitchAngle: Float = .pi / 2 - 0.1 // Slightly less than 90 degrees
    
    // MARK: - Input State
    
    private var moveForward: Bool = false
    private var moveBackward: Bool = false
    private var moveLeft: Bool = false
    private var moveRight: Bool = false
    private var moveUp: Bool = false
    private var moveDown: Bool = false
    
    // MARK: - Initialization
    
    init(camera: Camera) {
        self.camera = camera
    }
    
    // MARK: - CameraController Protocol
    
    func update(deltaTime: Float, input: InputManager) {
        updateMovement(deltaTime: deltaTime)
    }
    
    func handleMouseMovement(deltaX: Float, deltaY: Float) {
        // Convert mouse delta to rotation
        let yawDelta = -deltaX * mouseSensitivity
        let pitchDelta = -deltaY * mouseSensitivity
        
        // Get current Euler angles
        let currentEuler = camera.rotation.toEulerAngles()
        
        // Apply yaw (horizontal rotation)
        let newYaw = currentEuler.y + yawDelta
        
        // Apply pitch (vertical rotation) with optional constraints
        var newPitch = currentEuler.x + pitchDelta
        if constrainPitch {
            newPitch = max(-maxPitchAngle, min(maxPitchAngle, newPitch))
        }
        
        // Keep roll at zero for FPS camera
        let newRoll: Float = 0
        
        // Update camera rotation
        camera.rotation = Quaternion(euler: Vector3(newPitch, newYaw, newRoll))
    }
    
    func handleKeyPress(_ key: KeyCode) {
        switch key {
        case .w:
            moveForward = true
        case .s:
            moveBackward = true
        case .a:
            moveLeft = true
        case .d:
            moveRight = true
        case .space:
            moveUp = true
        case .shift:
            moveDown = true
        default:
            break
        }
    }
    
    func handleKeyRelease(_ key: KeyCode) {
        switch key {
        case .w:
            moveForward = false
        case .s:
            moveBackward = false
        case .a:
            moveLeft = false
        case .d:
            moveRight = false
        case .space:
            moveUp = false
        case .shift:
            moveDown = false
        default:
            break
        }
    }
    
    // MARK: - Private Methods
    
    private func updateMovement(deltaTime: Float) {
        var movementVector = Vector3.zero
        
        // Calculate movement in local space
        if moveForward {
            movementVector += Vector3.forward
        }
        if moveBackward {
            movementVector -= Vector3.forward
        }
        if moveRight {
            movementVector += Vector3.right
        }
        if moveLeft {
            movementVector -= Vector3.right
        }
        if moveUp {
            movementVector += Vector3.up
        }
        if moveDown {
            movementVector -= Vector3.up
        }
        
        // Normalize movement vector to prevent faster diagonal movement
        if movementVector.length > 0 {
            movementVector = movementVector.normalized
        }
        
        // Transform movement from local to world space
        let worldMovement = camera.rotation * movementVector
        
        // Apply movement to camera position
        camera.position += worldMovement * movementSpeed * deltaTime
    }
}

// MARK: - Convenience Extensions

extension FirstPersonCameraController {
    /// Set movement speed (convenience method)
    func setMovementSpeed(_ speed: Float) {
        self.movementSpeed = speed
    }
    
    /// Set mouse sensitivity (convenience method)
    func setMouseSensitivity(_ sensitivity: Float) {
        self.mouseSensitivity = sensitivity
    }
    
    /// Enable/disable pitch constraints
    func setPitchConstraints(enabled: Bool, maxAngle: Float = .pi / 2 - 0.1) {
        self.constrainPitch = enabled
        self.maxPitchAngle = maxAngle
    }
}
