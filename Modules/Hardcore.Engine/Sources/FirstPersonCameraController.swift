import Foundation
import HardcoreCore
import HardcoreRender
import HardcoreInput

/// First-person camera controller for FPS-style games
/// Provides mouse look and WASD movement controls
public class FirstPersonCameraController: CameraController {
    private var inputManager: InputManager?
    
    // MARK: - Properties
    
    /// The camera this controller manages
    public let camera: Camera
    
    /// Mouse sensitivity for look controls
    var mouseSensitivity: Float = 0.002
    
    /// Movement speed in units per second
    var movementSpeed: Float = 120.0
    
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
    
    public init(camera: Camera) {
        self.camera = camera
    }
    
    public func setup(withContext context: SceneContext) {
        self.inputManager = context.component(ofType: InputManager.self)
        
        // TODO: make it event based, so that multiple components could subscribe to this
        self.inputManager?.onKeyPressed = { [weak self] key in
            self?.handleKeyPress(key)
        }
        
        self.inputManager?.onKeyReleased = { [weak self] key in
            self?.handleKeyRelease(key)
        }
        
        self.inputManager?.onMouseMoved = { [weak self] deltaX, deltaY in
            self?.handleMouseMovement(deltaX: deltaX, deltaY: deltaY)
        }
    }
    
    // MARK: - CameraController Protocol
    
    public func update(deltaTime: Float, context: SceneContext) {
        updateMovement(deltaTime: deltaTime)
    }
    
    public func handleMouseMovement(deltaX: Float, deltaY: Float) {
        // Ignore very small movements to prevent jitter
        let minDelta: Float = 0.001
        if abs(deltaX) < minDelta && abs(deltaY) < minDelta {
            return
        }
        
        // Store original rotation for validation
        let originalRotation = camera.rotation
        
        // Convert mouse delta to rotation
        let yawDelta = -deltaX * mouseSensitivity
        let pitchDelta = -deltaY * mouseSensitivity
        
        // Clamp deltas to prevent extreme rotations in a single frame
        let maxDeltaPerFrame: Float = 0.5 // Maximum 0.5 radians per frame
        let clampedYawDelta = max(-maxDeltaPerFrame, min(maxDeltaPerFrame, yawDelta))
        let clampedPitchDelta = max(-maxDeltaPerFrame, min(maxDeltaPerFrame, pitchDelta))
        
        // Create rotation quaternions for the deltas
        let yawRotation = Quaternion(axis: Vector3.up, angle: clampedYawDelta)
        
        // Apply yaw rotation first (around world up axis)
        camera.rotation = yawRotation * camera.rotation
        
        // Apply pitch rotation (around local right axis)
        // We need to rotate around the camera's current right vector
        let rightAxis = camera.rotation * Vector3.right
        let pitchRotationLocal = Quaternion(axis: rightAxis, angle: clampedPitchDelta)
        
        // Apply pitch rotation
        camera.rotation = pitchRotationLocal * camera.rotation
        
        // Ensure the quaternion stays normalized
        camera.rotation.normalize()
        
        // Validate quaternion to prevent NaN or invalid values
        if camera.rotation.x.isNaN || camera.rotation.y.isNaN || 
           camera.rotation.z.isNaN || camera.rotation.w.isNaN ||
           camera.rotation.length < 0.9 || camera.rotation.length > 1.1 {
            // Reset to original rotation if quaternion becomes invalid
            camera.rotation = originalRotation
            return
        }
        
        // Apply pitch constraints using quaternion-based approach (no Euler angles!)
        if constrainPitch {
            // Get the current forward vector
            let currentForward = camera.rotation.forward
            
            // Calculate the angle between current forward and horizontal plane
            let horizontalForward = Vector3(currentForward.x, 0, currentForward.z).normalized
            let pitchAngle = acos(currentForward.dot(horizontalForward))
            
            // Determine if we're looking up or down
            let isLookingUp = currentForward.y > 0
            let actualPitch = isLookingUp ? pitchAngle : -pitchAngle
            
            // Check if we need to clamp
            if abs(actualPitch) > maxPitchAngle {
                // Calculate the maximum allowed Y component
                let maxY = sin(maxPitchAngle) * (isLookingUp ? 1 : -1)
                
                // Create a new forward vector with clamped Y
                let clampedForward = Vector3(
                    currentForward.x,
                    maxY,
                    currentForward.z
                ).normalized
                
                // Create rotation from current forward to clamped forward
                let correctionRotation = Quaternion(from: currentForward, to: clampedForward)
                camera.rotation = correctionRotation * camera.rotation
                camera.rotation.normalize()
            }
        }
        
        // Final validation - ensure the quaternion is still valid
        if camera.rotation.x.isNaN || camera.rotation.y.isNaN || 
           camera.rotation.z.isNaN || camera.rotation.w.isNaN ||
           camera.rotation.length < 0.9 || camera.rotation.length > 1.1 {
            // If final result is invalid, revert to original
            camera.rotation = originalRotation
            return
        }
    }
    
    public func handleKeyPress(_ key: KeyCode) {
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
    
    public func handleKeyRelease(_ key: KeyCode) {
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
