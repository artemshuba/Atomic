import Foundation

/// Camera represents a viewport into the 3D scene
class Camera {
    // MARK: - Properties
    
    /// Camera position in world space
    var position: Vector3
    
    /// Camera rotation as quaternion
    var rotation: Quaternion
    
    /// Field of view in radians
    var fov: Float
    
    /// Near clipping plane distance
    var nearPlane: Float
    
    /// Far clipping plane distance
    var farPlane: Float
    
    /// Aspect ratio (width / height)
    var aspectRatio: Float
    
    /// Movement speed (units per second)
    var movementSpeed: Float
    
    // MARK: - Initialization
    
    init(position: Vector3 = Vector3(0, 0, 5),
         rotation: Quaternion = Quaternion.identity,
         fov: Float = .pi / 3, // 60 degrees
         nearPlane: Float = 0.1,
         farPlane: Float = 1000.0,
         aspectRatio: Float = 16.0 / 9.0,
         movementSpeed: Float = 35.0) {
        self.position = position
        self.rotation = rotation
        self.fov = fov
        self.nearPlane = nearPlane
        self.farPlane = farPlane
        self.aspectRatio = aspectRatio
        self.movementSpeed = movementSpeed
    }
    
    /// Initialize with Euler angles (convenience)
    init(position: Vector3 = Vector3(0, 0, 5),
         eulerRotation: Vector3 = Vector3.zero,
         fov: Float = .pi / 3,
         nearPlane: Float = 0.1,
         farPlane: Float = 1000.0,
         aspectRatio: Float = 16.0 / 9.0,
         movementSpeed: Float = 35.0) {
        self.position = position
        self.rotation = Quaternion(euler: eulerRotation)
        self.fov = fov
        self.nearPlane = nearPlane
        self.farPlane = farPlane
        self.aspectRatio = aspectRatio
        self.movementSpeed = movementSpeed
    }
    
    // MARK: - Computed Properties
    
    /// View matrix for camera transformation
    var viewMatrix: Matrix4 {
        let target = position + forward
        return Matrix4.lookAt(eye: position, target: target, up: Vector3.up)
    }
    
    /// Projection matrix for perspective projection
    var projectionMatrix: Matrix4 {
        return Matrix4.perspective(fov: fov, aspectRatio: aspectRatio, near: nearPlane, far: farPlane)
    }
    
    /// Combined view-projection matrix
    var viewProjectionMatrix: Matrix4 {
        return projectionMatrix * viewMatrix
    }
    
    // MARK: - Movement Methods
    
    /// Move camera forward relative to its current orientation
    func moveForward(_ distance: Float) {
        position += forward * distance
    }
    
    /// Move camera right relative to its current orientation
    func moveRight(_ distance: Float) {
        position += right * distance
    }
    
    /// Move camera up/down in world space
    func moveUp(_ distance: Float) {
        position += Vector3.up * distance
    }
    
    // MARK: - Smooth Movement System
    
    /// Movement input state for smooth movement
    private var movementInput = Vector3.zero
    
    /// Set movement input for smooth movement (call this every frame)
    func setMovementInput(forward: Float, right: Float, up: Float) {
        movementInput = Vector3(forward, up, right)
    }
    
    /// Update smooth movement (call this every frame)
    func updateMovement(deltaTime: Float) {
        let movement = Vector3(
            movementInput.x * movementSpeed * deltaTime,  // Forward/backward
            movementInput.y * movementSpeed * deltaTime,  // Up/down
            movementInput.z * movementSpeed * deltaTime   // Right/left
        )
        
        // Apply movement relative to camera orientation
        position += forward * movement.x
        position += right * movement.z
        position += Vector3.up * movement.y
    }
    
    // MARK: - Rotation Methods
    
    // Simple pitch and yaw angles for free-flying camera
    private var pitch: Float = 0.0
    private var yaw: Float = 0.0
    
    /// Rotate camera by pitch and yaw (mouse look)
    func rotate(pitch: Float, yaw: Float) {
        // Update pitch and yaw directly
        self.pitch += pitch
        self.yaw += yaw
        
        // Clamp pitch to prevent over-rotation
        self.pitch = max(-Float.pi/2 + 0.1, min(Float.pi/2 - 0.1, self.pitch))
        
        // Create rotation from pitch and yaw
        let pitchQuat = Quaternion(axis: Vector3.right, angle: self.pitch)
        let yawQuat = Quaternion(axis: Vector3.up, angle: self.yaw)
        
        // Combine rotations: pitch first, then yaw (standard FPS order)
        rotation = pitchQuat * yawQuat
        rotation.normalize()
    }
    
    // MARK: - Clear API Methods (like Unity/Unreal)
    
    /// Rotate camera horizontally (left/right) - like Unity's RotateY or Unreal's AddYawInput
    func rotateHorizontal(_ angle: Float) {
        rotate(pitch: 0, yaw: angle)
    }
    
    /// Rotate camera vertically (up/down) - like Unity's RotateX or Unreal's AddPitchInput
    func rotateVertical(_ angle: Float) {
        rotate(pitch: angle, yaw: 0)
    }
    
    /// Handle mouse movement with clear parameter names
    func handleMouseMovement(horizontalDelta: Float, verticalDelta: Float, sensitivity: Float = 0.0005) {
        rotateHorizontal(horizontalDelta * sensitivity)
        rotateVertical(-verticalDelta * sensitivity) // Negative for intuitive mouse movement
    }
    
    /// Set camera to look at a specific point
    func lookAt(target: Vector3) {
        let direction = normalize(target - position)
        rotation = Quaternion(from: Vector3.forward, to: -direction)
    }
    
    /// Get forward direction vector
    var forward: Vector3 {
        return rotation.forward
    }
    
    /// Get right direction vector
    var right: Vector3 {
        return rotation.right
    }
    
    /// Get up direction vector
    var up: Vector3 {
        return rotation.up
    }
}

// MARK: - Legacy Support Extensions

extension Camera {
    /// Get Euler angles for backward compatibility
    var eulerRotation: Vector3 {
        return rotation.eulerAngles
    }
    
    /// Set Euler angles for backward compatibility
    func setEulerRotation(_ euler: Vector3) {
        rotation = Quaternion(euler: euler)
    }
}

