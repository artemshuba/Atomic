import Foundation
import simd

/// Camera represents a viewport into the 3D scene
class Camera {
    // MARK: - Properties
    
    /// Camera position in world space
    var position: SIMD3<Float>
    
    /// Camera rotation in radians (pitch, yaw, roll)
    var rotation: SIMD3<Float>
    
    /// Field of view in radians
    var fov: Float
    
    /// Near clipping plane distance
    var nearPlane: Float
    
    /// Far clipping plane distance
    var farPlane: Float
    
    /// Aspect ratio (width / height)
    var aspectRatio: Float
    
    // MARK: - Initialization
    
    init(position: SIMD3<Float> = SIMD3<Float>(0, 0, 5),
         rotation: SIMD3<Float> = SIMD3<Float>(0, 0, 0),
         fov: Float = .pi / 3, // 60 degrees
         nearPlane: Float = 0.1,
         farPlane: Float = 1000.0,
         aspectRatio: Float = 16.0 / 9.0) {
        self.position = position
        self.rotation = rotation
        self.fov = fov
        self.nearPlane = nearPlane
        self.farPlane = farPlane
        self.aspectRatio = aspectRatio
    }
    
    // MARK: - Computed Properties
    
    /// View matrix for camera transformation
    var viewMatrix: float4x4 {
        let translation = float4x4(translation: -position)
        let rotationX = float4x4(rotationX: -rotation.x)
        let rotationY = float4x4(rotationY: -rotation.y)
        let rotationZ = float4x4(rotationZ: -rotation.z)
        
        return translation * rotationY * rotationX * rotationZ
    }
    
    /// Projection matrix for perspective projection
    var projectionMatrix: float4x4 {
        return float4x4.perspective(fovY: fov, aspect: aspectRatio, near: nearPlane, far: farPlane)
    }
    
    /// Combined view-projection matrix
    var viewProjectionMatrix: float4x4 {
        return projectionMatrix * viewMatrix
    }
    
    // MARK: - Movement Methods
    
    /// Move camera forward relative to its current orientation
    func moveForward(_ distance: Float) {
        let direction = SIMD3<Float>(
            -sin(rotation.y),
            0,
            -cos(rotation.y)
        )
        position += direction * distance
    }
    
    /// Move camera right relative to its current orientation
    func moveRight(_ distance: Float) {
        let direction = SIMD3<Float>(
            cos(rotation.y),
            0,
            -sin(rotation.y)
        )
        position += direction * distance
    }
    
    /// Move camera up/down in world space
    func moveUp(_ distance: Float) {
        position.y += distance
    }
    
    // MARK: - Rotation Methods
    
    /// Rotate camera by pitch and yaw (mouse look)
    func rotate(pitch: Float, yaw: Float) {
        rotation.x += pitch
        rotation.y += yaw
        
        // Clamp pitch to prevent gimbal lock
        rotation.x = max(-.pi/2 + 0.01, min(.pi/2 - 0.01, rotation.x))
        
        // Keep yaw in reasonable range
        if rotation.y > .pi * 2 {
            rotation.y -= .pi * 2
        } else if rotation.y < 0 {
            rotation.y += .pi * 2
        }
    }
    
    /// Set camera to look at a specific point
    func lookAt(target: SIMD3<Float>) {
        let direction = normalize(target - position)
        
        // Calculate rotation from direction vector
        rotation.y = atan2(direction.x, direction.z)
        rotation.x = asin(-direction.y)
        rotation.z = 0
    }
    
    /// Get forward direction vector
    var forward: SIMD3<Float> {
        return SIMD3<Float>(
            -sin(rotation.y) * cos(rotation.x),
            sin(rotation.x),
            -cos(rotation.y) * cos(rotation.x)
        )
    }
    
    /// Get right direction vector
    var right: SIMD3<Float> {
        return SIMD3<Float>(
            cos(rotation.y),
            0,
            -sin(rotation.y)
        )
    }
    
    /// Get up direction vector
    var up: SIMD3<Float> {
        return cross(right, forward)
    }
}

// MARK: - Matrix Extensions

extension float4x4 {
    /// Create translation matrix
    init(translation: SIMD3<Float>) {
        self = matrix_identity_float4x4
        self.columns.3.x = translation.x
        self.columns.3.y = translation.y
        self.columns.3.z = translation.z
    }
    
    /// Create rotation matrix around X axis
    init(rotationX angle: Float) {
        let c = cos(angle)
        let s = sin(angle)
        
        self = matrix_identity_float4x4
        self.columns.1.y = c
        self.columns.1.z = s
        self.columns.2.y = -s
        self.columns.2.z = c
    }
    
    /// Create rotation matrix around Y axis
    init(rotationY angle: Float) {
        let c = cos(angle)
        let s = sin(angle)
        
        self = matrix_identity_float4x4
        self.columns.0.x = c
        self.columns.0.z = -s
        self.columns.2.x = s
        self.columns.2.z = c
    }
    
    /// Create rotation matrix around Z axis
    init(rotationZ angle: Float) {
        let c = cos(angle)
        let s = sin(angle)
        
        self = matrix_identity_float4x4
        self.columns.0.x = c
        self.columns.0.y = s
        self.columns.1.x = -s
        self.columns.1.y = c
    }
}
