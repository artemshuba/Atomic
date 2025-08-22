import Foundation

/// Represents position, rotation, and scale of an object in 3D space.
public struct Transform {
    /// Position in world space
    public var position: Vector3
    
    /// Rotation as quaternion
    public var rotation: Quaternion
    
    /// Scale factors
    public var scale: Vector3
    
    /// Initialize with default values
    public init(position: Vector3 = Vector3.zero,
         rotation: Quaternion = Quaternion.identity,
         scale: Vector3 = Vector3.one) {
        self.position = position
        self.rotation = rotation
        self.scale = scale
    }
    
    /// Compute the transformation matrix
    public var matrix: Matrix4 {
        let translationMatrix = Matrix4.translation(position)
        let rotationMatrix = rotation.matrix
        let scaleMatrix = Matrix4.scale(scale)
        
        return translationMatrix * rotationMatrix * scaleMatrix
    }
    
    /// Compute the normal matrix (for transforming normals)
    public var normalMatrix: Matrix3 {
        matrix.upperLeft3x3
    }
    
    /// Get forward direction based on rotation
    public var forward: Vector3 {
        rotation.forward
    }
    
    /// Get right direction based on rotation
    public var right: Vector3 {
        rotation.right
    }
    
    /// Get up direction based on rotation
    public var up: Vector3 {
        rotation.up
    }
    
    /// Transform a point from local space to world space
    public func transformPoint(_ localPoint: Vector3) -> Vector3 {
        matrix.transformPoint(localPoint)
    }
    
    /// Transform a direction from local space to world space
    public func transformDirection(_ localDirection: Vector3) -> Vector3 {
        matrix.transformDirection(localDirection)
    }
    
    /// Rotate around a specific axis by angle (in radians)
    public mutating func rotate(axis: Vector3, angle: Float) {
        let deltaRotation = Quaternion(axis: axis, angle: angle)
        rotation = deltaRotation * rotation
    }
    
    /// Rotate by Euler angles (in radians)
    public mutating func rotate(euler: Vector3) {
        let deltaRotation = Quaternion(euler: euler)
        rotation = deltaRotation * rotation
    }
    
    /// Look at a target position
    public mutating func lookAt(_ target: Vector3, up: Vector3 = Vector3.up) {
        let forward = normalize(target - position)
        rotation = Quaternion(from: Vector3.forward, to: forward)
    }
}

// MARK: - Convenience Initializers

extension Transform {
    /// Initialize with Euler angles for rotation (convenience)
    public static func withEulerRotation(position: Vector3 = Vector3.zero,
                                  eulerRotation: Vector3 = Vector3.zero,
                                  scale: Vector3 = Vector3.one) -> Transform {
        Transform(
            position: position,
            rotation: Quaternion(euler: eulerRotation),
            scale: scale
        )
    }
}

// MARK: - Legacy Support Extensions

extension Transform {
    /// Get Euler angles for backward compatibility
    public var eulerRotation: Vector3 {
        rotation.eulerAngles
    }
    
    /// Set Euler angles for backward compatibility
    public mutating func setEulerRotation(_ euler: Vector3) {
        rotation = Quaternion(euler: euler)
    }
}
