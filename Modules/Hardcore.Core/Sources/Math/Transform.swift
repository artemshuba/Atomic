import Foundation

/// Represents position, rotation, and scale of an object in 3D space.
/// Provides comprehensive transformation utilities for game objects, cameras, and 3D entities.
public struct Transform: Sendable, Codable {
    // MARK: - Properties
    
    /// Position in world space
    public var position: Vector3
    
    /// Rotation as quaternion
    public var rotation: Quaternion
    
    /// Scale factors
    public var scale: Vector3
    
    // MARK: - Initialization
    
    /// Initialize with default values
    public init(position: Vector3 = Vector3.zero,
         rotation: Quaternion = Quaternion.identity,
         scale: Vector3 = Vector3.one) {
        self.position = position
        self.rotation = rotation
        self.scale = scale
    }
    
    // MARK: - Computed Properties
    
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
    
    /// Get back direction based on rotation
    public var back: Vector3 {
        -forward
    }
    
    /// Get left direction based on rotation
    public var left: Vector3 {
        -right
    }
    
    /// Get down direction based on rotation
    public var down: Vector3 {
        -up
    }
    
    // MARK: - Transformation Methods
    
    /// Transform a point from local space to world space
    public func transformPoint(_ localPoint: Vector3) -> Vector3 {
        matrix.transformPoint(localPoint)
    }
    
    /// Transform a direction from local space to world space
    public func transformDirection(_ localDirection: Vector3) -> Vector3 {
        matrix.transformDirection(localDirection)
    }
    
    /// Transform a point from world space to local space
    public func inverseTransformPoint(_ worldPoint: Vector3) -> Vector3 {
        let localPoint = worldPoint - position
        let inverseRotation = rotation.inverse
        // Divide each component by the corresponding scale component
        let rotated = inverseRotation * localPoint
        return Vector3(
            rotated.x / scale.x,
            rotated.y / scale.y,
            rotated.z / scale.z
        )
    }
    
    /// Transform a direction from world space to local space
    public func inverseTransformDirection(_ worldDirection: Vector3) -> Vector3 {
        let inverseRotation = rotation.inverse
        // Divide each component by the corresponding scale component
        let rotated = inverseRotation * worldDirection
        return Vector3(
            rotated.x / scale.x,
            rotated.y / scale.y,
            rotated.z / scale.z
        )
    }
    
    // MARK: - Rotation Methods
    
    /// Rotate around a specific axis by angle (in radians)
    public mutating func rotate(axis: Vector3, angle: Float) {
        let deltaRotation = Quaternion(axis: axis, angle: angle)
        rotation = deltaRotation * rotation
        rotation.normalize()
    }
    
    /// Rotate by Euler angles (in radians)
    public mutating func rotate(euler: Vector3) {
        let deltaRotation = Quaternion(euler: euler)
        rotation = deltaRotation * rotation
        rotation.normalize()
    }
    
    /// Rotate around world axis (ignores current rotation)
    public mutating func rotateAroundWorldAxis(_ axis: Vector3, angle: Float) {
        let worldRotation = Quaternion(axis: axis, angle: angle)
        rotation = worldRotation * rotation
        rotation.normalize()
    }
    
    /// Look at a target position
    public mutating func lookAt(_ target: Vector3, up: Vector3 = Vector3.up) {
        let forward = normalize(target - position)
        rotation = Quaternion(from: Vector3.forward, to: forward)
    }
    
    /// Look at a target position with roll constraint
    public mutating func lookAt(_ target: Vector3, up: Vector3, roll: Float) {
        let forward = normalize(target - position)
        let right = normalize(cross(forward, up))
        let newUp = normalize(cross(right, forward))
        
        // Create rotation matrix and apply roll
        let lookAtMatrix = Matrix4.lookAt(eye: position, target: target, up: newUp)
        let rollRotation = Matrix4.rotationZ(roll)
        let finalMatrix = lookAtMatrix * rollRotation
        
        rotation = finalMatrix.extractRotation()
    }
    
    // MARK: - Movement Methods
    
    /// Move forward by distance
    public mutating func moveForward(_ distance: Float) {
        position += forward * distance
    }
    
    /// Move right by distance
    public mutating func moveRight(_ distance: Float) {
        position += right * distance
    }
    
    /// Move up by distance
    public mutating func moveUp(_ distance: Float) {
        position += up * distance
    }
    
    /// Move in a specific direction by distance
    public mutating func move(_ direction: Vector3, distance: Float) {
        position += direction.normalized * distance
    }
    
    /// Move towards a target position
    public mutating func moveTowards(_ target: Vector3, maxDistance: Float) {
        let direction = target - position
        let distance = direction.length
        if distance > maxDistance {
            position += direction.normalized * maxDistance
        } else {
            position = target
        }
    }
    
    // MARK: - Utility Methods
    
    /// Get the distance to another transform
    public func distance(to other: Transform) -> Float {
        position.distance(to: other.position)
    }
    
    /// Get the direction to another transform
    public func direction(to other: Transform) -> Vector3 {
        normalize(other.position - position)
    }
    
    /// Check if this transform is looking at another transform (within angle tolerance)
    public func isLookingAt(_ other: Transform, angleTolerance: Float = 0.1) -> Bool {
        let directionToTarget = direction(to: other)
        let angle = forward.angle(to: directionToTarget)
        return abs(angle) < angleTolerance
    }
    
    /// Create a copy of this transform
    public func copy() -> Transform {
        Transform(position: position, rotation: rotation, scale: scale)
    }
    
    /// Reset transform to identity
    public mutating func reset() {
        position = Vector3.zero
        rotation = Quaternion.identity
        scale = Vector3.one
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
    
    /// Initialize from a transformation matrix
    public static func fromMatrix(_ matrix: Matrix4) -> Transform {
        let position = matrix.translation
        let scale = matrix.extractScale()
        let rotation = matrix.extractRotation()
        return Transform(position: position, rotation: rotation, scale: scale)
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

// MARK: - Operators

extension Transform {
    /// Combine two transforms (multiply their matrices)
    public static func * (lhs: Transform, rhs: Transform) -> Transform {
        let combinedMatrix = lhs.matrix * rhs.matrix
        return Transform.fromMatrix(combinedMatrix)
    }
    
    /// Transform a point by this transform
    public static func * (lhs: Transform, rhs: Vector3) -> Vector3 {
        lhs.transformPoint(rhs)
    }
}

// MARK: - Equatable

extension Transform: Equatable {
    public static func == (lhs: Transform, rhs: Transform) -> Bool {
        lhs.position == rhs.position &&
        lhs.rotation == rhs.rotation &&
        lhs.scale == rhs.scale
    }
}

// MARK: - CustomStringConvertible

extension Transform: CustomStringConvertible {
    public var description: String {
        "Transform(position: \(position), rotation: \(rotation), scale: \(scale))"
    }
}
