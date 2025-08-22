import Foundation

/// A 4D vector for colors (RGBA), homogeneous coordinates, and 4D mathematics.
/// Provides common vector operations and color-specific utilities for game development.
public struct Vector4: Sendable, Codable {
    // MARK: - Properties
    
    /// X component of the vector (Red for colors)
    public var x: Float
    
    /// Y component of the vector (Green for colors)
    public var y: Float
    
    /// Z component of the vector (Blue for colors)
    public var z: Float
    
    /// W component of the vector (Alpha for colors)
    public var w: Float
    
    // MARK: - Initializers
    
    /// Create a 4D vector with x, y, z, w components
    public init(_ x: Float, _ y: Float, _ z: Float, _ w: Float) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }
    
    /// Create a zero vector
    public init() {
        self.x = 0
        self.y = 0
        self.z = 0
        self.w = 0
    }
    
    /// Create a vector with all components set to the same value
    public init(_ value: Float) {
        self.x = value
        self.y = value
        self.z = value
        self.w = value
    }
    
    /// Convenience initializer for colors (RGBA)
    public init(r: Float, g: Float, b: Float, a: Float = 1.0) {
        self.x = r
        self.y = g
        self.z = b
        self.w = a
    }
    
    // MARK: - Constants
    
    /// Zero vector (0, 0, 0, 0)
    public static let zero = Vector4(0, 0, 0, 0)
    
    /// One vector (1, 1, 1, 1)
    public static let one = Vector4(1, 1, 1, 1)
    
    /// White color (1, 1, 1, 1)
    public static let white = Vector4(1, 1, 1, 1)
    
    /// Black color (0, 0, 0, 1)
    public static let black = Vector4(0, 0, 0, 1)
    
    /// Red color (1, 0, 0, 1)
    public static let red = Vector4(1, 0, 0, 1)
    
    /// Green color (0, 1, 0, 1)
    public static let green = Vector4(0, 1, 0, 1)
    
    /// Blue color (0, 0, 1, 1)
    public static let blue = Vector4(0, 0, 1, 1)
    
    /// Yellow color (1, 1, 0, 1)
    public static let yellow = Vector4(1, 1, 0, 1)
    
    /// Cyan color (0, 1, 1, 1)
    public static let cyan = Vector4(0, 1, 1, 1)
    
    /// Magenta color (1, 0, 1, 1)
    public static let magenta = Vector4(1, 0, 1, 1)
    
    /// Transparent (0, 0, 0, 0)
    public static let transparent = Vector4(0, 0, 0, 0)

    // MARK: - Vector Operations
    
    /// Add two vectors
    public static func + (lhs: Vector4, rhs: Vector4) -> Vector4 {
        Vector4(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w)
    }
    
    /// Subtract two vectors
    public static func - (lhs: Vector4, rhs: Vector4) -> Vector4 {
        Vector4(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w)
    }
    
    /// Multiply vector by scalar
    public static func * (lhs: Vector4, scalar: Float) -> Vector4 {
        Vector4(lhs.x * scalar, lhs.y * scalar, lhs.z * scalar, lhs.w * scalar)
    }
    
    /// Multiply scalar by vector
    public static func * (scalar: Float, rhs: Vector4) -> Vector4 {
        Vector4(scalar * rhs.x, scalar * rhs.y, scalar * rhs.z, scalar * rhs.w)
    }
    
    /// Divide vector by scalar
    public static func / (lhs: Vector4, scalar: Float) -> Vector4 {
        Vector4(lhs.x / scalar, lhs.y / scalar, lhs.z / scalar, lhs.w / scalar)
    }
    
    /// Negate vector
    public static prefix func - (vector: Vector4) -> Vector4 {
        Vector4(-vector.x, -vector.y, -vector.z, -vector.w)
    }
    
    /// Add and assign
    public static func += (lhs: inout Vector4, rhs: Vector4) {
        lhs.x += rhs.x
        lhs.y += rhs.y
        lhs.z += rhs.z
        lhs.w += rhs.w
    }
    
    /// Subtract and assign
    public static func -= (lhs: inout Vector4, rhs: Vector4) {
        lhs.x -= rhs.x
        lhs.y -= rhs.y
        lhs.z -= rhs.z
        lhs.w -= rhs.w
    }
    
    /// Multiply and assign
    public static func *= (lhs: inout Vector4, rhs: Float) {
        lhs.x *= rhs
        lhs.y *= rhs
        lhs.z *= rhs
        lhs.w *= rhs
    }
    
    /// Divide and assign
    public static func /= (lhs: inout Vector4, rhs: Float) {
        lhs.x /= rhs
        lhs.y /= rhs
        lhs.z /= rhs
        lhs.w /= rhs
    }
    
    // MARK: - Utility Functions
    
    /// Length (magnitude) of the vector
    public var length: Float {
        sqrt(x * x + y * y + z * z + w * w)
    }
    
    /// Squared length of the vector (faster than length)
    public var lengthSquared: Float {
        x * x + y * y + z * z + w * w
    }
    
    /// Normalized version of this vector
    public var normalized: Vector4 {
        let len = length
        guard len > Float.ulpOfOne else { return Vector4.zero }
        
        return Vector4(x / len, y / len, z / len, w / len)
    }
    
    /// Normalize this vector in place
    public mutating func normalize() {
        let len = length
        guard len > Float.ulpOfOne else { return }
        
        x /= len
        y /= len
        z /= len
        w /= len
    }
    
    /// Dot product with another vector
    public func dot(_ other: Vector4) -> Float {
        x * other.x + y * other.y + z * other.z + w * other.w
    }
    
    /// Static dot product of two vectors
    public static func dot(_ a: Vector4, _ b: Vector4) -> Float {
        a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    }
    
    /// Linear interpolation between this vector and another
    public func lerp(to other: Vector4, t: Float) -> Vector4 {
        Vector4(
            x + (other.x - x) * t,
            y + (other.y - y) * t,
            z + (other.z - z) * t,
            w + (other.w - w) * t
        )
    }
    
    /// Clamp each component between min and max values
    public func clamped(min: Float, max: Float) -> Vector4 {
        Vector4(
            Swift.max(min, Swift.min(max, x)),
            Swift.max(min, Swift.min(max, y)),
            Swift.max(min, Swift.min(max, z)),
            Swift.max(min, Swift.min(max, w))
        )
    }
    
    /// Check if this is a zero vector
    public var isZero: Bool {
        lengthSquared < Float.ulpOfOne
    }
    
    // MARK: - Color-Specific Properties
    
    /// Red component (alias for x)
    public var r: Float {
        get { x }
        set { x = newValue }
    }
    
    /// Green component (alias for y)
    public var g: Float {
        get { y }
        set { y = newValue }
    }
    
    /// Blue component (alias for z)
    public var b: Float {
        get { z }
        set { z = newValue }
    }
    
    /// Alpha component (alias for w)
    public var a: Float {
        get { w }
        set { w = newValue }
    }
    
    // MARK: - Vector3 Conversion
    
    /// Extract the XYZ components as a Vector3
    public var xyz: Vector3 {
        Vector3(x, y, z)
    }
    
    /// Create from Vector3 with optional w component
    public init(_ vector3: Vector3, w: Float = 1.0) {
        self.x = vector3.x
        self.y = vector3.y
        self.z = vector3.z
        self.w = w
    }
    
    // MARK: - Homogeneous Coordinate Utilities
    
    /// Convert from homogeneous coordinates to 3D (divide by w)
    public var homogeneous3D: Vector3 {
        guard abs(w) > Float.ulpOfOne else { return Vector3.zero }
        return Vector3(x / w, y / w, z / w)
    }
    
    /// Create homogeneous coordinates from 3D point
    public static func homogeneous(from point: Vector3) -> Vector4 {
        Vector4(point.x, point.y, point.z, 1.0)
    }
    
    /// Create homogeneous coordinates from 3D direction
    public static func homogeneousDirection(from direction: Vector3) -> Vector4 {
        Vector4(direction.x, direction.y, direction.z, 0.0)
    }
}

// MARK: - Equatable

extension Vector4: Equatable {
    public static func == (lhs: Vector4, rhs: Vector4) -> Bool {
        abs(lhs.x - rhs.x) < Float.ulpOfOne &&
        abs(lhs.y - rhs.y) < Float.ulpOfOne &&
        abs(lhs.z - rhs.z) < Float.ulpOfOne &&
        abs(lhs.w - rhs.w) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Vector4: CustomStringConvertible {
    public var description: String {
        "Vector4(\(x), \(y), \(z), \(w))"
    }
}

// MARK: - Global Functions

/// Normalize a vector
public func normalize(_ vector: Vector4) -> Vector4 {
    vector.normalized
}

/// Dot product of two vectors
public func dot(_ a: Vector4, _ b: Vector4) -> Float {
    a.dot(b)
}

/// Linear interpolation between two vectors
public func lerp(_ a: Vector4, _ b: Vector4, t: Float) -> Vector4 {
    a.lerp(to: b, t: t)
}
