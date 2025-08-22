import Foundation

/// A 2D vector for UV coordinates, 2D positions, and 2D mathematics.
/// Provides common vector operations like addition, subtraction, scaling, and normalization.
public struct Vector2: Sendable, Codable {
    // MARK: - Properties
    
    /// X component of the vector
    public var x: Float
    
    /// Y component of the vector
    public var y: Float
    
    // MARK: - Constants
    
    /// Zero vector (0, 0)
    public static let zero = Vector2(0, 0)
    
    /// One vector (1, 1)
    public static let one = Vector2(1, 1)
    
    /// Up vector (0, 1)
    public static let up = Vector2(0, 1)
    
    /// Down vector (0, -1)
    public static let down = Vector2(0, -1)
    
    /// Right vector (1, 0)
    public static let right = Vector2(1, 0)
    
    /// Left vector (-1, 0)
    public static let left = Vector2(-1, 0)
    
    // MARK: - Initializers
    
    /// Create a 2D vector with x and y components
    public init(_ x: Float, _ y: Float) {
        self.x = x
        self.y = y
    }
    
    /// Create a zero vector
    public init() {
        self.x = 0
        self.y = 0
    }
    
    /// Create a vector with all components set to the same value
    public init(_ value: Float) {
        self.x = value
        self.y = value
    }
    
    // MARK: - Vector Operations
    
    /// Add two vectors
    public static func + (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x + rhs.x, lhs.y + rhs.y)
    }
    
    /// Subtract two vectors
    public static func - (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x - rhs.x, lhs.y - rhs.y)
    }
    
    /// Multiply vector by scalar
    public static func * (lhs: Vector2, scalar: Float) -> Vector2 {
        Vector2(lhs.x * scalar, lhs.y * scalar)
    }
    
    /// Multiply scalar by vector
    public static func * (scalar: Float, rhs: Vector2) -> Vector2 {
        Vector2(scalar * rhs.x, scalar * rhs.y)
    }
    
    /// Divide vector by scalar
    public static func / (lhs: Vector2, scalar: Float) -> Vector2 {
        Vector2(lhs.x / scalar, lhs.y / scalar)
    }
    
    /// Negate vector
    public static prefix func - (vector: Vector2) -> Vector2 {
        Vector2(-vector.x, -vector.y)
    }
    
    /// Add and assign
    public static func += (lhs: inout Vector2, rhs: Vector2) {
        lhs.x += rhs.x
        lhs.y += rhs.y
    }
    
    /// Subtract and assign
    public static func -= (lhs: inout Vector2, rhs: Vector2) {
        lhs.x -= rhs.x
        lhs.y -= rhs.y
    }
    
    /// Multiply and assign
    public static func *= (lhs: inout Vector2, rhs: Float) {
        lhs.x *= rhs
        lhs.y *= rhs
    }
    
    /// Divide and assign
    public static func /= (lhs: inout Vector2, rhs: Float) {
        lhs.x /= rhs
        lhs.y /= rhs
    }
    
    // MARK: - Utility Functions
    
    /// Length (magnitude) of the vector
    public var length: Float {
        sqrt(x * x + y * y)
    }
    
    /// Squared length of the vector (faster than length)
    public var lengthSquared: Float {
        x * x + y * y
    }
    
    /// Normalized version of this vector
    public var normalized: Vector2 {
        let len = length
        guard len > Float.ulpOfOne else { return Vector2.zero }
            
        return Vector2(x / len, y / len)
    }
    
    /// Normalize this vector in place
    public mutating func normalize() {
        let len = length
        guard len > Float.ulpOfOne else { return }
        
        x /= len
        y /= len
    }
    
    /// Dot product with another vector
    public func dot(_ other: Vector2) -> Float {
        x * other.x + y * other.y
    }
    
    /// Static dot product of two vectors
    public static func dot(_ a: Vector2, _ b: Vector2) -> Float {
        a.x * b.x + a.y * b.y
    }
    
    /// Distance to another vector
    public func distance(to other: Vector2) -> Float {
        (other - self).length
    }
    
    /// Squared distance to another vector (faster)
    public func distanceSquared(to other: Vector2) -> Float {
        (other - self).lengthSquared
    }
    
    /// Linear interpolation between this vector and another
    public func lerp(to other: Vector2, t: Float) -> Vector2 {
        Vector2(
            x + (other.x - x) * t,
            y + (other.y - y) * t
        )
    }
    
    /// Clamp each component between min and max values
    public func clamped(min: Float, max: Float) -> Vector2 {
        Vector2(
            Swift.max(min, Swift.min(max, x)),
            Swift.max(min, Swift.min(max, y))
        )
    }
    
    /// Check if this is a zero vector
    public var isZero: Bool {
        lengthSquared < Float.ulpOfOne
    }
}

// MARK: - Equatable

extension Vector2: Equatable {
    public static func == (lhs: Vector2, rhs: Vector2) -> Bool {
        abs(lhs.x - rhs.x) < Float.ulpOfOne && abs(lhs.y - rhs.y) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Vector2: CustomStringConvertible {
    public var description: String {
        "Vector2(\(x), \(y))"
    }
}

// MARK: - Global Functions

/// Normalize a vector
public func normalize(_ vector: Vector2) -> Vector2 {
    vector.normalized
}

/// Dot product of two vectors
public func dot(_ a: Vector2, _ b: Vector2) -> Float {
    a.dot(b)
}

/// Distance between two vectors
public func distance(_ a: Vector2, _ b: Vector2) -> Float {
    a.distance(to: b)
}

/// Linear interpolation between two vectors
public func lerp(_ a: Vector2, _ b: Vector2, t: Float) -> Vector2 {
    a.lerp(to: b, t: t)
}
