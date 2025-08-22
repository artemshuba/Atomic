import Foundation

/// Provides comprehensive 3D vector mathematics including common operations,
/// transformations, and utility functions for game development and 3D graphics.
public struct Vector3: Sendable {
    // MARK: - Properties
    
    /// X component of the vector
    public var x: Float
    
    /// Y component of the vector
    public var y: Float
    
    /// Z component of the vector
    public var z: Float
    
    // MARK: - Initialization
    
    /// Create a zero vector
    public init() {
        self.x = 0
        self.y = 0
        self.z = 0
    }
    
    /// Create a vector with x, y, z components
    public init(_ x: Float, _ y: Float, _ z: Float) {
        self.x = x
        self.y = y
        self.z = z
    }
    
    /// Create a vector with all components set to the same value
    public init(_ value: Float) {
        self.x = value
        self.y = value
        self.z = value
    }

    // MARK: - Common Vectors
    
    /// Zero vector (0, 0, 0)
    public static let zero = Vector3(0, 0, 0)
    
    /// One vector (1, 1, 1)
    public static let one = Vector3(1, 1, 1)
    
    /// Forward vector (0, 0, -1) - negative Z is forward in our coordinate system
    public static let forward = Vector3(0, 0, -1)
    
    /// Back vector (0, 0, 1)
    public static let back = Vector3(0, 0, 1)
    
    /// Up vector (0, 1, 0)
    public static let up = Vector3(0, 1, 0)
    
    /// Down vector (0, -1, 0)
    public static let down = Vector3(0, -1, 0)
    
    /// Right vector (1, 0, 0)
    public static let right = Vector3(1, 0, 0)
    
    /// Left vector (-1, 0, 0)
    public static let left = Vector3(-1, 0, 0)
    
    // MARK: - Properties
    
    /// Length (magnitude) of the vector
    public var length: Float {
        sqrt(x * x + y * y + z * z)
    }
    
    /// Squared length of the vector (faster than length)
    public var lengthSquared: Float {
        x * x + y * y + z * z
    }
    
    /// Normalized version of this vector
    public var normalized: Vector3 {
        let len = length
        guard len > Float.ulpOfOne else { return Vector3.zero }
            
        return Vector3(x / len, y / len, z / len)
    }
    
    /// Check if this is a zero vector
    public var isZero: Bool {
        lengthSquared < Float.ulpOfOne
    }
    
    // MARK: - Methods
    
    /// Normalize this vector in place
    public mutating func normalize() {
        let len = length
        guard len > Float.ulpOfOne else { return }
        
        x /= len
        y /= len
        z /= len
    }
    
    /// Distance to another vector
    public func distance(to other: Vector3) -> Float {
        (self - other).length
    }
    
    /// Squared distance to another vector (faster)
    public func distanceSquared(to other: Vector3) -> Float {
        (self - other).lengthSquared
    }
    
    /// Dot product with another vector
    public func dot(_ other: Vector3) -> Float {
        x * other.x + y * other.y + z * other.z
    }
    
    /// Cross product with another vector
    public func cross(_ other: Vector3) -> Vector3 {
        Vector3(
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x
        )
    }
    
    /// Linear interpolation between this vector and another
    public func lerp(to other: Vector3, t: Float) -> Vector3 {
        Vector3(
            x + (other.x - x) * t,
            y + (other.y - y) * t,
            z + (other.z - z) * t
        )
    }
    
    /// Clamp each component between min and max values
    public func clamped(min: Float, max: Float) -> Vector3 {
        Vector3(
            Swift.max(min, Swift.min(max, x)),
            Swift.max(min, Swift.min(max, y)),
            Swift.max(min, Swift.min(max, z))
        )
    }
    
    /// Reflect this vector around a normal vector
    public func reflected(around normal: Vector3) -> Vector3 {
        let normalizedNormal = normal.normalized
        let dotProduct = self.dot(normalizedNormal)
        return self - 2 * dotProduct * normalizedNormal
    }
    
    /// Project this vector onto another vector
    public func projected(onto other: Vector3) -> Vector3 {
        let normalizedOther = other.normalized
        let dotProduct = self.dot(normalizedOther)
        return dotProduct * normalizedOther
    }
    
    /// Get the angle between this vector and another (in radians)
    public func angle(to other: Vector3) -> Float {
        let dotProduct = self.dot(other)
        let magnitudes = self.length * other.length
        guard magnitudes > Float.ulpOfOne else { return 0 }
        
        let clampedDot = max(-1.0, min(1.0, dotProduct / magnitudes))
        return acos(clampedDot)
    }
}

// MARK: - Operators

extension Vector3 {
    /// Add two vectors
    public static func + (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z)
    }
    
    /// Subtract two vectors
    public static func - (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z)
    }
    
    /// Multiply vector by scalar
    public static func * (lhs: Vector3, rhs: Float) -> Vector3 {
        Vector3(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs)
    }
    
    /// Multiply scalar by vector
    public static func * (lhs: Float, rhs: Vector3) -> Vector3 {
        Vector3(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z)
    }
    
    /// Divide vector by scalar
    public static func / (lhs: Vector3, rhs: Float) -> Vector3 {
        Vector3(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs)
    }
    
    /// Negate vector
    public static prefix func - (vector: Vector3) -> Vector3 {
        Vector3(-vector.x, -vector.y, -vector.z)
    }
    
    /// Add and assign
    public static func += (lhs: inout Vector3, rhs: Vector3) {
        lhs.x += rhs.x
        lhs.y += rhs.y
        lhs.z += rhs.z
    }
    
    /// Subtract and assign
    public static func -= (lhs: inout Vector3, rhs: Vector3) {
        lhs.x -= rhs.x
        lhs.y -= rhs.y
        lhs.z -= rhs.z
    }
    
    /// Multiply and assign
    public static func *= (lhs: inout Vector3, rhs: Float) {
        lhs.x *= rhs
        lhs.y *= rhs
        lhs.z *= rhs
    }
    
    /// Divide and assign
    public static func /= (lhs: inout Vector3, rhs: Float) {
        lhs.x /= rhs
        lhs.y /= rhs
        lhs.z /= rhs
    }
}

// MARK: - Equatable

extension Vector3: Equatable {
    public static func == (lhs: Vector3, rhs: Vector3) -> Bool {
        abs(lhs.x - rhs.x) < Float.ulpOfOne &&
        abs(lhs.y - rhs.y) < Float.ulpOfOne &&
        abs(lhs.z - rhs.z) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Vector3: CustomStringConvertible {
    public var description: String {
        "Vector3(\(x), \(y), \(z))"
    }
}

// MARK: - Codable

extension Vector3: Codable {
    enum CodingKeys: String, CodingKey {
        case x, y, z
    }
    
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let x = try container.decode(Float.self, forKey: .x)
        let y = try container.decode(Float.self, forKey: .y)
        let z = try container.decode(Float.self, forKey: .z)
        self.init(x, y, z)
    }
    
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(x, forKey: .x)
        try container.encode(y, forKey: .y)
        try container.encode(z, forKey: .z)
    }
}

// MARK: - Global Functions

/// Normalize a vector
public func normalize(_ vector: Vector3) -> Vector3 {
    vector.normalized
}

/// Dot product of two vectors
public func dot(_ a: Vector3, _ b: Vector3) -> Float {
    a.dot(b)
}

/// Cross product of two vectors
public func cross(_ a: Vector3, _ b: Vector3) -> Vector3 {
    a.cross(b)
}

/// Distance between two vectors
public func distance(_ a: Vector3, _ b: Vector3) -> Float {
    a.distance(to: b)
}

/// Linear interpolation between two vectors
public func lerp(_ a: Vector3, _ b: Vector3, t: Float) -> Vector3 {
    a.lerp(to: b, t: t)
}

/// Reflect a vector around a normal
public func reflect(_ vector: Vector3, around normal: Vector3) -> Vector3 {
    vector.reflected(around: normal)
}

/// Project a vector onto another vector
public func project(_ vector: Vector3, onto other: Vector3) -> Vector3 {
    vector.projected(onto: other)
}

/// Get the angle between two vectors (in radians)
public func angle(_ a: Vector3, _ b: Vector3) -> Float {
    a.angle(to: b)
}
