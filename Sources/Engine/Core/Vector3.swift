import Foundation
import simd

/// A beautiful, Swifty 3D vector type that wraps SIMD for performance
struct Vector3 {
    // MARK: - Internal Storage
    internal var simd: SIMD3<Float>
    
    // MARK: - Initialization
    
    /// Create a zero vector
    init() {
        self.simd = SIMD3<Float>(0, 0, 0)
    }
    
    /// Create a vector with x, y, z components
    init(_ x: Float, _ y: Float, _ z: Float) {
        self.simd = SIMD3<Float>(x, y, z)
    }
    
    /// Create a vector with all components set to the same value
    init(_ value: Float) {
        self.simd = SIMD3<Float>(value, value, value)
    }
    
    /// Create from SIMD3<Float> (internal use)
    internal init(_ simd: SIMD3<Float>) {
        self.simd = simd
    }
    
    // MARK: - Components
    
    /// X component
    var x: Float {
        get { simd.x }
        set { simd.x = newValue }
    }
    
    /// Y component
    var y: Float {
        get { simd.y }
        set { simd.y = newValue }
    }
    
    /// Z component
    var z: Float {
        get { simd.z }
        set { simd.z = newValue }
    }
    
    // MARK: - Common Vectors
    
    /// Zero vector (0, 0, 0)
    static let zero = Vector3(0, 0, 0)
    
    /// One vector (1, 1, 1)
    static let one = Vector3(1, 1, 1)
    
    /// Forward vector (0, 0, -1) - negative Z is forward in our coordinate system
    static let forward = Vector3(0, 0, -1)
    
    /// Back vector (0, 0, 1)
    static let back = Vector3(0, 0, 1)
    
    /// Up vector (0, 1, 0)
    static let up = Vector3(0, 1, 0)
    
    /// Down vector (0, -1, 0)
    static let down = Vector3(0, -1, 0)
    
    /// Right vector (1, 0, 0)
    static let right = Vector3(1, 0, 0)
    
    /// Left vector (-1, 0, 0)
    static let left = Vector3(-1, 0, 0)
    
    // MARK: - Properties
    
    /// Length (magnitude) of the vector
    var length: Float {
        return simd_length(simd)
    }
    
    /// Squared length of the vector (faster than length)
    var lengthSquared: Float {
        return simd_length_squared(simd)
    }
    
    /// Normalized version of this vector
    var normalized: Vector3 {
        return Vector3(simd_normalize(simd))
    }
    
    /// Check if this is a zero vector
    var isZero: Bool {
        return lengthSquared < Float.ulpOfOne
    }
    
    // MARK: - Methods
    
    /// Normalize this vector in place
    mutating func normalize() {
        self.simd = simd_normalize(simd)
    }
    
    /// Distance to another vector
    func distance(to other: Vector3) -> Float {
        return (self - other).length
    }
    
    /// Squared distance to another vector (faster)
    func distanceSquared(to other: Vector3) -> Float {
        return (self - other).lengthSquared
    }
    
    /// Dot product with another vector
    func dot(_ other: Vector3) -> Float {
        return simd_dot(simd, other.simd)
    }
    
    /// Cross product with another vector
    func cross(_ other: Vector3) -> Vector3 {
        return Vector3(simd_cross(simd, other.simd))
    }
    
    /// Linear interpolation between this vector and another
    func lerp(to other: Vector3, t: Float) -> Vector3 {
        return Vector3(simd_mix(simd, other.simd, SIMD3<Float>(t, t, t)))
    }
    
    /// Clamp each component between min and max values
    func clamped(min: Float, max: Float) -> Vector3 {
        return Vector3(
            Swift.max(min, Swift.min(max, x)),
            Swift.max(min, Swift.min(max, y)),
            Swift.max(min, Swift.min(max, z))
        )
    }
}

// MARK: - Operators

extension Vector3 {
    /// Add two vectors
    static func + (lhs: Vector3, rhs: Vector3) -> Vector3 {
        return Vector3(lhs.simd + rhs.simd)
    }
    
    /// Subtract two vectors
    static func - (lhs: Vector3, rhs: Vector3) -> Vector3 {
        return Vector3(lhs.simd - rhs.simd)
    }
    
    /// Multiply vector by scalar
    static func * (lhs: Vector3, rhs: Float) -> Vector3 {
        return Vector3(lhs.simd * rhs)
    }
    
    /// Multiply scalar by vector
    static func * (lhs: Float, rhs: Vector3) -> Vector3 {
        return Vector3(lhs * rhs.simd)
    }
    
    /// Divide vector by scalar
    static func / (lhs: Vector3, rhs: Float) -> Vector3 {
        return Vector3(lhs.simd / rhs)
    }
    
    /// Negate vector
    static prefix func - (vector: Vector3) -> Vector3 {
        return Vector3(-vector.simd)
    }
    
    /// Add and assign
    static func += (lhs: inout Vector3, rhs: Vector3) {
        lhs.simd += rhs.simd
    }
    
    /// Subtract and assign
    static func -= (lhs: inout Vector3, rhs: Vector3) {
        lhs.simd -= rhs.simd
    }
    
    /// Multiply and assign
    static func *= (lhs: inout Vector3, rhs: Float) {
        lhs.simd *= rhs
    }
    
    /// Divide and assign
    static func /= (lhs: inout Vector3, rhs: Float) {
        lhs.simd /= rhs
    }
}

// MARK: - Equatable

extension Vector3: Equatable {
    static func == (lhs: Vector3, rhs: Vector3) -> Bool {
        return simd_equal(lhs.simd, rhs.simd)
    }
}

// MARK: - CustomStringConvertible

extension Vector3: CustomStringConvertible {
    var description: String {
        return "Vector3(\(x), \(y), \(z))"
    }
}

// MARK: - Codable

extension Vector3: Codable {
    enum CodingKeys: String, CodingKey {
        case x, y, z
    }
    
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let x = try container.decode(Float.self, forKey: .x)
        let y = try container.decode(Float.self, forKey: .y)
        let z = try container.decode(Float.self, forKey: .z)
        self.init(x, y, z)
    }
    
    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(x, forKey: .x)
        try container.encode(y, forKey: .y)
        try container.encode(z, forKey: .z)
    }
}

// MARK: - Metal/SIMD Compatibility

extension Vector3 {
    /// Convert to SIMD3<Float> for Metal compatibility
    var toSIMD: SIMD3<Float> {
        return simd
    }
}

// MARK: - Global Functions

/// Normalize a vector
func normalize(_ vector: Vector3) -> Vector3 {
    return vector.normalized
}

/// Dot product of two vectors
func dot(_ a: Vector3, _ b: Vector3) -> Float {
    return a.dot(b)
}

/// Cross product of two vectors
func cross(_ a: Vector3, _ b: Vector3) -> Vector3 {
    return a.cross(b)
}

/// Distance between two vectors
func distance(_ a: Vector3, _ b: Vector3) -> Float {
    return a.distance(to: b)
}

/// Linear interpolation between two vectors
func lerp(_ a: Vector3, _ b: Vector3, t: Float) -> Vector3 {
    return a.lerp(to: b, t: t)
}
