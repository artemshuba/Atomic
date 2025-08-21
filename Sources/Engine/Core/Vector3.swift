import Foundation

/// A beautiful, Swifty 3D vector type that is completely API-independent
struct Vector3 {
    // MARK: - Internal Storage
    var x: Float
    var y: Float
    var z: Float
    
    // MARK: - Initialization
    
    /// Create a zero vector
    init() {
        self.x = 0
        self.y = 0
        self.z = 0
    }
    
    /// Create a vector with x, y, z components
    init(_ x: Float, _ y: Float, _ z: Float) {
        self.x = x
        self.y = y
        self.z = z
    }
    
    /// Create a vector with all components set to the same value
    init(_ value: Float) {
        self.x = value
        self.y = value
        self.z = value
    }
    
    /// Create from SIMD3<Float> (for compatibility with Vertex)
    init(_ simd: SIMD3<Float>) {
        self.x = simd.x
        self.y = simd.y
        self.z = simd.z
    }
    

    
    // MARK: - Components (now stored directly)
    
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
        return sqrt(x * x + y * y + z * z)
    }
    
    /// Squared length of the vector (faster than length)
    var lengthSquared: Float {
        return x * x + y * y + z * z
    }
    
    /// Normalized version of this vector
    var normalized: Vector3 {
        let len = length
        if len > 0 {
            return Vector3(x / len, y / len, z / len)
        }
        return Vector3.zero
    }
    
    /// Check if this is a zero vector
    var isZero: Bool {
        return lengthSquared < Float.ulpOfOne
    }
    
    // MARK: - Methods
    
    /// Normalize this vector in place
    mutating func normalize() {
        let len = length
        if len > 0 {
            x /= len
            y /= len
            z /= len
        }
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
        return x * other.x + y * other.y + z * other.z
    }
    
    /// Cross product with another vector
    func cross(_ other: Vector3) -> Vector3 {
        return Vector3(
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x
        )
    }
    
    /// Linear interpolation between this vector and another
    func lerp(to other: Vector3, t: Float) -> Vector3 {
        return Vector3(
            x + (other.x - x) * t,
            y + (other.y - y) * t,
            z + (other.z - z) * t
        )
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
        return Vector3(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z)
    }
    
    /// Subtract two vectors
    static func - (lhs: Vector3, rhs: Vector3) -> Vector3 {
        return Vector3(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z)
    }
    
    /// Multiply vector by scalar
    static func * (lhs: Vector3, rhs: Float) -> Vector3 {
        return Vector3(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs)
    }
    
    /// Multiply scalar by vector
    static func * (lhs: Float, rhs: Vector3) -> Vector3 {
        return Vector3(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z)
    }
    
    /// Divide vector by scalar
    static func / (lhs: Vector3, rhs: Float) -> Vector3 {
        return Vector3(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs)
    }
    
    /// Negate vector
    static prefix func - (vector: Vector3) -> Vector3 {
        return Vector3(-vector.x, -vector.y, -vector.z)
    }
    
    /// Add and assign
    static func += (lhs: inout Vector3, rhs: Vector3) {
        lhs.x += rhs.x
        lhs.y += rhs.y
        lhs.z += rhs.z
    }
    
    /// Subtract and assign
    static func -= (lhs: inout Vector3, rhs: Vector3) {
        lhs.x -= rhs.x
        lhs.y -= rhs.y
        lhs.z -= rhs.z
    }
    
    /// Multiply and assign
    static func *= (lhs: inout Vector3, rhs: Float) {
        lhs.x *= rhs
        lhs.y *= rhs
        lhs.z *= rhs
    }
    
    /// Divide and assign
    static func /= (lhs: inout Vector3, rhs: Float) {
        lhs.x /= rhs
        lhs.y /= rhs
        lhs.z /= rhs
    }
}

// MARK: - Equatable

extension Vector3: Equatable {
    static func == (lhs: Vector3, rhs: Vector3) -> Bool {
        return abs(lhs.x - rhs.x) < Float.ulpOfOne &&
               abs(lhs.y - rhs.y) < Float.ulpOfOne &&
               abs(lhs.z - rhs.z) < Float.ulpOfOne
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




