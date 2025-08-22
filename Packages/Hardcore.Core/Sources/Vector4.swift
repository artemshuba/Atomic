import Foundation

/// 4D vector for colors (RGBA) and homogeneous coordinates
public struct Vector4: Sendable {
    public var x: Float
    public var y: Float
    public var z: Float
    public var w: Float
    
    // MARK: - Initializers
    
    public init(_ x: Float, _ y: Float, _ z: Float, _ w: Float) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }
    
    public init() {
        self.x = 0
        self.y = 0
        self.z = 0
        self.w = 0
    }
    
    // Convenience initializers for colors
    public init(r: Float, g: Float, b: Float, a: Float = 1.0) {
        self.x = r
        self.y = g
        self.z = b
        self.w = a
    }
    
    // MARK: - Constants
    
    public static let zero = Vector4(0, 0, 0, 0)
    public static let one = Vector4(1, 1, 1, 1)
    public static let white = Vector4(1, 1, 1, 1)
    public static let black = Vector4(0, 0, 0, 1)
    public static let red = Vector4(1, 0, 0, 1)
    public static let green = Vector4(0, 1, 0, 1)
    public static let blue = Vector4(0, 0, 1, 1)

    // MARK: - Vector Operations
    
    public static func + (lhs: Vector4, rhs: Vector4) -> Vector4 {
        Vector4(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w)
    }
    
    public static func - (lhs: Vector4, rhs: Vector4) -> Vector4 {
        Vector4(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w)
    }
    
    public static func * (lhs: Vector4, scalar: Float) -> Vector4 {
        Vector4(lhs.x * scalar, lhs.y * scalar, lhs.z * scalar, lhs.w * scalar)
    }
    
    public static func * (scalar: Float, rhs: Vector4) -> Vector4 {
        Vector4(scalar * rhs.x, scalar * rhs.y, scalar * rhs.z, scalar * rhs.w)
    }
    
    public static func / (lhs: Vector4, scalar: Float) -> Vector4 {
        Vector4(lhs.x / scalar, lhs.y / scalar, lhs.z / scalar, lhs.w / scalar)
    }
    
    // MARK: - Utility Functions
    
    public var length: Float {
        sqrt(x * x + y * y + z * z + w * w)
    }
    
    public var lengthSquared: Float {
        x * x + y * y + z * z + w * w
    }
    
    public func normalized() -> Vector4 {
        let len = length
        guard len > 0 else { return Vector4.zero }
        
        return Vector4(x / len, y / len, z / len, w / len)
    }
    
    public mutating func normalize() {
        let len = length
        if len > 0 {
            x /= len
            y /= len
            z /= len
            w /= len
        }
    }
    
    public func dot(_ other: Vector4) -> Float {
        x * other.x + y * other.y + z * other.z + w * other.w
    }
    
    public static func dot(_ a: Vector4, _ b: Vector4) -> Float {
        a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    }
    
    // MARK: - Vector3 Conversion
    
    public var xyz: Vector3 {
        Vector3(x, y, z)
    }
    
    public init(_ vector3: Vector3, w: Float = 1.0) {
        self.x = vector3.x
        self.y = vector3.y
        self.z = vector3.z
        self.w = w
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
