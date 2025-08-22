import Foundation

/// 2D vector for UV coordinates and 2D positions.
public struct Vector2: Sendable {
    public private(set) var x: Float
    public private(set) var y: Float
    
    // MARK: - Constants
    
    public static let zero = Vector2(0, 0)
    public static let one = Vector2(1, 1)
    public static let up = Vector2(0, 1)
    public static let right = Vector2(1, 0)
    
    // MARK: - Initializers
    
    public init(_ x: Float, _ y: Float) {
        self.x = x
        self.y = y
    }
    
    public init() {
        self.x = 0
        self.y = 0
    }
    
    // MARK: - Vector Operations
    
    public static func + (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x + rhs.x, lhs.y + rhs.y)
    }
    
    public static func - (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x - rhs.x, lhs.y - rhs.y)
    }
    
    public static func * (lhs: Vector2, scalar: Float) -> Vector2 {
        Vector2(lhs.x * scalar, lhs.y * scalar)
    }
    
    public static func * (scalar: Float, rhs: Vector2) -> Vector2 {
        Vector2(scalar * rhs.x, scalar * rhs.y)
    }
    
    static func / (lhs: Vector2, scalar: Float) -> Vector2 {
        Vector2(lhs.x / scalar, lhs.y / scalar)
    }
    
    // MARK: - Utility Functions
    
    public var length: Float {
        sqrt(x * x + y * y)
    }
    
    public var lengthSquared: Float {
        x * x + y * y
    }
    
    public func normalized() -> Vector2 {
        let len = length
        guard len > 0 else { return Vector2.zero}
            
        return Vector2(x / len, y / len)
    }
    
    public mutating func normalize() {
        let len = length
        guard len > 0 else { return }
        
        x /= len
        y /= len
    }
    
    public func dot(_ other: Vector2) -> Float {
        x * other.x + y * other.y
    }
    
    public static func dot(_ a: Vector2, _ b: Vector2) -> Float {
        a.x * b.x + a.y * b.y
    }
    
    public func distance(to other: Vector2) -> Float {
        (other - self).length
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
