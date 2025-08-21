import simd

/// 2D vector for UV coordinates and 2D positions
struct Vector2 {
    var x: Float
    var y: Float
    
    // MARK: - Initializers
    
    init(_ x: Float, _ y: Float) {
        self.x = x
        self.y = y
    }
    
    init() {
        self.x = 0
        self.y = 0
    }
    
    // MARK: - Constants
    
    static let zero = Vector2(0, 0)
    static let one = Vector2(1, 1)
    static let up = Vector2(0, 1)
    static let right = Vector2(1, 0)
    
    // MARK: - SIMD Conversion
    
    var toSIMD: SIMD2<Float> {
        return SIMD2<Float>(x, y)
    }
    
    init(_ simd: SIMD2<Float>) {
        self.x = simd.x
        self.y = simd.y
    }
    
    // MARK: - Vector Operations
    
    static func + (lhs: Vector2, rhs: Vector2) -> Vector2 {
        return Vector2(lhs.x + rhs.x, lhs.y + rhs.y)
    }
    
    static func - (lhs: Vector2, rhs: Vector2) -> Vector2 {
        return Vector2(lhs.x - rhs.x, lhs.y - rhs.y)
    }
    
    static func * (lhs: Vector2, scalar: Float) -> Vector2 {
        return Vector2(lhs.x * scalar, lhs.y * scalar)
    }
    
    static func * (scalar: Float, rhs: Vector2) -> Vector2 {
        return Vector2(scalar * rhs.x, scalar * rhs.y)
    }
    
    static func / (lhs: Vector2, scalar: Float) -> Vector2 {
        return Vector2(lhs.x / scalar, lhs.y / scalar)
    }
    
    // MARK: - Utility Functions
    
    var length: Float {
        return sqrt(x * x + y * y)
    }
    
    var lengthSquared: Float {
        return x * x + y * y
    }
    
    func normalized() -> Vector2 {
        let len = length
        if len > 0 {
            return Vector2(x / len, y / len)
        }
        return Vector2.zero
    }
    
    mutating func normalize() {
        let len = length
        if len > 0 {
            x /= len
            y /= len
        }
    }
    
    func dot(_ other: Vector2) -> Float {
        return x * other.x + y * other.y
    }
    
    static func dot(_ a: Vector2, _ b: Vector2) -> Float {
        return a.x * b.x + a.y * b.y
    }
    
    func distance(to other: Vector2) -> Float {
        return (other - self).length
    }
}

// MARK: - Equatable

extension Vector2: Equatable {
    static func == (lhs: Vector2, rhs: Vector2) -> Bool {
        return abs(lhs.x - rhs.x) < Float.ulpOfOne && abs(lhs.y - rhs.y) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Vector2: CustomStringConvertible {
    var description: String {
        return "Vector2(\(x), \(y))"
    }
}
