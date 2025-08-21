import simd

/// 4D vector for colors (RGBA) and homogeneous coordinates
struct Vector4 {
    var x: Float
    var y: Float
    var z: Float
    var w: Float
    
    // MARK: - Initializers
    
    init(_ x: Float, _ y: Float, _ z: Float, _ w: Float) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }
    
    init() {
        self.x = 0
        self.y = 0
        self.z = 0
        self.w = 0
    }
    
    // Convenience initializers for colors
    init(r: Float, g: Float, b: Float, a: Float = 1.0) {
        self.x = r
        self.y = g
        self.z = b
        self.w = a
    }
    
    // MARK: - Constants
    
    static let zero = Vector4(0, 0, 0, 0)
    static let one = Vector4(1, 1, 1, 1)
    static let white = Vector4(1, 1, 1, 1)
    static let black = Vector4(0, 0, 0, 1)
    static let red = Vector4(1, 0, 0, 1)
    static let green = Vector4(0, 1, 0, 1)
    static let blue = Vector4(0, 0, 1, 1)
    
    // MARK: - Color Accessors
    
    var r: Float {
        get { return x }
        set { x = newValue }
    }
    
    var g: Float {
        get { return y }
        set { y = newValue }
    }
    
    var b: Float {
        get { return z }
        set { z = newValue }
    }
    
    var a: Float {
        get { return w }
        set { w = newValue }
    }
    
    // MARK: - SIMD Conversion
    
    var toSIMD: SIMD4<Float> {
        return SIMD4<Float>(x, y, z, w)
    }
    
    /// Internal SIMD access for Matrix4 compatibility
    internal var simd: SIMD4<Float> {
        return SIMD4<Float>(x, y, z, w)
    }
    
    init(_ simd: SIMD4<Float>) {
        self.x = simd.x
        self.y = simd.y
        self.z = simd.z
        self.w = simd.w
    }
    
    // MARK: - Vector Operations
    
    static func + (lhs: Vector4, rhs: Vector4) -> Vector4 {
        return Vector4(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w)
    }
    
    static func - (lhs: Vector4, rhs: Vector4) -> Vector4 {
        return Vector4(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w)
    }
    
    static func * (lhs: Vector4, scalar: Float) -> Vector4 {
        return Vector4(lhs.x * scalar, lhs.y * scalar, lhs.z * scalar, lhs.w * scalar)
    }
    
    static func * (scalar: Float, rhs: Vector4) -> Vector4 {
        return Vector4(scalar * rhs.x, scalar * rhs.y, scalar * rhs.z, scalar * rhs.w)
    }
    
    static func / (lhs: Vector4, scalar: Float) -> Vector4 {
        return Vector4(lhs.x / scalar, lhs.y / scalar, lhs.z / scalar, lhs.w / scalar)
    }
    
    // MARK: - Utility Functions
    
    var length: Float {
        return sqrt(x * x + y * y + z * z + w * w)
    }
    
    var lengthSquared: Float {
        return x * x + y * y + z * z + w * w
    }
    
    func normalized() -> Vector4 {
        let len = length
        if len > 0 {
            return Vector4(x / len, y / len, z / len, w / len)
        }
        return Vector4.zero
    }
    
    mutating func normalize() {
        let len = length
        if len > 0 {
            x /= len
            y /= len
            z /= len
            w /= len
        }
    }
    
    func dot(_ other: Vector4) -> Float {
        return x * other.x + y * other.y + z * other.z + w * other.w
    }
    
    static func dot(_ a: Vector4, _ b: Vector4) -> Float {
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    }
    
    // MARK: - Vector3 Conversion
    
    var xyz: Vector3 {
        return Vector3(x, y, z)
    }
    
    init(_ vector3: Vector3, w: Float = 1.0) {
        self.x = vector3.x
        self.y = vector3.y
        self.z = vector3.z
        self.w = w
    }
}

// MARK: - Equatable

extension Vector4: Equatable {
    static func == (lhs: Vector4, rhs: Vector4) -> Bool {
        return abs(lhs.x - rhs.x) < Float.ulpOfOne && 
               abs(lhs.y - rhs.y) < Float.ulpOfOne &&
               abs(lhs.z - rhs.z) < Float.ulpOfOne &&
               abs(lhs.w - rhs.w) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Vector4: CustomStringConvertible {
    var description: String {
        return "Vector4(\(x), \(y), \(z), \(w))"
    }
}
