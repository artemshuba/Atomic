import Foundation
import simd

/// A beautiful, Swifty quaternion type for rotations
struct Quaternion {
    // MARK: - Internal Storage
    internal var simd: simd_quatf
    
    // MARK: - Initialization
    
    /// Create identity quaternion (no rotation)
    init() {
        self.simd = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    }
    
    /// Create quaternion with x, y, z, w components
    init(x: Float, y: Float, z: Float, w: Float) {
        self.simd = simd_quatf(ix: x, iy: y, iz: z, r: w)
    }
    
    /// Create from SIMD quaternion (internal use)
    internal init(_ simd: simd_quatf) {
        self.simd = simd
    }
    
    /// Create from axis and angle (in radians)
    init(axis: Vector3, angle: Float) {
        self.simd = simd_quatf(angle: angle, axis: axis.simd)
    }
    
    /// Create from Euler angles (in radians)
    init(euler: Vector3) {
        // Convert Euler angles to quaternion
        // Order: Y (yaw) * X (pitch) * Z (roll)
        let halfX = euler.x * 0.5
        let halfY = euler.y * 0.5
        let halfZ = euler.z * 0.5
        
        let cosX = cos(halfX)
        let sinX = sin(halfX)
        let cosY = cos(halfY)
        let sinY = sin(halfY)
        let cosZ = cos(halfZ)
        let sinZ = sin(halfZ)
        
        let w = cosX * cosY * cosZ + sinX * sinY * sinZ
        let x = sinX * cosY * cosZ - cosX * sinY * sinZ
        let y = cosX * sinY * cosZ + sinX * cosY * sinZ
        let z = cosX * cosY * sinZ - sinX * sinY * cosZ
        
        self.simd = simd_quatf(ix: x, iy: y, iz: z, r: w)
    }
    
    /// Create rotation from one vector to another
    init(from: Vector3, to: Vector3) {
        let fromNorm = from.normalized
        let toNorm = to.normalized
        
        let dotProduct = fromNorm.dot(toNorm)
        
        // If vectors are the same, return identity
        if dotProduct >= 0.999999 {
            self.init()
            return
        }
        
        // If vectors are opposite, create perpendicular axis
        if dotProduct <= -0.999999 {
            var axis = Vector3.right.cross(fromNorm)
            if axis.lengthSquared < 0.000001 {
                axis = Vector3.up.cross(fromNorm)
            }
            axis = axis.normalized
            self.init(axis: axis, angle: .pi)
            return
        }
        
        // Normal case
        let axis = fromNorm.cross(toNorm).normalized
        let angle = acos(dotProduct)
        self.init(axis: axis, angle: angle)
    }
    
    // MARK: - Components
    
    /// X component (i)
    var x: Float {
        get { simd.imag.x }
        set { simd.imag.x = newValue }
    }
    
    /// Y component (j)
    var y: Float {
        get { simd.imag.y }
        set { simd.imag.y = newValue }
    }
    
    /// Z component (k)
    var z: Float {
        get { simd.imag.z }
        set { simd.imag.z = newValue }
    }
    
    /// W component (real)
    var w: Float {
        get { simd.real }
        set { simd.real = newValue }
    }
    
    // MARK: - Common Quaternions
    
    /// Identity quaternion (no rotation)
    static let identity = Quaternion()
    
    /// Create quaternion from Euler angles (pitch, yaw, roll)
    init(pitch: Float, yaw: Float, roll: Float) {
        let cy = cos(yaw * 0.5)
        let sy = sin(yaw * 0.5)
        let cp = cos(pitch * 0.5)
        let sp = sin(pitch * 0.5)
        let cr = cos(roll * 0.5)
        let sr = sin(roll * 0.5)
        
        let w = cr * cp * cy + sr * sp * sy
        let x = sr * cp * cy - cr * sp * sy
        let y = cr * sp * cy + sr * cp * sy
        let z = cr * cp * sy - sr * sp * cy
        
        self.simd = simd_quatf(real: w, imag: SIMD3<Float>(x, y, z))
    }
    
    // MARK: - Properties
    
    /// Length (magnitude) of the quaternion
    var length: Float {
        return simd_length(simd)
    }
    
    /// Squared length of the quaternion
    var lengthSquared: Float {
        return simd_dot(simd, simd)
    }
    
    /// Normalized version of this quaternion
    var normalized: Quaternion {
        return Quaternion(simd_normalize(simd))
    }
    
    /// Conjugate of the quaternion
    var conjugate: Quaternion {
        return Quaternion(simd_conjugate(simd))
    }
    
    /// Inverse of the quaternion
    var inverse: Quaternion {
        return Quaternion(simd_inverse(simd))
    }
    
    /// Convert to rotation matrix
    var matrix: Matrix4 {
        let rotationMatrix = simd_matrix4x4(simd)
        return Matrix4(rotationMatrix)
    }
    
    /// Convert to Euler angles (in radians)
    var eulerAngles: Vector3 {
        // Extract Euler angles from quaternion
        let test = x * y + z * w
        
        // Singularity at north pole
        if test > 0.499 {
            let yaw = 2 * atan2(x, w)
            let pitch = Float.pi / 2
            let roll: Float = 0
            return Vector3(pitch, yaw, roll)
        }
        
        // Singularity at south pole
        if test < -0.499 {
            let yaw = -2 * atan2(x, w)
            let pitch = -Float.pi / 2
            let roll: Float = 0
            return Vector3(pitch, yaw, roll)
        }
        
        // Normal case
        let sqx = x * x
        let sqy = y * y
        let sqz = z * z
        
        let yaw = atan2(2 * y * w - 2 * x * z, 1 - 2 * sqy - 2 * sqz)
        let pitch = asin(2 * test)
        let roll = atan2(2 * x * w - 2 * y * z, 1 - 2 * sqx - 2 * sqz)
        
        return Vector3(pitch, yaw, roll)
    }
    
    /// Get forward direction vector
    var forward: Vector3 {
        return self * Vector3.forward
    }
    
    /// Get right direction vector
    var right: Vector3 {
        return self * Vector3.right
    }
    
    /// Get up direction vector
    var up: Vector3 {
        return self * Vector3.up
    }
    
    // MARK: - Methods
    
    /// Normalize this quaternion in place
    mutating func normalize() {
        self.simd = simd_normalize(simd)
    }
    
    /// Dot product with another quaternion
    func dot(_ other: Quaternion) -> Float {
        return simd_dot(simd, other.simd)
    }
    
    /// Spherical linear interpolation to another quaternion
    func slerp(to other: Quaternion, t: Float) -> Quaternion {
        return Quaternion(simd_slerp(simd, other.simd, t))
    }
    
    /// Angle between this quaternion and another (in radians)
    func angle(to other: Quaternion) -> Float {
        let dotProduct = abs(dot(other))
        return 2 * acos(min(1.0, dotProduct))
    }
}

// MARK: - Operators

extension Quaternion {
    /// Multiply two quaternions (compose rotations)
    static func * (lhs: Quaternion, rhs: Quaternion) -> Quaternion {
        return Quaternion(lhs.simd * rhs.simd)
    }
    
    /// Rotate a vector by quaternion
    static func * (lhs: Quaternion, rhs: Vector3) -> Vector3 {
        let result = lhs.simd.act(rhs.simd)
        return Vector3(result)
    }
    
    /// Multiply and assign
    static func *= (lhs: inout Quaternion, rhs: Quaternion) {
        lhs.simd = lhs.simd * rhs.simd
    }
}

// MARK: - Equatable

extension Quaternion: Equatable {
    static func == (lhs: Quaternion, rhs: Quaternion) -> Bool {
        return abs(lhs.x - rhs.x) < Float.ulpOfOne &&
               abs(lhs.y - rhs.y) < Float.ulpOfOne &&
               abs(lhs.z - rhs.z) < Float.ulpOfOne &&
               abs(lhs.w - rhs.w) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Quaternion: CustomStringConvertible {
    var description: String {
        return "Quaternion(x: \(x), y: \(y), z: \(z), w: \(w))"
    }
}

// MARK: - Codable

extension Quaternion: Codable {
    enum CodingKeys: String, CodingKey {
        case x, y, z, w
    }
    
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let x = try container.decode(Float.self, forKey: .x)
        let y = try container.decode(Float.self, forKey: .y)
        let z = try container.decode(Float.self, forKey: .z)
        let w = try container.decode(Float.self, forKey: .w)
        self.init(x: x, y: y, z: z, w: w)
    }
    
    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(x, forKey: .x)
        try container.encode(y, forKey: .y)
        try container.encode(z, forKey: .z)
        try container.encode(w, forKey: .w)
    }
    
    /// Convert quaternion to Euler angles (pitch, yaw, roll)
    func toEulerAngles() -> Vector3 {
        let w = simd.real
        let x = simd.imag.x
        let y = simd.imag.y
        let z = simd.imag.z
        
        // Calculate pitch (x-axis rotation)
        let sinr_cosp = 2 * (w * x + y * z)
        let cosr_cosp = 1 - 2 * (x * x + y * y)
        let pitch = atan2(sinr_cosp, cosr_cosp)
        
        // Calculate yaw (y-axis rotation)
        let sinp = 2 * (w * y - z * x)
        let yaw: Float
        if abs(sinp) >= 1 {
            yaw = copysign(.pi / 2, sinp) // Use 90 degrees if out of range
        } else {
            yaw = asin(sinp)
        }
        
        // Calculate roll (z-axis rotation)
        let siny_cosp = 2 * (w * z + x * y)
        let cosy_cosp = 1 - 2 * (y * y + z * z)
        let roll = atan2(siny_cosp, cosy_cosp)
        
        return Vector3(pitch, yaw, roll)
    }
}

// MARK: - Global Functions

/// Spherical linear interpolation between two quaternions
func slerp(_ a: Quaternion, _ b: Quaternion, t: Float) -> Quaternion {
    return a.slerp(to: b, t: t)
}

/// Dot product of two quaternions
func dot(_ a: Quaternion, _ b: Quaternion) -> Float {
    return a.dot(b)
}

/// Angle between two quaternions (in radians)
func angle(_ a: Quaternion, _ b: Quaternion) -> Float {
    return a.angle(to: b)
}
