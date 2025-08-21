import Foundation

/// A beautiful, Swifty quaternion type for rotations
struct Quaternion {
    // MARK: - Internal Storage
    var x: Float  // i component
    var y: Float  // j component
    var z: Float  // k component
    var w: Float  // real component
    
    // MARK: - Initialization
    
    /// Create identity quaternion (no rotation)
    init() {
        self.x = 0
        self.y = 0
        self.z = 0
        self.w = 1
    }
    
    /// Create quaternion with x, y, z, w components
    init(x: Float, y: Float, z: Float, w: Float) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }
    
    /// Create from axis and angle (in radians)
    init(axis: Vector3, angle: Float) {
        let halfAngle = angle * 0.5
        let sin = Foundation.sin(halfAngle)
        let cos = Foundation.cos(halfAngle)
        
        self.x = axis.x * sin
        self.y = axis.y * sin
        self.z = axis.z * sin
        self.w = cos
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
        
        self.x = x
        self.y = y
        self.z = z
        self.w = w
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
    
    // MARK: - Components (now stored directly)
    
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
        
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }
    
    // MARK: - Properties
    
    /// Length (magnitude) of the quaternion
    var length: Float {
        return sqrt(x * x + y * y + z * z + w * w)
    }
    
    /// Squared length of the quaternion
    var lengthSquared: Float {
        return x * x + y * y + z * z + w * w
    }
    
    /// Normalized version of this quaternion
    var normalized: Quaternion {
        let len = length
        guard len > Float.ulpOfOne else { return Quaternion() }
        return Quaternion(x: x / len, y: y / len, z: z / len, w: w / len)
    }
    
    /// Conjugate of the quaternion
    var conjugate: Quaternion {
        return Quaternion(x: -x, y: -y, z: -z, w: w)
    }
    
    /// Inverse of the quaternion
    var inverse: Quaternion {
        let lenSq = lengthSquared
        guard lenSq > Float.ulpOfOne else { return Quaternion() }
        let conj = conjugate
        return Quaternion(x: conj.x / lenSq, y: conj.y / lenSq, z: conj.z / lenSq, w: conj.w / lenSq)
    }
    
    /// Convert to rotation matrix
    var matrix: Matrix4 {
        let xx = x * x
        let yy = y * y
        let zz = z * z
        let xy = x * y
        let xz = x * z
        let yz = y * z
        let wx = w * x
        let wy = w * y
        let wz = w * z
        
        let elements: [Float] = [
            1 - 2 * (yy + zz),     2 * (xy - wz),      2 * (xz + wy),      0,
            2 * (xy + wz),         1 - 2 * (xx + zz),  2 * (yz - wx),      0,
            2 * (xz - wy),         2 * (yz + wx),      1 - 2 * (xx + yy),  0,
            0,                     0,                  0,                  1
        ]
        
        return Matrix4(elements: elements)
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
        let len = length
        if len > 0 {
            x /= len
            y /= len
            z /= len
            w /= len
        }
    }
    
    /// Dot product with another quaternion
    func dot(_ other: Quaternion) -> Float {
        return x * other.x + y * other.y + z * other.z + w * other.w
    }
    
    /// Spherical linear interpolation to another quaternion
    func slerp(to other: Quaternion, t: Float) -> Quaternion {
        // TODO: Implement native slerp
        // For now, use simple linear interpolation as placeholder
        let result = Quaternion(
            x: x + t * (other.x - x),
            y: y + t * (other.y - y),
            z: z + t * (other.z - z),
            w: w + t * (other.w - w)
        )
        return result.normalized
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
        return Quaternion(
            x: lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y,
            y: lhs.w * rhs.y - lhs.x * rhs.z + lhs.y * rhs.w + lhs.z * rhs.x,
            z: lhs.w * rhs.z + lhs.x * rhs.y - lhs.y * rhs.x + lhs.z * rhs.w,
            w: lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z
        )
    }
    
    /// Rotate a vector by quaternion
    static func * (lhs: Quaternion, rhs: Vector3) -> Vector3 {
        // Convert vector to quaternion with w=0
        let vecQuat = Quaternion(x: rhs.x, y: rhs.y, z: rhs.z, w: 0)
        
        // Apply rotation: q * v * q_conjugate
        let rotated = lhs * vecQuat * lhs.conjugate
        
        // Extract the vector part
        return Vector3(rotated.x, rotated.y, rotated.z)
    }
    
    /// Multiply and assign
    static func *= (lhs: inout Quaternion, rhs: Quaternion) {
        lhs = lhs * rhs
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
        let w = self.w
        let x = self.x
        let y = self.y
        let z = self.z
        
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
