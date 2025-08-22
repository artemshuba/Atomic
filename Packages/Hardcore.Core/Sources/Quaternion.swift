import Foundation

/// A beautiful, Swifty quaternion type for rotations
public struct Quaternion: Sendable {
    // MARK: - Internal Storage
    public var x: Float  // i component
    public var y: Float  // j component
    public var z: Float  // k component
    public var w: Float  // real component
    
    // MARK: - Initialization
    
    /// Create identity quaternion (no rotation)
    public init() {
        self.x = 0
        self.y = 0
        self.z = 0
        self.w = 1
    }
    
    /// Create quaternion with x, y, z, w components
    public init(x: Float, y: Float, z: Float, w: Float) {
        self.x = x
        self.y = y
        self.z = z
        self.w = w
    }
    
    /// Create from axis and angle (in radians)
    public init(axis: Vector3, angle: Float) {
        let halfAngle = angle * 0.5
        let sin = Foundation.sin(halfAngle)
        let cos = Foundation.cos(halfAngle)
        
        self.x = axis.x * sin
        self.y = axis.y * sin
        self.z = axis.z * sin
        self.w = cos
    }
    
    /// Create from Euler angles (in radians)
    public init(euler: Vector3) {
        // Convert Euler angles to quaternion
        // Order: X (pitch) * Y (yaw) * Z (roll) - matching eulerAngles property
        let halfX = euler.x * 0.5
        let halfY = euler.y * 0.5
        let halfZ = euler.z * 0.5
        
        let cosX = cos(halfX)
        let sinX = sin(halfX)
        let cosY = cos(halfY)
        let sinY = sin(halfY)
        let cosZ = cos(halfZ)
        let sinZ = sin(halfZ)
        
        let w = cosX * cosY * cosZ - sinX * sinY * sinZ
        let x = sinX * cosY * cosZ + cosX * sinY * sinZ
        let y = cosX * sinY * cosZ - sinX * cosY * sinZ
        let z = cosX * cosY * sinZ + sinX * sinY * cosZ
        
        // Normalize to prevent numerical drift
        let length = sqrt(w * w + x * x + y * y + z * z)
        guard length > Float.ulpOfOne else {
            self.init()
            return
        }
        
        self.init(x: x / length, y: y / length, z: z / length, w: w / length)
    }
    
    /// Create rotation from one vector to another
    public init(from: Vector3, to: Vector3) {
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
    
    // MARK: - Common Quaternions
    
    /// Identity quaternion (no rotation)
    public static let identity = Quaternion()
    
    /// Create quaternion from Euler angles (pitch, yaw, roll)
    public init(pitch: Float, yaw: Float, roll: Float) {
        // Use the same order as eulerAngles: X (pitch) * Y (yaw) * Z (roll)
        let halfX = pitch * 0.5
        let halfY = yaw * 0.5
        let halfZ = roll * 0.5
        
        let cosX = cos(halfX)
        let sinX = sin(halfX)
        let cosY = cos(halfY)
        let sinY = sin(halfY)
        let cosZ = cos(halfZ)
        let sinZ = sin(halfZ)
        
        let w = cosX * cosY * cosZ - sinX * sinY * sinZ
        let x = sinX * cosY * cosZ + cosX * sinY * sinZ
        let y = cosX * sinY * cosZ - sinX * cosY * sinZ
        let z = cosX * cosY * sinZ + sinX * sinY * cosZ
        
        // Normalize to prevent numerical drift
        let length = sqrt(w * w + x * x + y * y + z * z)
        guard length > Float.ulpOfOne else {
            self.init()
            return
        }
        
        self.init(x: x / length, y: y / length, z: z / length, w: w / length)
    }
    
    // MARK: - Properties
    
    /// Length (magnitude) of the quaternion
    public var length: Float {
        sqrt(x * x + y * y + z * z + w * w)
    }
    
    /// Squared length of the quaternion
    public var lengthSquared: Float {
        x * x + y * y + z * z + w * w
    }
    
    /// Normalized version of this quaternion
    public var normalized: Quaternion {
        let len = length
        guard len > Float.ulpOfOne else { return Quaternion() }
        return Quaternion(x: x / len, y: y / len, z: z / len, w: w / len)
    }
    
    /// Conjugate of the quaternion
    public var conjugate: Quaternion {
        Quaternion(x: -x, y: -y, z: -z, w: w)
    }
    
    /// Inverse of the quaternion
    public var inverse: Quaternion {
        let lenSq = lengthSquared
        guard lenSq > Float.ulpOfOne else { return Quaternion() }
        let conj = conjugate
        return Quaternion(x: conj.x / lenSq, y: conj.y / lenSq, z: conj.z / lenSq, w: conj.w / lenSq)
    }
    
    /// Convert to rotation matrix
    public var matrix: Matrix4 {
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
    /// Order: X (pitch) * Y (yaw) * Z (roll)
    public var eulerAngles: Vector3 {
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
        
        // Clamp test value to prevent asin domain errors
        let clampedTest = max(-1.0, min(1.0, test))
        
        let yaw = atan2(2 * y * w - 2 * x * z, 1 - 2 * sqy - 2 * sqz)
        let pitch = asin(2 * clampedTest)
        let roll = atan2(2 * x * w - 2 * y * z, 1 - 2 * sqx - 2 * sqz)
        
        return Vector3(pitch, yaw, roll)
    }
    
    /// Get forward direction vector
    public var forward: Vector3 {
        self * Vector3.forward
    }
    
    /// Get right direction vector
    public var right: Vector3 {
        self * Vector3.right
    }
    
    /// Get up direction vector
    public var up: Vector3 {
        self * Vector3.up
    }
    
    // MARK: - Methods
    
    /// Normalize this quaternion in place
    public mutating func normalize() {
        let l = length
        guard l > 0 else { return }
        
        x /= l
        y /= l
        z /= l
        w /= l
    }
    
    /// Dot product with another quaternion
    public func dot(_ other: Quaternion) -> Float {
        x * other.x + y * other.y + z * other.z + w * other.w
    }
    
    /// Spherical linear interpolation to another quaternion
    public func slerp(to other: Quaternion, t: Float) -> Quaternion {
        // Ensure both quaternions are normalized
        let q1 = self.normalized
        let q2 = other.normalized
        
        // Calculate dot product to determine the shortest path
        var dotProduct = q1.dot(q2)
        
        // If dot product is negative, we need to negate one quaternion
        // to take the shorter path
        let q2Adjusted: Quaternion
        if dotProduct < 0 {
            q2Adjusted = Quaternion(x: -q2.x, y: -q2.y, z: -q2.z, w: -q2.w)
            dotProduct = -dotProduct
        } else {
            q2Adjusted = q2
        }
        
        // Clamp dot product to avoid numerical issues
        dotProduct = min(1.0, max(-1.0, dotProduct))
        
        // Calculate the angle between quaternions
        let theta = acos(dotProduct)
        
        // If quaternions are very close, use linear interpolation
        if theta < Float.ulpOfOne {
            return q1
        }
        
        // If quaternions are opposite, create a perpendicular rotation
        if theta > .pi - Float.ulpOfOne {
            // Create a perpendicular axis and rotate by π
            var axis = Vector3(-q1.y, q1.x, 0)
            if axis.lengthSquared < 0.000001 {
                axis = Vector3(0, -q1.z, q1.y)
            }
            axis = axis.normalized
            
            let halfRotation = Quaternion(axis: axis, angle: .pi)
            return q1 * halfRotation
        }
        
        // Calculate slerp coefficients
        let sinTheta = sin(theta)
        let sinThetaT = sin(theta * t)
        let sinThetaOneMinusT = sin(theta * (1 - t))
        
        let coeff1 = sinThetaOneMinusT / sinTheta
        let coeff2 = sinThetaT / sinTheta
        
        // Interpolate and return normalized result
        let result = Quaternion(
            x: coeff1 * q1.x + coeff2 * q2Adjusted.x,
            y: coeff1 * q1.y + coeff2 * q2Adjusted.y,
            z: coeff1 * q1.z + coeff2 * q2Adjusted.z,
            w: coeff1 * q1.w + coeff2 * q2Adjusted.w
        )
        
        return result.normalized
    }
    
    /// Angle between this quaternion and another (in radians)
    public func angle(to other: Quaternion) -> Float {
        let dotProduct = abs(dot(other))
        return 2 * acos(min(1.0, dotProduct))
    }
}

// MARK: - Operators

extension Quaternion {
    /// Multiply two quaternions (compose rotations)
    public static func * (lhs: Quaternion, rhs: Quaternion) -> Quaternion {
        Quaternion(
            x: lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y,
            y: lhs.w * rhs.y - lhs.x * rhs.z + lhs.y * rhs.w + lhs.z * rhs.x,
            z: lhs.w * rhs.z + lhs.x * rhs.y - lhs.y * rhs.x + lhs.z * rhs.w,
            w: lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z
        )
    }
    
    /// Rotate a vector by quaternion
    public static func * (lhs: Quaternion, rhs: Vector3) -> Vector3 {
        // Convert vector to quaternion with w=0
        let vecQuat = Quaternion(x: rhs.x, y: rhs.y, z: rhs.z, w: 0)
        
        // Apply rotation: q * v * q_conjugate
        let rotated = lhs * vecQuat * lhs.conjugate
        
        // Extract the vector part
        return Vector3(rotated.x, rotated.y, rotated.z)
    }
    
    /// Multiply and assign
    public static func *= (lhs: inout Quaternion, rhs: Quaternion) {
        lhs = lhs * rhs
    }
}

// MARK: - Equatable

extension Quaternion: Equatable {
    public static func == (lhs: Quaternion, rhs: Quaternion) -> Bool {
        abs(lhs.x - rhs.x) < Float.ulpOfOne &&
        abs(lhs.y - rhs.y) < Float.ulpOfOne &&
        abs(lhs.z - rhs.z) < Float.ulpOfOne &&
        abs(lhs.w - rhs.w) < Float.ulpOfOne
    }
}

// MARK: - CustomStringConvertible

extension Quaternion: CustomStringConvertible {
    public var description: String {
        "Quaternion(x: \(x), y: \(y), z: \(z), w: \(w))"
    }
}

// MARK: - Codable

extension Quaternion: Codable {
    enum CodingKeys: String, CodingKey {
        case x, y, z, w
    }
    
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let x = try container.decode(Float.self, forKey: .x)
        let y = try container.decode(Float.self, forKey: .y)
        let z = try container.decode(Float.self, forKey: .z)
        let w = try container.decode(Float.self, forKey: .w)
        self.init(x: x, y: y, z: z, w: w)
    }
    
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(x, forKey: .x)
        try container.encode(y, forKey: .y)
        try container.encode(z, forKey: .z)
        try container.encode(w, forKey: .w)
    }
    
    /// Convert quaternion to Euler angles (pitch, yaw, roll)
    public func toEulerAngles() -> Vector3 {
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
public func slerp(_ a: Quaternion, _ b: Quaternion, t: Float) -> Quaternion {
    a.slerp(to: b, t: t)
}

/// Dot product of two quaternions
public func dot(_ a: Quaternion, _ b: Quaternion) -> Float {
    a.dot(b)
}

/// Angle between two quaternions (in radians)
public func angle(_ a: Quaternion, _ b: Quaternion) -> Float {
    a.angle(to: b)
}
