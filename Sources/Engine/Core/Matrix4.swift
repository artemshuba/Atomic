import Foundation
import simd

/// A beautiful, Swifty 4x4 matrix type that wraps SIMD for performance
struct Matrix4 {
    // MARK: - Internal Storage
    internal var simd: simd_float4x4
    
    // MARK: - Initialization
    
    /// Create identity matrix
    init() {
        self.simd = matrix_identity_float4x4
    }
    
    /// Create from SIMD matrix (internal use)
    internal init(_ simd: simd_float4x4) {
        self.simd = simd
    }
    
    /// Create from 4 column vectors
    init(columns: (Vector4, Vector4, Vector4, Vector4)) {
        self.simd = simd_float4x4(
            columns.0.simd,
            columns.1.simd,
            columns.2.simd,
            columns.3.simd
        )
    }
    
    // MARK: - Static Constructors
    
    /// Identity matrix
    static let identity = Matrix4()
    
    /// Create translation matrix
    static func translation(_ translation: Vector3) -> Matrix4 {
        var matrix = matrix_identity_float4x4
        matrix.columns.3.x = translation.x
        matrix.columns.3.y = translation.y
        matrix.columns.3.z = translation.z
        return Matrix4(matrix)
    }
    
    /// Create scale matrix
    static func scale(_ scale: Vector3) -> Matrix4 {
        var matrix = matrix_identity_float4x4
        matrix.columns.0.x = scale.x
        matrix.columns.1.y = scale.y
        matrix.columns.2.z = scale.z
        return Matrix4(matrix)
    }
    
    /// Create uniform scale matrix
    static func scale(_ scale: Float) -> Matrix4 {
        return Matrix4.scale(Vector3(scale))
    }
    
    /// Create rotation matrix around X axis
    static func rotationX(_ angle: Float) -> Matrix4 {
        let c = cos(angle)
        let s = sin(angle)
        
        var matrix = matrix_identity_float4x4
        matrix.columns.1.y = c
        matrix.columns.1.z = s
        matrix.columns.2.y = -s
        matrix.columns.2.z = c
        return Matrix4(matrix)
    }
    
    /// Create rotation matrix around Y axis
    static func rotationY(_ angle: Float) -> Matrix4 {
        let c = cos(angle)
        let s = sin(angle)
        
        var matrix = matrix_identity_float4x4
        matrix.columns.0.x = c
        matrix.columns.0.z = -s
        matrix.columns.2.x = s
        matrix.columns.2.z = c
        return Matrix4(matrix)
    }
    
    /// Create rotation matrix around Z axis
    static func rotationZ(_ angle: Float) -> Matrix4 {
        let c = cos(angle)
        let s = sin(angle)
        
        var matrix = matrix_identity_float4x4
        matrix.columns.0.x = c
        matrix.columns.0.y = s
        matrix.columns.1.x = -s
        matrix.columns.1.y = c
        return Matrix4(matrix)
    }
    
    /// Create rotation matrix from Euler angles (in radians)
    static func rotation(_ rotation: Vector3) -> Matrix4 {
        let rotX = rotationX(rotation.x)
        let rotY = rotationY(rotation.y)
        let rotZ = rotationZ(rotation.z)
        return rotZ * rotY * rotX
    }
    
    /// Create perspective projection matrix
    static func perspective(fov: Float, aspectRatio: Float, near: Float, far: Float) -> Matrix4 {
        let tanHalfFov = tan(fov * 0.5)
        
        var matrix = simd_float4x4()
        matrix.columns.0.x = 1.0 / (aspectRatio * tanHalfFov)  // X scale
        matrix.columns.1.y = 1.0 / tanHalfFov                  // Y scale
        matrix.columns.2.z = -(far + near) / (far - near)      // Z transform
        matrix.columns.2.w = -1.0                              // Perspective divide
        matrix.columns.3.z = -(2.0 * far * near) / (far - near) // Z translation
        matrix.columns.3.w = 0.0                               // No W translation
        return Matrix4(matrix)
    }
    
    /// Create orthographic projection matrix
    static func orthographic(left: Float, right: Float, bottom: Float, top: Float, near: Float, far: Float) -> Matrix4 {
        let width = right - left
        let height = top - bottom
        let depth = far - near
        
        var matrix = matrix_identity_float4x4
        matrix.columns.0.x = 2 / width
        matrix.columns.1.y = 2 / height
        matrix.columns.2.z = -2 / depth
        matrix.columns.3.x = -(right + left) / width
        matrix.columns.3.y = -(top + bottom) / height
        matrix.columns.3.z = -(far + near) / depth
        return Matrix4(matrix)
    }
    
    /// Create look-at view matrix
    static func lookAt(eye: Vector3, target: Vector3, up: Vector3) -> Matrix4 {
        let forward = normalize(target - eye)
        let right = normalize(cross(forward, up))
        let newUp = cross(right, forward)
        
        var matrix = simd_float4x4(
            SIMD4<Float>(right.x, newUp.x, -forward.x, 0),
            SIMD4<Float>(right.y, newUp.y, -forward.y, 0),
            SIMD4<Float>(right.z, newUp.z, -forward.z, 0),
            SIMD4<Float>(0, 0, 0, 1)
        )
        
        matrix.columns.3.x = -dot(right, eye)
        matrix.columns.3.y = -dot(newUp, eye)
        matrix.columns.3.z = dot(forward, eye)
        
        return Matrix4(matrix)
    }
    
    // MARK: - Properties
    
    /// Get translation component
    var translation: Vector3 {
        get {
            return Vector3(simd.columns.3.x, simd.columns.3.y, simd.columns.3.z)
        }
        set {
            simd.columns.3.x = newValue.x
            simd.columns.3.y = newValue.y
            simd.columns.3.z = newValue.z
        }
    }
    
    /// Get upper-left 3x3 matrix (useful for normals)
    var upperLeft3x3: Matrix3 {
        return Matrix3(
            Vector3(simd.columns.0.x, simd.columns.0.y, simd.columns.0.z),
            Vector3(simd.columns.1.x, simd.columns.1.y, simd.columns.1.z),
            Vector3(simd.columns.2.x, simd.columns.2.y, simd.columns.2.z)
        )
    }
    
    /// Determinant of the matrix
    var determinant: Float {
        return simd_determinant(simd)
    }
    
    /// Inverse of the matrix (if it exists)
    var inverse: Matrix4? {
        let det = determinant
        guard abs(det) > Float.ulpOfOne else { return nil }
        return Matrix4(simd.inverse)
    }
    
    /// Transpose of the matrix
    var transpose: Matrix4 {
        return Matrix4(simd.transpose)
    }
    
    // MARK: - Methods
    
    /// Transform a Vector3 point (applies translation)
    func transformPoint(_ point: Vector3) -> Vector3 {
        let result = simd * SIMD4<Float>(point.x, point.y, point.z, 1.0)
        return Vector3(result.x, result.y, result.z)
    }
    
    /// Transform a Vector3 direction (ignores translation)
    func transformDirection(_ direction: Vector3) -> Vector3 {
        let result = simd * SIMD4<Float>(direction.x, direction.y, direction.z, 0.0)
        return Vector3(result.x, result.y, result.z)
    }
    
    /// Extract scale from transformation matrix
    func extractScale() -> Vector3 {
        let scaleX = Vector3(simd.columns.0.x, simd.columns.0.y, simd.columns.0.z).length
        let scaleY = Vector3(simd.columns.1.x, simd.columns.1.y, simd.columns.1.z).length
        let scaleZ = Vector3(simd.columns.2.x, simd.columns.2.y, simd.columns.2.z).length
        return Vector3(scaleX, scaleY, scaleZ)
    }
}

// MARK: - Operators

extension Matrix4 {
    /// Multiply two matrices
    static func * (lhs: Matrix4, rhs: Matrix4) -> Matrix4 {
        return Matrix4(lhs.simd * rhs.simd)
    }
    
    /// Multiply matrix by vector
    static func * (lhs: Matrix4, rhs: Vector4) -> Vector4 {
        return Vector4(lhs.simd * rhs.simd)
    }
    
    /// Multiply and assign
    static func *= (lhs: inout Matrix4, rhs: Matrix4) {
        lhs.simd = lhs.simd * rhs.simd
    }
}

// MARK: - Equatable

extension Matrix4: Equatable {
    static func == (lhs: Matrix4, rhs: Matrix4) -> Bool {
        return simd_equal(lhs.simd, rhs.simd)
    }
}

// MARK: - CustomStringConvertible

extension Matrix4: CustomStringConvertible {
    var description: String {
        let c0 = simd.columns.0
        let c1 = simd.columns.1
        let c2 = simd.columns.2
        let c3 = simd.columns.3
        
        return """
        Matrix4(
          [\(c0.x), \(c1.x), \(c2.x), \(c3.x)]
          [\(c0.y), \(c1.y), \(c2.y), \(c3.y)]
          [\(c0.z), \(c1.z), \(c2.z), \(c3.z)]
          [\(c0.w), \(c1.w), \(c2.w), \(c3.w)]
        )
        """
    }
}

// MARK: - Vector4 Support Type

/// A 4D vector to support Matrix4 operations
struct Vector4 {
    internal var simd: SIMD4<Float>
    
    init(_ x: Float, _ y: Float, _ z: Float, _ w: Float) {
        self.simd = SIMD4<Float>(x, y, z, w)
    }
    
    internal init(_ simd: SIMD4<Float>) {
        self.simd = simd
    }
    
    var x: Float { simd.x }
    var y: Float { simd.y }
    var z: Float { simd.z }
    var w: Float { simd.w }
}

// MARK: - Metal/SIMD Compatibility

extension Matrix4 {
    /// Convert to simd_float4x4 for Metal compatibility
    var toSIMD: simd_float4x4 {
        return simd
    }
}

// MARK: - Matrix3 Support Type

/// A 3x3 matrix for normal transformations
struct Matrix3 {
    internal var columns: (Vector3, Vector3, Vector3)
    
    init(_ col0: Vector3, _ col1: Vector3, _ col2: Vector3) {
        self.columns = (col0, col1, col2)
    }
    
    /// Convert to simd_float3x3 for Metal
    var simd: simd_float3x3 {
        return simd_float3x3(
            columns.0.simd,
            columns.1.simd,
            columns.2.simd
        )
    }
}
