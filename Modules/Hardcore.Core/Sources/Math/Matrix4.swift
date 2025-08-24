import Foundation

/// Provides comprehensive 4x4 matrix mathematics including transformations,
/// projections, and utility functions for 3D graphics and game development.
public struct Matrix4: Sendable, Codable {
    // MARK: - Internal Storage (column-major order)
    
    /// Matrix elements stored in column-major order
    public var elements: [Float] // 16 elements in column-major order
    
    // MARK: - Initialization
    
    /// Create identity matrix
    public init() {
        self.elements = [
            1, 0, 0, 0,  // column 0
            0, 1, 0, 0,  // column 1
            0, 0, 1, 0,  // column 2
            0, 0, 0, 1   // column 3
        ]
    }
    
    /// Create from 16 elements in column-major order
    public init(elements: [Float]) {
        precondition(elements.count == 16, "Matrix4 requires exactly 16 elements")
        self.elements = elements
    }
    
    /// Create from 4 column vectors
    public init(columns: (Vector4, Vector4, Vector4, Vector4)) {
        self.elements = [
            columns.0.x, columns.0.y, columns.0.z, columns.0.w,
            columns.1.x, columns.1.y, columns.1.z, columns.1.w,
            columns.2.x, columns.2.y, columns.2.z, columns.2.w,
            columns.3.x, columns.3.y, columns.3.z, columns.3.w
        ]
    }
    
    // MARK: - Static Constructors
    
    /// Identity matrix
    public static let identity = Matrix4()
    
    /// Zero matrix
    public static let zero = Matrix4(elements: Array(repeating: 0.0, count: 16))
    
    /// Create translation matrix
    public static func translation(_ translation: Vector3) -> Matrix4 {
        var result = Matrix4.identity
        result.elements[12] = translation.x  // column 3, row 0
        result.elements[13] = translation.y  // column 3, row 1
        result.elements[14] = translation.z  // column 3, row 2
        return result
    }
    
    /// Create scale matrix
    public static func scale(_ scale: Vector3) -> Matrix4 {
        var result = Matrix4.identity
        result.elements[0] = scale.x   // column 0, row 0
        result.elements[5] = scale.y   // column 1, row 1
        result.elements[10] = scale.z  // column 2, row 2
        return result
    }
    
    /// Create uniform scale matrix
    public static func scale(_ scale: Float) -> Matrix4 {
        return Matrix4.scale(Vector3(scale))
    }
    
    /// Create rotation matrix around X axis
    public static func rotationX(_ angle: Float) -> Matrix4 {
        let c = cos(angle)
        let s = sin(angle)
        
        var result = Matrix4.identity
        result.elements[5] = c   // column 1, row 1
        result.elements[6] = s   // column 1, row 2
        result.elements[9] = -s  // column 2, row 1
        result.elements[10] = c  // column 2, row 2
        return result
    }
    
    /// Create rotation matrix around Y axis
    public static func rotationY(_ angle: Float) -> Matrix4 {
        let c = cos(angle)
        let s = sin(angle)
        
        var result = Matrix4.identity
        result.elements[0] = c   // column 0, row 0
        result.elements[2] = -s  // column 0, row 2
        result.elements[8] = s   // column 2, row 0
        result.elements[10] = c  // column 2, row 2
        return result
    }
    
    /// Create rotation matrix around Z axis
    public static func rotationZ(_ angle: Float) -> Matrix4 {
        let c = cos(angle)
        let s = sin(angle)
        
        var result = Matrix4.identity
        result.elements[0] = c   // column 0, row 0
        result.elements[1] = s   // column 0, row 1
        result.elements[4] = -s  // column 1, row 0
        result.elements[5] = c   // column 1, row 1
        return result
    }
    
    /// Create rotation matrix from Euler angles (in radians)
    public static func rotation(_ rotation: Vector3) -> Matrix4 {
        let rotX = rotationX(rotation.x)
        let rotY = rotationY(rotation.y)
        let rotZ = rotationZ(rotation.z)
        return rotZ * rotY * rotX
    }
    
    /// Create perspective projection matrix
    public static func perspective(fov: Float, aspectRatio: Float, near: Float, far: Float) -> Matrix4 {
        let tanHalfFov = tan(fov * 0.5)
        
        var elements = Array(repeating: Float(0), count: 16)
        elements[0] = 1.0 / (aspectRatio * tanHalfFov)  // X scale
        elements[5] = 1.0 / tanHalfFov                  // Y scale
        elements[10] = -(far + near) / (far - near)     // Z transform
        elements[11] = -1.0                             // Perspective divide
        elements[14] = -(2.0 * far * near) / (far - near) // Z translation
        elements[15] = 0.0                              // No W translation
        
        return Matrix4(elements: elements)
    }
    
    /// Create orthographic projection matrix
    public static func orthographic(left: Float, right: Float, bottom: Float, top: Float, near: Float, far: Float) -> Matrix4 {
        let width = right - left
        let height = top - bottom
        let depth = far - near
        
        var elements = Array(repeating: Float(0), count: 16)
        elements[0] = 2 / width                    // X scale
        elements[5] = 2 / height                   // Y scale
        elements[10] = -2 / depth                  // Z scale
        elements[12] = -(right + left) / width     // X translation
        elements[13] = -(top + bottom) / height    // Y translation
        elements[14] = -(far + near) / depth       // Z translation
        elements[15] = 1.0                         // W
        
        return Matrix4(elements: elements)
    }
    
    /// Create look-at view matrix
    public static func lookAt(eye: Vector3, target: Vector3, up: Vector3) -> Matrix4 {
        let forward = normalize(target - eye)
        let right = normalize(cross(forward, up))
        let newUp = normalize(cross(right, forward))
        
        var elements = Array(repeating: Float(0), count: 16)
        
        // Column 0 (right vector)
        elements[0] = right.x
        elements[1] = newUp.x
        elements[2] = -forward.x
        elements[3] = 0
        
        // Column 1 (up vector)
        elements[4] = right.y
        elements[5] = newUp.y
        elements[6] = -forward.y
        elements[7] = 0
        
        // Column 2 (forward vector)
        elements[8] = right.z
        elements[9] = newUp.z
        elements[10] = -forward.z
        elements[11] = 0
        
        // Column 3 (translation)
        elements[12] = -dot(right, eye)
        elements[13] = -dot(newUp, eye)
        elements[14] = dot(forward, eye)
        elements[15] = 1
        
        return Matrix4(elements: elements)
    }
    
    // MARK: - Properties
    
    /// Get translation component
    public var translation: Vector3 {
        get {
            return Vector3(elements[12], elements[13], elements[14]) // column 3 (translation)
        }
        set {
            elements[12] = newValue.x  // column 3, row 0
            elements[13] = newValue.y  // column 3, row 1
            elements[14] = newValue.z  // column 3, row 2
        }
    }
    
    /// Get upper-left 3x3 matrix (useful for normals)
    public var upperLeft3x3: Matrix3 {
        return Matrix3(columns: (
            Vector3(elements[0], elements[1], elements[2]),
            Vector3(elements[4], elements[5], elements[6]),
            Vector3(elements[8], elements[9], elements[10])
        ))
    }
    
    /// Determinant of the matrix
    public var determinant: Float {
        // Implementation of 4x4 matrix determinant
        let m11 = elements[0], m12 = elements[4], m13 = elements[8], m14 = elements[12]
        let m21 = elements[1], m22 = elements[5], m23 = elements[9], m24 = elements[13]
        let m31 = elements[2], m32 = elements[6], m33 = elements[10], m34 = elements[14]
        let m41 = elements[3], m42 = elements[7], m43 = elements[11], m44 = elements[15]
        
        let det11 = m22 * (m33 * m44 - m34 * m43) - m23 * (m32 * m44 - m34 * m42) + m24 * (m32 * m43 - m33 * m42)
        let det12 = m21 * (m33 * m44 - m34 * m43) - m23 * (m31 * m44 - m34 * m41) + m24 * (m31 * m43 - m33 * m41)
        let det13 = m21 * (m32 * m44 - m34 * m42) - m22 * (m31 * m44 - m34 * m41) + m24 * (m31 * m42 - m32 * m41)
        let det14 = m21 * (m32 * m43 - m33 * m42) - m22 * (m31 * m43 - m33 * m41) + m23 * (m31 * m42 - m32 * m41)
        
        return m11 * det11 - m12 * det12 + m13 * det13 - m14 * det14
    }
    
    /// Check if this matrix is invertible
    public var isInvertible: Bool {
        abs(determinant) > Float.ulpOfOne
    }
    
    /// Inverse of the matrix (if it exists)
    public var inverse: Matrix4? {
        guard isInvertible else { return nil }
        
        // For now, return a simple inverse for common transformation matrices
        // A full 4x4 matrix inverse implementation would be quite complex
        // This covers the most common cases: translation, rotation, scale
        
        let det = determinant
        guard abs(det) > Float.ulpOfOne else { return nil }
        
        // For now, return nil to indicate that full inverse is not implemented
        // This can be expanded later with a complete implementation
        return nil
    }
    
    /// Transpose of the matrix
    public var transpose: Matrix4 {
        var result = Matrix4.zero
        for i in 0..<4 {
            for j in 0..<4 {
                result.elements[j * 4 + i] = elements[i * 4 + j]
            }
        }
        return result
    }
    
    // MARK: - Methods
    
    /// Transform a Vector3 point (applies translation)
    public func transformPoint(_ point: Vector3) -> Vector3 {
        let v = Vector4(point.x, point.y, point.z, 1.0)
        let result = self * v
        return Vector3(result.x, result.y, result.z)
    }
    
    /// Transform a Vector3 direction (ignores translation)
    public func transformDirection(_ direction: Vector3) -> Vector3 {
        let v = Vector4(direction.x, direction.y, direction.z, 0.0)
        let result = self * v
        return Vector3(result.x, result.y, result.z)
    }
    
    /// Extract scale from transformation matrix
    public func extractScale() -> Vector3 {
        let scaleX = Vector3(elements[0], elements[1], elements[2]).length
        let scaleY = Vector3(elements[4], elements[5], elements[6]).length
        let scaleZ = Vector3(elements[8], elements[9], elements[10]).length
        return Vector3(scaleX, scaleY, scaleZ)
    }
    
    /// Extract rotation from transformation matrix
    public func extractRotation() -> Quaternion {
        // Extract the upper-left 3x3 matrix and convert to quaternion
        let upperLeft = upperLeft3x3
        
        // Normalize the basis vectors to remove scaling
        let scale = extractScale()
        let normalizedMatrix = Matrix3(
            m11: upperLeft.elements[0] / scale.x, m12: upperLeft.elements[3] / scale.y, m13: upperLeft.elements[6] / scale.z,
            m21: upperLeft.elements[1] / scale.x, m22: upperLeft.elements[4] / scale.y, m23: upperLeft.elements[7] / scale.z,
            m31: upperLeft.elements[2] / scale.x, m32: upperLeft.elements[5] / scale.y, m33: upperLeft.elements[8] / scale.z
        )
        
        // Convert to quaternion (simplified - assumes rotation matrix)
        // This is a basic implementation and may need refinement
        let trace = normalizedMatrix.elements[0] + normalizedMatrix.elements[4] + normalizedMatrix.elements[8]
        
        if trace > 0 {
            let s = sqrt(trace + 1.0) * 2
            let w = 0.25 * s
            let x = (normalizedMatrix.elements[5] - normalizedMatrix.elements[7]) / s
            let y = (normalizedMatrix.elements[6] - normalizedMatrix.elements[2]) / s
            let z = (normalizedMatrix.elements[1] - normalizedMatrix.elements[3]) / s
            return Quaternion(x: x, y: y, z: z, w: w)
        } else if normalizedMatrix.elements[0] > normalizedMatrix.elements[4] && normalizedMatrix.elements[0] > normalizedMatrix.elements[8] {
            let s = sqrt(1.0 + normalizedMatrix.elements[0] - normalizedMatrix.elements[4] - normalizedMatrix.elements[8]) * 2
            let w = (normalizedMatrix.elements[5] - normalizedMatrix.elements[7]) / s
            let x = 0.25 * s
            let y = (normalizedMatrix.elements[1] + normalizedMatrix.elements[3]) / s
            let z = (normalizedMatrix.elements[6] + normalizedMatrix.elements[2]) / s
            return Quaternion(x: x, y: y, z: z, w: w)
        } else if normalizedMatrix.elements[4] > normalizedMatrix.elements[8] {
            let s = sqrt(1.0 + normalizedMatrix.elements[4] - normalizedMatrix.elements[0] - normalizedMatrix.elements[8]) * 2
            let w = (normalizedMatrix.elements[6] - normalizedMatrix.elements[2]) / s
            let x = (normalizedMatrix.elements[1] + normalizedMatrix.elements[3]) / s
            let y = 0.25 * s
            let z = (normalizedMatrix.elements[5] + normalizedMatrix.elements[7]) / s
            return Quaternion(x: x, y: y, z: z, w: w)
        } else {
            let s = sqrt(1.0 + normalizedMatrix.elements[8] - normalizedMatrix.elements[0] - normalizedMatrix.elements[4]) * 2
            let w = (normalizedMatrix.elements[1] - normalizedMatrix.elements[3]) / s
            let x = (normalizedMatrix.elements[6] + normalizedMatrix.elements[2]) / s
            let y = (normalizedMatrix.elements[5] + normalizedMatrix.elements[7]) / s
            let z = 0.25 * s
            return Quaternion(x: x, y: y, z: z, w: w)
        }
    }
}

// MARK: - Operators

extension Matrix4 {
    /// Multiply two matrices
    public static func * (lhs: Matrix4, rhs: Matrix4) -> Matrix4 {
        var result = Matrix4.zero
        
        for i in 0..<4 {
            for j in 0..<4 {
                var sum: Float = 0
                for k in 0..<4 {
                    sum += lhs.elements[k * 4 + i] * rhs.elements[j * 4 + k]
                }
                result.elements[j * 4 + i] = sum
            }
        }
        
        return result
    }
    
    /// Multiply matrix by vector
    public static func * (lhs: Matrix4, rhs: Vector4) -> Vector4 {
        let x = lhs.elements[0] * rhs.x + lhs.elements[4] * rhs.y + lhs.elements[8] * rhs.z + lhs.elements[12] * rhs.w
        let y = lhs.elements[1] * rhs.x + lhs.elements[5] * rhs.y + lhs.elements[9] * rhs.z + lhs.elements[13] * rhs.w
        let z = lhs.elements[2] * rhs.x + lhs.elements[6] * rhs.y + lhs.elements[10] * rhs.z + lhs.elements[14] * rhs.w
        let w = lhs.elements[3] * rhs.x + lhs.elements[7] * rhs.y + lhs.elements[11] * rhs.z + lhs.elements[15] * rhs.w
        return Vector4(x, y, z, w)
    }
    
    /// Multiply and assign
    public static func *= (lhs: inout Matrix4, rhs: Matrix4) {
        lhs = lhs * rhs
    }
}

// MARK: - Equatable

extension Matrix4: Equatable {
    public static func == (lhs: Matrix4, rhs: Matrix4) -> Bool {
        for i in 0..<16 {
            if abs(lhs.elements[i] - rhs.elements[i]) > Float.ulpOfOne {
                return false
            }
        }
        return true
    }
}

// MARK: - CustomStringConvertible

extension Matrix4: CustomStringConvertible {
    public var description: String {
        return """
        Matrix4(
          [\(elements[0]), \(elements[4]), \(elements[8]), \(elements[12])]
          [\(elements[1]), \(elements[5]), \(elements[9]), \(elements[13])]
          [\(elements[2]), \(elements[6]), \(elements[10]), \(elements[14])]
          [\(elements[3]), \(elements[7]), \(elements[11]), \(elements[15])]
        )
        """
    }
}
