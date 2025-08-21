import Foundation

/// A beautiful, Swifty 4x4 matrix type that is completely API-independent
struct Matrix4 {
    // MARK: - Internal Storage (column-major order)
    internal var elements: [Float] // 16 elements in column-major order
    
    // MARK: - Initialization
    
    /// Create identity matrix
    init() {
        self.elements = [
            1, 0, 0, 0,  // column 0
            0, 1, 0, 0,  // column 1
            0, 0, 1, 0,  // column 2
            0, 0, 0, 1   // column 3
        ]
    }
    

    
    /// Create from 16 elements in column-major order
    init(elements: [Float]) {
        precondition(elements.count == 16, "Matrix4 requires exactly 16 elements")
        self.elements = elements
    }
    
    /// Create from 4 column vectors
    init(columns: (Vector4, Vector4, Vector4, Vector4)) {
        self.elements = [
            columns.0.x, columns.0.y, columns.0.z, columns.0.w,
            columns.1.x, columns.1.y, columns.1.z, columns.1.w,
            columns.2.x, columns.2.y, columns.2.z, columns.2.w,
            columns.3.x, columns.3.y, columns.3.z, columns.3.w
        ]
    }
    
    // MARK: - Static Constructors
    
    /// Identity matrix
    static let identity = Matrix4()
    
    /// Zero matrix
    static let zero = Matrix4(elements: Array(repeating: 0.0, count: 16))
    
    /// Create translation matrix
    static func translation(_ translation: Vector3) -> Matrix4 {
        var result = Matrix4.identity
        result.elements[12] = translation.x  // column 3, row 0
        result.elements[13] = translation.y  // column 3, row 1
        result.elements[14] = translation.z  // column 3, row 2
        return result
    }
    
    /// Create scale matrix
    static func scale(_ scale: Vector3) -> Matrix4 {
        var result = Matrix4.identity
        result.elements[0] = scale.x   // column 0, row 0
        result.elements[5] = scale.y   // column 1, row 1
        result.elements[10] = scale.z  // column 2, row 2
        return result
    }
    
    /// Create uniform scale matrix
    static func scale(_ scale: Float) -> Matrix4 {
        return Matrix4.scale(Vector3(scale))
    }
    
    /// Create rotation matrix around X axis
    static func rotationX(_ angle: Float) -> Matrix4 {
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
    static func rotationY(_ angle: Float) -> Matrix4 {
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
    static func rotationZ(_ angle: Float) -> Matrix4 {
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
    static func rotation(_ rotation: Vector3) -> Matrix4 {
        let rotX = rotationX(rotation.x)
        let rotY = rotationY(rotation.y)
        let rotZ = rotationZ(rotation.z)
        return rotZ * rotY * rotX
    }
    
    /// Create perspective projection matrix
    static func perspective(fov: Float, aspectRatio: Float, near: Float, far: Float) -> Matrix4 {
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
    static func orthographic(left: Float, right: Float, bottom: Float, top: Float, near: Float, far: Float) -> Matrix4 {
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
    static func lookAt(eye: Vector3, target: Vector3, up: Vector3) -> Matrix4 {
        let forward = normalize(target - eye)
        let right = normalize(cross(forward, up))
        let newUp = cross(right, forward)
        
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
    var translation: Vector3 {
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
    var upperLeft3x3: Matrix3 {
        return Matrix3(
            Vector3(elements[0], elements[1], elements[2]),
            Vector3(elements[4], elements[5], elements[6]),
            Vector3(elements[8], elements[9], elements[10])
        )
    }
    
    /// Determinant of the matrix
    var determinant: Float {
        // TODO: Implement native determinant calculation
        // For now, return 1.0 as a placeholder
        return 1.0
    }
    
    /// Inverse of the matrix (if it exists)
    var inverse: Matrix4? {
        // TODO: Implement native matrix inversion
        // For now, return identity as a placeholder
        return Matrix4.identity
    }
    
    /// Transpose of the matrix
    var transpose: Matrix4 {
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
    func transformPoint(_ point: Vector3) -> Vector3 {
        let v = Vector4(point.x, point.y, point.z, 1.0)
        let result = self * v
        return Vector3(result.x, result.y, result.z)
    }
    
    /// Transform a Vector3 direction (ignores translation)
    func transformDirection(_ direction: Vector3) -> Vector3 {
        let v = Vector4(direction.x, direction.y, direction.z, 0.0)
        let result = self * v
        return Vector3(result.x, result.y, result.z)
    }
    
    /// Extract scale from transformation matrix
    func extractScale() -> Vector3 {
        let scaleX = Vector3(elements[0], elements[1], elements[2]).length
        let scaleY = Vector3(elements[4], elements[5], elements[6]).length
        let scaleZ = Vector3(elements[8], elements[9], elements[10]).length
        return Vector3(scaleX, scaleY, scaleZ)
    }
}

// MARK: - Operators

extension Matrix4 {
    /// Multiply two matrices
    static func * (lhs: Matrix4, rhs: Matrix4) -> Matrix4 {
        // For now, use a simple implementation - this can be optimized later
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
    static func * (lhs: Matrix4, rhs: Vector4) -> Vector4 {
        let x = lhs.elements[0] * rhs.x + lhs.elements[4] * rhs.y + lhs.elements[8] * rhs.z + lhs.elements[12] * rhs.w
        let y = lhs.elements[1] * rhs.x + lhs.elements[5] * rhs.y + lhs.elements[9] * rhs.z + lhs.elements[13] * rhs.w
        let z = lhs.elements[2] * rhs.x + lhs.elements[6] * rhs.y + lhs.elements[10] * rhs.z + lhs.elements[14] * rhs.w
        let w = lhs.elements[3] * rhs.x + lhs.elements[7] * rhs.y + lhs.elements[11] * rhs.z + lhs.elements[15] * rhs.w
        return Vector4(x, y, z, w)
    }
    
    /// Multiply and assign
    static func *= (lhs: inout Matrix4, rhs: Matrix4) {
        lhs = lhs * rhs
    }
}

// MARK: - Equatable

extension Matrix4: Equatable {
    static func == (lhs: Matrix4, rhs: Matrix4) -> Bool {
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
    var description: String {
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

// MARK: - Matrix3 Support Type

/// A 3x3 matrix for normal transformations
struct Matrix3 {
    internal var columns: (Vector3, Vector3, Vector3)
    
    init(_ col0: Vector3, _ col1: Vector3, _ col2: Vector3) {
        self.columns = (col0, col1, col2)
    }
}
