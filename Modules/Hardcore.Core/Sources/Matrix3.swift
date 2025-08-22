import Foundation

/// A 3x3 matrix for normal transformations, rotations, and 2D transformations.
/// Provides common matrix operations including multiplication, inversion, and utility functions.
public struct Matrix3: Sendable, Codable {
    // MARK: - Internal Storage (column-major order)
    
    /// Matrix elements stored in column-major order
    public var elements: [Float] // 9 elements in column-major order
    
    // MARK: - Initialization
    
    /// Create identity matrix
    public init() {
        self.elements = [
            1, 0, 0,  // column 0
            0, 1, 0,  // column 1
            0, 0, 1   // column 2
        ]
    }
    
    /// Create from 9 elements in column-major order
    public init(elements: [Float]) {
        precondition(elements.count == 9, "Matrix3 requires exactly 9 elements")
        self.elements = elements
    }
    
    /// Create from 3 column vectors
    public init(columns: (Vector3, Vector3, Vector3)) {
        self.elements = [
            columns.0.x, columns.0.y, columns.0.z,  // column 0
            columns.1.x, columns.1.y, columns.1.z,  // column 1
            columns.2.x, columns.2.y, columns.2.z   // column 2
        ]
    }
    
    /// Create from individual elements (row-major for convenience)
    public init(m11: Float, m12: Float, m13: Float,
                m21: Float, m22: Float, m23: Float,
                m31: Float, m32: Float, m33: Float) {
        // Convert from row-major to column-major
        self.elements = [
            m11, m21, m31,  // column 0
            m12, m22, m32,  // column 1
            m13, m23, m33   // column 2
        ]
    }
    
    // MARK: - Static Constructors
    
    /// Identity matrix
    public static let identity = Matrix3()
    
    /// Zero matrix
    public static let zero = Matrix3(elements: Array(repeating: 0.0, count: 9))
    
    /// Create rotation matrix around Z axis (2D rotation)
    public static func rotationZ(_ angle: Float) -> Matrix3 {
        let c = cos(angle)
        let s = sin(angle)
        
        return Matrix3(
            m11: c,  m12: -s, m13: 0,
            m21: s,  m22: c,  m23: 0,
            m31: 0,  m32: 0,  m33: 1
        )
    }
    
    /// Create scale matrix
    public static func scale(_ scale: Vector2) -> Matrix3 {
        Matrix3(
            m11: scale.x, m12: 0,      m13: 0,
            m21: 0,      m22: scale.y, m23: 0,
            m31: 0,      m32: 0,      m33: 1
        )
    }
    
    /// Create uniform scale matrix
    public static func scale(_ scale: Float) -> Matrix3 {
        Matrix3.scale(Vector2(scale, scale))
    }
    
    /// Create translation matrix (2D translation)
    public static func translation(_ translation: Vector2) -> Matrix3 {
        Matrix3(
            m11: 1, m12: 0, m13: translation.x,
            m21: 0, m22: 1, m23: translation.y,
            m31: 0, m32: 0, m33: 1
        )
    }
    
    // MARK: - Properties
    
    /// Get the determinant of this matrix
    public var determinant: Float {
        let m11 = elements[0], m12 = elements[3], m13 = elements[6]
        let m21 = elements[1], m22 = elements[4], m23 = elements[7]
        let m31 = elements[2], m32 = elements[5], m33 = elements[8]
        
        return m11 * (m22 * m33 - m23 * m32) -
               m12 * (m21 * m33 - m23 * m31) +
               m13 * (m21 * m32 - m22 * m31)
    }
    
    /// Check if this matrix is invertible
    public var isInvertible: Bool {
        abs(determinant) > Float.ulpOfOne
    }
    
    /// Get the transpose of this matrix
    public var transpose: Matrix3 {
        Matrix3(
            m11: elements[0], m12: elements[1], m13: elements[2],
            m21: elements[3], m22: elements[4], m23: elements[5],
            m31: elements[6], m32: elements[7], m33: elements[8]
        )
    }
    
    /// Get the inverse of this matrix (if invertible)
    public var inverse: Matrix3? {
        guard isInvertible else { return nil }
        
        let det = determinant
        let invDet = 1.0 / det
        
        let m11 = elements[0], m12 = elements[3], m13 = elements[6]
        let m21 = elements[1], m22 = elements[4], m23 = elements[7]
        let m31 = elements[2], m32 = elements[5], m33 = elements[8]
        
        let inv11 = (m22 * m33 - m23 * m32) * invDet
        let inv12 = (m13 * m32 - m12 * m33) * invDet
        let inv13 = (m12 * m23 - m13 * m22) * invDet
        
        let inv21 = (m23 * m31 - m21 * m33) * invDet
        let inv22 = (m11 * m33 - m13 * m31) * invDet
        let inv23 = (m13 * m21 - m11 * m23) * invDet
        
        let inv31 = (m21 * m32 - m22 * m31) * invDet
        let inv32 = (m12 * m31 - m11 * m32) * invDet
        let inv33 = (m11 * m22 - m12 * m21) * invDet
        
        return Matrix3(
            m11: inv11, m12: inv12, m13: inv13,
            m21: inv21, m22: inv22, m23: inv23,
            m31: inv31, m32: inv32, m33: inv33
        )
    }
    
    // MARK: - Matrix Operations
    
    /// Transform a 2D point by this matrix
    public func transformPoint(_ point: Vector2) -> Vector2 {
        let x = elements[0] * point.x + elements[3] * point.y + elements[6]
        let y = elements[1] * point.x + elements[4] * point.y + elements[7]
        return Vector2(x, y)
    }
    
    /// Transform a 2D direction by this matrix (ignores translation)
    public func transformDirection(_ direction: Vector2) -> Vector2 {
        let x = elements[0] * direction.x + elements[3] * direction.y
        let y = elements[1] * direction.x + elements[4] * direction.y
        return Vector2(x, y)
    }
    
    /// Transform a 3D vector by this matrix
    public func transformVector(_ vector: Vector3) -> Vector3 {
        let x = elements[0] * vector.x + elements[3] * vector.y + elements[6] * vector.z
        let y = elements[1] * vector.x + elements[4] * vector.y + elements[7] * vector.z
        let z = elements[2] * vector.x + elements[5] * vector.y + elements[8] * vector.z
        return Vector3(x, y, z)
    }
}

// MARK: - Operators

extension Matrix3 {
    /// Multiply two matrices
    public static func * (lhs: Matrix3, rhs: Matrix3) -> Matrix3 {
        var result = Array(repeating: Float(0), count: 9)
        
        for i in 0..<3 {
            for j in 0..<3 {
                for k in 0..<3 {
                    result[i * 3 + j] += lhs.elements[i * 3 + k] * rhs.elements[k * 3 + j]
                }
            }
        }
        
        return Matrix3(elements: result)
    }
    
    /// Multiply matrix by vector
    public static func * (lhs: Matrix3, rhs: Vector3) -> Vector3 {
        lhs.transformVector(rhs)
    }
    
    /// Multiply matrix by 2D point
    public static func * (lhs: Matrix3, rhs: Vector2) -> Vector2 {
        lhs.transformPoint(rhs)
    }
    
    /// Multiply and assign
    public static func *= (lhs: inout Matrix3, rhs: Matrix3) {
        lhs = lhs * rhs
    }
}

// MARK: - Equatable

extension Matrix3: Equatable {
    public static func == (lhs: Matrix3, rhs: Matrix3) -> Bool {
        for i in 0..<9 {
            if abs(lhs.elements[i] - rhs.elements[i]) >= Float.ulpOfOne {
                return false
            }
        }
        return true
    }
}

// MARK: - CustomStringConvertible

extension Matrix3: CustomStringConvertible {
    public var description: String {
        let m11 = elements[0], m12 = elements[3], m13 = elements[6]
        let m21 = elements[1], m22 = elements[4], m23 = elements[7]
        let m31 = elements[2], m32 = elements[5], m33 = elements[8]
        
        return """
        Matrix3(
            [\(m11), \(m12), \(m13)]
            [\(m21), \(m22), \(m23)]
            [\(m31), \(m32), \(m33)]
        )
        """
    }
}
