//
//  Matrix4x4.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import simd

/// Row-major 4x4 matrix used with column vectors (`Matrix4x4 * Vector4`).
///
/// Transform convention:
/// - vectors are multiplied as column vectors on the right side of the matrix;
/// - translation lives in the last column: `m[3]`, `m[7]`, `m[11]`;
/// - local model transform composition is `T * Rz * Ry * Rx * S`;
/// - camera/world forward is local `-Z`, right is local `+X`, up is local `+Y`;
/// - upload to Metal uses `simd_float4x4(rows:)` to preserve this layout.
public struct Matrix4x4: Sendable {
    private var storage: simd_float4x4

    /// Compatibility row-major view. Prefer indexed access (`matrix[index]` or
    /// `matrix[row, column]`) on hot paths; this array view exists for source compatibility.
    public var m: [Float] {
        get {
            [
                self[0], self[1], self[2], self[3],
                self[4], self[5], self[6], self[7],
                self[8], self[9], self[10], self[11],
                self[12], self[13], self[14], self[15]
            ]
        }
        set {
            self = Matrix4x4(newValue)
        }
    }

    var simdMatrix: simd_float4x4 {
        storage
    }
    
    /// Creates a matrix from 16 row-major values.
    public init(_ m: [Float]) {
        precondition(m.count == 16)
        self.storage = simd_float4x4(rows: [
            SIMD4<Float>(m[0], m[1], m[2], m[3]),
            SIMD4<Float>(m[4], m[5], m[6], m[7]),
            SIMD4<Float>(m[8], m[9], m[10], m[11]),
            SIMD4<Float>(m[12], m[13], m[14], m[15])
        ])
    }

    private init(storage: simd_float4x4) {
        self.storage = storage
    }

    /// Accesses a row-major element by flat index in `0..<16`.
    public subscript(index: Int) -> Float {
        get {
            precondition((0..<16).contains(index))
            return self[index / 4, index % 4]
        }
        set {
            precondition((0..<16).contains(index))
            self[index / 4, index % 4] = newValue
        }
    }

    /// Accesses a matrix element by row and column.
    public subscript(row: Int, column: Int) -> Float {
        get {
            precondition((0..<4).contains(row))
            precondition((0..<4).contains(column))
            return storage[column][row]
        }
        set {
            precondition((0..<4).contains(row))
            precondition((0..<4).contains(column))
            storage[column][row] = newValue
        }
    }
    
    /// Returns the identity matrix.
    public static func identity() -> Matrix4x4 {
        Matrix4x4([
            1,0,0,0,
            0,1,0,0,
            0,0,1,0,
            0,0,0,1
        ])
    }
    
    /// Returns a translation matrix.
    public static func translation(_ t: Vector3) -> Matrix4x4 {
        var r = identity()
        r[3] = t.x
        r[7] = t.y
        r[11] = t.z
        return r
    }
    
    /// Returns a non-uniform scale matrix.
    public static func scale(_ s: Vector3) -> Matrix4x4 {
        Matrix4x4([
            s.x,0,0,0,
            0,s.y,0,0,
            0,0,s.z,0,
            0,0,0,1
        ])
    }
    
    /// Returns a rotation matrix around the X axis.
    public static func rotationX(_ angle: Float) -> Matrix4x4 {
        let c = cos(angle)
        let s = sin(angle)
        return Matrix4x4([
            1, 0,  0, 0,
            0, c, -s, 0,
            0, s,  c, 0,
            0, 0,  0, 1
        ])
    }
    
    /// Returns a rotation matrix around the Y axis.
    public static func rotationY(_ angle: Float) -> Matrix4x4 {
        let c = cos(angle)
        let s = sin(angle)
        return Matrix4x4([
            c,0,s,0,
            0,1,0,0,
            -s,0,c,0,
            0,0,0,1
        ])
    }
    
    /// Returns a rotation matrix around the Z axis.
    public static func rotationZ(_ angle: Float) -> Matrix4x4 {
        let c = cos(angle)
        let s = sin(angle)
        return Matrix4x4([
            c, -s, 0, 0,
            s,  c, 0, 0,
            0,  0, 1, 0,
            0,  0, 0, 1
        ])
    }
    
    /// Returns a right-handed perspective projection matrix.
    public static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> Matrix4x4 {
        let f = 1 / tan(fovY * 0.5)
        return Matrix4x4([
            f/aspect, 0,  0,                         0,
            0,        f,  0,                         0,
            0,        0,  far/(near - far),          (far*near)/(near - far),
            0,        0,  -1,                        0
        ])
    }
    
    /// Returns a view matrix looking from `eye` toward `target`.
    public static func lookAt(eye: Vector3, target: Vector3, up: Vector3) -> Matrix4x4 {
        let f = (target - eye).normalized()
        let s = Vector3.cross(f, up.normalized()).normalized()
        let u = Vector3.cross(s, f)
        return Matrix4x4([
            s.x,  s.y,  s.z, -Vector3.dot(s, eye),
            u.x,  u.y,  u.z, -Vector3.dot(u, eye),
           -f.x, -f.y, -f.z,  Vector3.dot(f, eye),
            0,    0,    0,    1
        ])
    }
    
    /// Multiplies two matrices.
    public static func *(lhs: Matrix4x4, rhs: Matrix4x4) -> Matrix4x4 {
        Matrix4x4(storage: lhs.storage * rhs.storage)
    }

    /// Transforms a column vector by a matrix.
    public static func *(lhs: Matrix4x4, rhs: Vector4) -> Vector4 {
        let result = lhs.storage * SIMD4<Float>(rhs.x, rhs.y, rhs.z, rhs.w)
        return Vector4(result.x, result.y, result.z, result.w)
    }

    /// Matrix inverse.
    public var inverse: Matrix4x4 {
        Matrix4x4(storage: storage.inverse)
    }

    var normalMatrix: simd_float3x3 {
        let linearTransform = simd_float3x3(rows: [
            SIMD3<Float>(self[0, 0], self[0, 1], self[0, 2]),
            SIMD3<Float>(self[1, 0], self[1, 1], self[1, 2]),
            SIMD3<Float>(self[2, 0], self[2, 1], self[2, 2])
        ])

        let determinant = simd_determinant(linearTransform)
        guard determinant.isFinite, abs(determinant) > 0.000001 else {
            return matrix_identity_float3x3
        }

        return linearTransform.inverse.transpose
    }
}
