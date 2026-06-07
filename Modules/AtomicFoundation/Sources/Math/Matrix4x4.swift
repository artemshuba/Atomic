//
//  Matrix4x4.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import simd

/// Row-major 4x4 matrix used with column vectors (`Matrix4x4 * Vector4`).
///
/// Engine transform convention:
/// - vectors are multiplied as column vectors on the right side of the matrix;
/// - translation lives in the last column: `m[3]`, `m[7]`, `m[11]`;
/// - local model transform composition is `T * Rz * Ry * Rx * S`;
/// - camera/world forward is local `-Z`, right is local `+X`, up is local `+Y`;
/// - upload to Metal uses `simd_float4x4(rows:)` to preserve this layout.
public struct Matrix4x4: Sendable {
    public var m: [Float] = Array(repeating: 0, count: 16)
    
    public init(_ m: [Float]) {
        precondition(m.count == 16)
        self.m = m
    }
    
    public static func identity() -> Matrix4x4 {
        Matrix4x4([
            1,0,0,0,
            0,1,0,0,
            0,0,1,0,
            0,0,0,1
        ])
    }
    
    public static func translation(_ t: Vector3) -> Matrix4x4 {
        var r = identity()
        r.m[3]  = t.x
        r.m[7]  = t.y
        r.m[11] = t.z
        return r
    }
    
    public static func scale(_ s: Vector3) -> Matrix4x4 {
        Matrix4x4([
            s.x,0,0,0,
            0,s.y,0,0,
            0,0,s.z,0,
            0,0,0,1
        ])
    }
    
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
    
    public static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> Matrix4x4 {
        let f = 1 / tan(fovY * 0.5)
        return Matrix4x4([
            f/aspect, 0,  0,                         0,
            0,        f,  0,                         0,
            0,        0,  far/(near - far),          (far*near)/(near - far),
            0,        0,  -1,                        0
        ])
    }
    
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
    
    public static func *(lhs: Matrix4x4, rhs: Matrix4x4) -> Matrix4x4 {
        var result = Array(repeating: Float(0), count: 16)
        for row in 0..<4 {
            for col in 0..<4 {
                var sum: Float = 0
                for k in 0..<4 {
                    sum += lhs.m[row*4 + k] * rhs.m[k*4 + col]
                }
                result[row*4 + col] = sum
            }
        }
        return Matrix4x4(result)
    }

    public static func *(lhs: Matrix4x4, rhs: Vector4) -> Vector4 {
        let x = lhs.m[0]*rhs.x  + lhs.m[1]*rhs.y  + lhs.m[2]*rhs.z  + lhs.m[3]*rhs.w
        let y = lhs.m[4]*rhs.x  + lhs.m[5]*rhs.y  + lhs.m[6]*rhs.z  + lhs.m[7]*rhs.w
        let z = lhs.m[8]*rhs.x  + lhs.m[9]*rhs.y  + lhs.m[10]*rhs.z + lhs.m[11]*rhs.w
        let w = lhs.m[12]*rhs.x + lhs.m[13]*rhs.y + lhs.m[14]*rhs.z + lhs.m[15]*rhs.w
        return Vector4(x, y, z, w)
    }
    public var inverse: Matrix4x4 {
        let matrix = simd_float4x4(rows: [
            SIMD4<Float>(m[0],  m[1],  m[2],  m[3]),
            SIMD4<Float>(m[4],  m[5],  m[6],  m[7]),
            SIMD4<Float>(m[8],  m[9],  m[10], m[11]),
            SIMD4<Float>(m[12], m[13], m[14], m[15])
        ])
        let inverted = matrix.inverse
        let rows = inverted.transpose.columns

        return Matrix4x4([
            rows.0.x, rows.0.y, rows.0.z, rows.0.w,
            rows.1.x, rows.1.y, rows.1.z, rows.1.w,
            rows.2.x, rows.2.y, rows.2.z, rows.2.w,
            rows.3.x, rows.3.y, rows.3.z, rows.3.w
        ])
    }

    var normalMatrix: simd_float3x3 {
        let linearTransform = simd_float3x3(rows: [
            SIMD3<Float>(m[0], m[1], m[2]),
            SIMD3<Float>(m[4], m[5], m[6]),
            SIMD3<Float>(m[8], m[9], m[10])
        ])

        let determinant = simd_determinant(linearTransform)
        guard determinant.isFinite, abs(determinant) > 0.000001 else {
            return matrix_identity_float3x3
        }

        return linearTransform.inverse.transpose
    }
}
