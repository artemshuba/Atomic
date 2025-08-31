//
//  Matrix4x4.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public struct Matrix4x4 {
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
            0,        0,  far/(near - far),         -1,
            0,        0,  (far*near)/(near - far),   0
        ])
    }
    
    public static func lookAt(eye: Vector3, target: Vector3, up: Vector3) -> Matrix4x4 {
        let f = (target - eye).normalized()
        let s = Vector3.cross(f, up.normalized()).normalized()
        let u = Vector3.cross(s, f)
        return Matrix4x4([
            s.x,  u.x, -f.x, 0,
            s.y,  u.y, -f.y, 0,
            s.z,  u.z, -f.z, 0,
           -Vector3.dot(s, eye), -Vector3.dot(u, eye), Vector3.dot(f, eye), 1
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
}
