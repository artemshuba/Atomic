//
//  Math.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//

import simd

extension float4x4 {
    static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> float4x4 {
        let f = 1 / tanf(fovY * 0.5)
        let nf = 1 / (near - far)
        return float4x4(SIMD4<Float>(f/aspect, 0, 0, 0),
                        SIMD4<Float>(0, f, 0, 0),
                        SIMD4<Float>(0, 0, (far+near)*nf, -1),
                        SIMD4<Float>(0, 0, (2*far*near)*nf, 0))
    }
    static func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> float4x4 {
        let f = normalize(center - eye)
        let s = normalize(cross(f, up))
        let u = cross(s, f)
        var m = float4x4(SIMD4<Float>( s.x, u.x, -f.x, 0),
                         SIMD4<Float>( s.y, u.y, -f.y, 0),
                         SIMD4<Float>( s.z, u.z, -f.z, 0),
                         SIMD4<Float>( 0,   0,    0,   1))
        m.columns.3 = SIMD4<Float>(-dot(s, eye), -dot(u, eye), dot(f, eye), 1)
        return m
    }
    static func rotationY(_ a: Float) -> float4x4 {
        let c = cos(a), s = sin(a)
        return float4x4(SIMD4<Float>( c,0, s,0),
                        SIMD4<Float>( 0,1, 0,0),
                        SIMD4<Float>(-s,0, c,0),
                        SIMD4<Float>( 0,0, 0,1))
    }
    
    static func rotationZ(_ a: Float) -> float4x4 {
        let c = cos(a), s = sin(a)
        return float4x4(SIMD4<Float>( c,-s,0,0),
                        SIMD4<Float>( s, c,0,0),
                        SIMD4<Float>( 0, 0,1,0),
                        SIMD4<Float>( 0, 0,0,1))
    }
    static func translation(_ t: SIMD3<Float>) -> float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(t, 1); return m
    }
    
    static func scale(_ s: Float) -> float4x4 {
        return float4x4(SIMD4<Float>(s, 0, 0, 0),
                        SIMD4<Float>(0, s, 0, 0),
                        SIMD4<Float>(0, 0, s, 0),
                        SIMD4<Float>(0, 0, 0, 1))
    }
    
    static func scale(_ x: Float, _ y: Float, _ z: Float) -> float4x4 {
        return float4x4(SIMD4<Float>(x, 0, 0, 0),
                        SIMD4<Float>(0, y, 0, 0),
                        SIMD4<Float>(0, 0, z, 0),
                        SIMD4<Float>(0, 0, 0, 1))
    }
    
    static func rotationX(_ a: Float) -> float4x4 {
        let c = cos(a), s = sin(a)
        return float4x4(SIMD4<Float>(1, 0, 0, 0),
                        SIMD4<Float>(0, c,-s, 0),
                        SIMD4<Float>(0, s, c, 0),
                        SIMD4<Float>(0, 0, 0, 1))
    }
    var upperLeft3x3: float3x3 {
        float3x3(columns:(SIMD3<Float>(columns.0.x, columns.0.y, columns.0.z),
                          SIMD3<Float>(columns.1.x, columns.1.y, columns.1.z),
                          SIMD3<Float>(columns.2.x, columns.2.y, columns.2.z)))
    }
}

struct Uniforms {
    var mvp: simd_float4x4
    var normalMatrix: simd_float3x3
    var lightDir: SIMD3<Float>  // world-space, normalized
    var baseColor: SIMD3<Float>
    var pad: Float = 0
}
