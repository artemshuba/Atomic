//
//  MathConventionsTests.swift
//  DemoAppTests
//
//  Created by Artem Shuba on 31/08/2025.
//

import Testing
import simd
@testable import HardcoreEngine

@Suite("Math & GPU Conventions")
struct MathConventionsTests {

    let eps: Float = 1e-4

    // MARK: - helpers

    @discardableResult
    private func approx(_ a: Float, _ b: Float, _ tol: Float? = nil) -> Bool {
        abs(a - b) <= (tol ?? eps)
    }

    private func toSIMD(_ m: Matrix4x4) -> simd_float4x4 {
        // row-major → column-major
        let rows = simd_float4x4(rows: [
            SIMD4(m.m[0],  m.m[1],  m.m[2],  m.m[3]),
            SIMD4(m.m[4],  m.m[5],  m.m[6],  m.m[7]),
            SIMD4(m.m[8],  m.m[9],  m.m[10], m.m[11]),
            SIMD4(m.m[12], m.m[13], m.m[14], m.m[15]),
        ])
        return rows.transpose
    }

    // MARK: - Row-major basics

    @Test("Identity is row-major")
    func identityRowMajor() {
        let I = Matrix4x4.identity().m
        #expect(I.count == 16)
        #expect(I[0] == 1 && I[5] == 1 && I[10] == 1 && I[15] == 1)
        #expect(I[1] == 0 && I[2] == 0 && I[3] == 0)
        #expect(I[4] == 0 && I[6] == 0 && I[7] == 0)
        #expect(I[8] == 0 && I[9] == 0 && I[11] == 0)
        #expect(I[12] == 0 && I[13] == 0 && I[14] == 0)
    }

    @Test("Translation places t in last column (row-major indices 3,7,11)")
    func translationRowMajor() {
        let T = Matrix4x4.translation(Vector3(10, 20, 30)).m
        #expect(T[3] == 10)
        #expect(T[7] == 20)
        #expect(T[11] == 30)
        #expect(T[0] == 1 && T[5] == 1 && T[10] == 1 && T[15] == 1)
    }

    @Test("Matrix * Vector (row-major)")
    func matTimesVecRowMajor() {
        let T = Matrix4x4.translation(Vector3(10, 20, 30))
        let v = Vector4(1, 2, 3, 1)
        let r = T * v
        #expect(r.x == 11 && r.y == 22 && r.z == 33 && r.w == 1)
    }

    // MARK: - Rotations / handedness

    @Test("RotationY +90° sends (1,0,0) → (0,0,-1) in right-handed system")
    func rotationYRightHanded() {
        let R = Matrix4x4.rotationY(.pi/2)
        let v = Vector4(1, 0, 0, 1)
        let r = R * v
        #expect(approx(r.x, 0))
        #expect(approx(r.y, 0))
        #expect(approx(r.z, -1))
        #expect(approx(r.w, 1))
    }

    // MARK: - Perspective & LookAt (RH, depth 0..1)

    @Test("Perspective entries match RH_ZO formula")
    func perspectiveEntries() {
        let near: Float = 0.01, far: Float = 100, fov: Float = .pi/3, aspect: Float = 16.0/9.0
        let P = Matrix4x4.perspective(fovY: fov, aspect: aspect, near: near, far: far).m
        let f = 1.0 / tan(fov * 0.5)
        #expect(approx(P[0], f/aspect))
        #expect(approx(P[5], f))
        #expect(approx(P[10], far/(near - far)))
        #expect(P[11] == -1)
        #expect(approx(P[14], (far*near)/(near - far)))
        #expect(P[15] == 0)
    }

    @Test("LookAt from (0,0,-3) to origin points forward ≈ +Z")
    func lookAtFacingOrigin() {
        let V = Matrix4x4.lookAt(eye: Vector3(0,0,-3),
                                 target: Vector3(0,0,0),
                                 up: Vector3(0,1,0)).m
        // В row-major третья колонка = -forward → ожидаем (0,0,-1)
        #expect(approx(V[2],  0))
        #expect(approx(V[6],  0))
        #expect(approx(V[10], -1))
    }

    // MARK: - CPU→GPU convention (transpose each, multiply as P*V*M)

    @Test("toSIMD(P) * toSIMD(V) == toSIMD(V * P)")
    func compositionOrderWithTranspose() {
        let cam = Camera()
        cam.position = Vector3(0,0,-3)
        cam.rotation = Vector3(0,0,0)  // Looking forward
        cam.aspect   = 16.0/9.0

        let Prow = cam.projection
        let Vrow = cam.view

        let lhs = toSIMD(Prow) * toSIMD(Vrow)   // P_col * V_col
        let rhs = toSIMD(Vrow * Prow)           // transpose(P*V) with reversed order inside
        // сравним все элементы
        for r in 0..<4 {
            for c in 0..<4 {
                #expect( approx(lhs[r, c], rhs[r, c]) )
            }
        }
    }

    @Test("Clip.w != 0 for triangle vertex with default camera")
    func clipWNotZero() {
        let cam = Camera()
        cam.position = Vector3(0,0,-3)
        cam.rotation = Vector3(0,0,0)  // Looking forward
        cam.aspect   = 16.0/9.0

        let P = toSIMD(cam.projection)
        let V = toSIMD(cam.view)
        let M = toSIMD(.identity())

        let vp = P * V
        let p = SIMD4<Float>(0, 1, 0, 1)
        let clip = (vp * M) * p

        #expect(clip.w != 0)
        // просто sanity: x/w и y/w не улетают далеко
        #expect(abs(clip.x/clip.w) <= 2)
        #expect(abs(clip.y/clip.w) <= 2)
    }
}
