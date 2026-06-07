import XCTest
@testable import AtomicFoundation
import simd

final class MathTests: XCTestCase {
    
    // MARK: - Matrix4x4 Tests
    
    func testIdentityMatrix() {
        let m = Matrix4x4.identity()
        // Check diagonal
        XCTAssertEqual(m.m[0], 1)
        XCTAssertEqual(m.m[5], 1)
        XCTAssertEqual(m.m[10], 1)
        XCTAssertEqual(m.m[15], 1)
        // Check off-diagonal (sample)
        XCTAssertEqual(m.m[1], 0)
        XCTAssertEqual(m.m[4], 0)
    }
    
    func testTranslationMatrix() {
        let t = Vector3(10, 20, 30)
        let m = Matrix4x4.translation(t)
        
        // Check translation components (Row-Major: m[12], m[13], m[14])
        // Wait, let's verify if our Matrix4x4 is Row-Major or Column-Major storage.
        // The implementation says:
        // r.m[3] = t.x, r.m[7] = t.y, r.m[11] = t.z
        // This puts translation in the last column of the first 3 rows?
        // No, indices 3, 7, 11 are the last elements of rows 0, 1, 2.
        // So this is a ROW-MAJOR storage where translation is in the last column.
        // Or it is a COLUMN-MAJOR storage where translation is in the last row?
        // Let's assume Row-Major for now based on previous findings.
        
        XCTAssertEqual(m.m[3], 10)
        XCTAssertEqual(m.m[7], 20)
        XCTAssertEqual(m.m[11], 30)
        
        // Verify multiplication with vector
        // If Row-Major: v' = v * M (row vector * matrix) OR v' = M * v (matrix * column vector)
        // Our Matrix4x4.*(Matrix, Vector4) implementation:
        // x = m[0]*x + m[1]*y + m[2]*z + m[3]*w
        // This corresponds to Row-Vector * Matrix if the matrix is stored Row-Major?
        // No, this looks like standard Matrix * ColumnVector multiplication:
        // [ m0 m1 m2 m3 ]   [ x ]
        // [ m4 m5 m6 m7 ] * [ y ]
        // ...               [ z ]
        //                   [ w ]
        // Result x = m0*x + m1*y + m2*z + m3*w
        
        let v = Vector4(0, 0, 0, 1)
        let result = m * v
        XCTAssertEqual(result.x, 10)
        XCTAssertEqual(result.y, 20)
        XCTAssertEqual(result.z, 30)
        XCTAssertEqual(result.w, 1)
    }

    func testInverseUsesRowMajorConvention() {
        let transform = Matrix4x4.translation(Vector3(10, 20, 30)) * Matrix4x4.rotationY(.pi / 2)
        let inverse = transform.inverse

        let identity = transform * inverse
        XCTAssertEqual(identity.m[0], 1, accuracy: 0.001)
        XCTAssertEqual(identity.m[5], 1, accuracy: 0.001)
        XCTAssertEqual(identity.m[10], 1, accuracy: 0.001)
        XCTAssertEqual(identity.m[15], 1, accuracy: 0.001)

        let translatedOrigin = Matrix4x4.translation(Vector3(10, 20, 30)).inverse * Vector4(10, 20, 30, 1)
        XCTAssertEqual(translatedOrigin.x, 0, accuracy: 0.001)
        XCTAssertEqual(translatedOrigin.y, 0, accuracy: 0.001)
        XCTAssertEqual(translatedOrigin.z, 0, accuracy: 0.001)
        XCTAssertEqual(translatedOrigin.w, 1, accuracy: 0.001)
    }
    
    func testPerspectiveMatrix() {
        let fov: Float = 90 * .pi / 180
        let aspect: Float = 1.0
        let near: Float = 0.1
        let far: Float = 100.0
        
        let m = Matrix4x4.perspective(fovY: fov, aspect: aspect, near: near, far: far)
        
        // Project a point at (0, 0, -5)
        // In Camera space, -Z is forward.
        let p = Vector4(0, 0, -5, 1)
        let projected = m * p
        
        // Perspective divide
        let ndc = Vector3(projected.x / projected.w, projected.y / projected.w, projected.z / projected.w)
        
        // X and Y should be 0 (center)
        XCTAssertEqual(ndc.x, 0, accuracy: 0.001)
        XCTAssertEqual(ndc.y, 0, accuracy: 0.001)
        
        // Z should be in [0, 1] for Metal
        // Our perspective matrix maps near (-0.1) to 0 and far (-100) to 1?
        // Let's check the formula used.
        // m[10] = far / (near - far)
        // m[11] = (far * near) / (near - far)
        // m[14] = -1
        // z_clip = m[10] * z_eye + m[11] * w_eye
        // w_clip = m[14] * z_eye = -z_eye
        // z_ndc = z_clip / w_clip
        
        // For z_eye = -near = -0.1
        // z_clip = (far/(near-far)) * (-near) + (far*near)/(near-far)
        //        = (-far*near + far*near) / (near-far) = 0
        // w_clip = -(-near) = near
        // z_ndc = 0 / near = 0. Correct.
        
        // For z_eye = -far = -100
        // z_clip = (far/(near-far)) * (-far) + (far*near)/(near-far)
        //        = (-far*far + far*near) / (near-far)
        //        = far * (near - far) / (near - far)
        //        = far
        // w_clip = -(-far) = far
        // z_ndc = far / far = 1. Correct.
        
        // So for z_eye = -5
        // Should be between 0 and 1.
        XCTAssertGreaterThan(ndc.z, 0)
        XCTAssertLessThan(ndc.z, 1)
    }

    func testLookAtUsesRowMajorColumnVectorConvention() {
        let view = Matrix4x4.lookAt(
            eye: Vector3(0, 0, 5),
            target: Vector3(0, 0, 4),
            up: Vector3(0, 1, 0)
        )

        let cameraOrigin = view * Vector4(0, 0, 5, 1)
        XCTAssertEqual(cameraOrigin.x, 0, accuracy: 0.001)
        XCTAssertEqual(cameraOrigin.y, 0, accuracy: 0.001)
        XCTAssertEqual(cameraOrigin.z, 0, accuracy: 0.001)
        XCTAssertEqual(cameraOrigin.w, 1, accuracy: 0.001)

        let pointInFront = view * Vector4(0, 0, 4, 1)
        XCTAssertEqual(pointInFront.z, -1, accuracy: 0.001)
    }

    @MainActor
    func testCameraComponentDefaultViewLooksDownNegativeZ() {
        let node = Node(name: "Camera")
        let camera = CameraComponent()
        node.addComponent(camera)

        let pointInFront = camera.viewMatrix * Vector4(0, 0, -1, 1)
        let pointBehind = camera.viewMatrix * Vector4(0, 0, 1, 1)

        XCTAssertEqual(pointInFront.z, -1, accuracy: 0.001)
        XCTAssertEqual(pointBehind.z, 1, accuracy: 0.001)
    }
    
    func testMatrixMultiplicationOrder() {
        // T * R vs R * T
        let t = Matrix4x4.translation(Vector3(10, 0, 0))
        let r = Matrix4x4.rotationZ(.pi / 2) // 90 deg
        
        // T * R: Translate then Rotate? Or Rotate then Translate?
        // If v' = M * v
        // v' = (T * R) * v = T * (R * v) -> Rotate first, then Translate.
        // v' = (R * T) * v = R * (T * v) -> Translate first, then Rotate.
        
        let v = Vector4(1, 0, 0, 1)
        
        // T * R * v:
        // 1. Rotate (1,0,0) 90 deg Z -> (0,1,0)
        // 2. Translate (0,1,0) by (10,0,0) -> (10,1,0)
        let tr = t * r
        let resTR = tr * v
        XCTAssertEqual(resTR.x, 10, accuracy: 0.001)
        XCTAssertEqual(resTR.y, 1, accuracy: 0.001)
        
        // R * T * v:
        // 1. Translate (1,0,0) by (10,0,0) -> (11,0,0)
        // 2. Rotate (11,0,0) 90 deg Z -> (0,11,0)
        let rt = r * t
        let resRT = rt * v
        XCTAssertEqual(resRT.x, 0, accuracy: 0.001)
        XCTAssertEqual(resRT.y, 11, accuracy: 0.001)
    }
}
