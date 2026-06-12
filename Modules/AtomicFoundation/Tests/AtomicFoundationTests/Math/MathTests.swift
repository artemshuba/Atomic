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

        // Row-major storage with column vectors: translation lives in the last
        // column, i.e. the last elements of rows 0-2 (indices 3, 7, 11).
        XCTAssertEqual(m.m[3], 10)
        XCTAssertEqual(m.m[7], 20)
        XCTAssertEqual(m.m[11], 30)

        // `Matrix4x4 * Vector4` multiplies a column vector on the right.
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
        
        // A centered point stays centered.
        XCTAssertEqual(ndc.x, 0, accuracy: 0.001)
        XCTAssertEqual(ndc.y, 0, accuracy: 0.001)

        // Metal depth convention: the projection maps z_eye = -near to NDC 0 and
        // z_eye = -far to NDC 1, so a point between the planes lands inside (0, 1).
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
        // With column vectors (`v' = M * v`) the rightmost matrix applies first:
        // (T * R) * v rotates then translates; (R * T) * v translates then rotates.
        let t = Matrix4x4.translation(Vector3(10, 0, 0))
        let r = Matrix4x4.rotationZ(.pi / 2)
        let v = Vector4(1, 0, 0, 1)

        // Rotate (1,0,0) by 90° around Z -> (0,1,0), then translate -> (10,1,0).
        let resTR = (t * r) * v
        XCTAssertEqual(resTR.x, 10, accuracy: 0.001)
        XCTAssertEqual(resTR.y, 1, accuracy: 0.001)

        // Translate (1,0,0) -> (11,0,0), then rotate 90° around Z -> (0,11,0).
        let resRT = (r * t) * v
        XCTAssertEqual(resRT.x, 0, accuracy: 0.001)
        XCTAssertEqual(resRT.y, 11, accuracy: 0.001)
    }
}
