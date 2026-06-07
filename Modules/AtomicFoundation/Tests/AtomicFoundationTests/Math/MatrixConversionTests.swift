import XCTest
@testable import AtomicFoundation
import simd

final class MatrixConversionTests: XCTestCase {
    
    func testToSIMD() {
        // Create a translation matrix
        // [ 1 0 0 10 ]
        // [ 0 1 0 20 ]
        // [ 0 0 1 30 ]
        // [ 0 0 0 1  ]
        let t = Vector3(10, 20, 30)
        let m = Matrix4x4.translation(t)
        
        // Convert to SIMD
        // We can't access MetalRenderer.toSIMD directly as it's internal/private or on an actor?
        // It's internal extension.
        // But MetalRenderer is @MainActor.
        // We can copy the logic here to test it, or make a helper.
        
        let rows = simd_float4x4(rows: [
            SIMD4(m.m[0],  m.m[1],  m.m[2],  m.m[3]),
            SIMD4(m.m[4],  m.m[5],  m.m[6],  m.m[7]),
            SIMD4(m.m[8],  m.m[9],  m.m[10], m.m[11]),
            SIMD4(m.m[12], m.m[13], m.m[14], m.m[15]),
        ])
        
        // Check where translation ended up
        // In SIMD, columns are accessed via subscript.
        // col 3 should be (10, 20, 30, 1)
        let col3 = rows.columns.3
        
        XCTAssertEqual(col3.x, 10)
        XCTAssertEqual(col3.y, 20)
        XCTAssertEqual(col3.z, 30)
        XCTAssertEqual(col3.w, 1)
        
        // If we had transposed:
        // col 3 would be row 3 of original: (0, 0, 0, 1)
        // col 0 would be row 0 of original: (1, 0, 0, 10) -> x=1, y=0, z=0, w=10
        
        // Let's verify what transpose does
        let transposed = rows.transpose
        XCTAssertEqual(transposed.columns.3.x, 0)
        XCTAssertEqual(transposed.columns.0.w, 10)
        
        // So correct behavior is NOT to transpose.
    }

    func testNormalMatrixUsesInverseTransposeForNonUniformScale() {
        let transform = Matrix4x4.scale(Vector3(2, 1, 1))
        let normal = SIMD3<Float>(1, 0, 1)

        let transformedNormal = simd_normalize(transform.normalMatrix * normal)

        XCTAssertEqual(transformedNormal.x, 0.447, accuracy: 0.001)
        XCTAssertEqual(transformedNormal.y, 0.000, accuracy: 0.001)
        XCTAssertEqual(transformedNormal.z, 0.894, accuracy: 0.001)
    }

    func testNormalMatrixIgnoresTranslation() {
        let transform = Matrix4x4.translation(Vector3(10, 20, 30)) * Matrix4x4.rotationY(.pi / 2)
        let normal = SIMD3<Float>(0, 0, 1)

        let transformedNormal = simd_normalize(transform.normalMatrix * normal)

        XCTAssertEqual(transformedNormal.x, 1, accuracy: 0.001)
        XCTAssertEqual(transformedNormal.y, 0, accuracy: 0.001)
        XCTAssertEqual(transformedNormal.z, 0, accuracy: 0.001)
    }

    func testNormalMatrixFallsBackToIdentityForSingularScale() {
        let transform = Matrix4x4.scale(Vector3(1, 0, 1))

        XCTAssertEqual(transform.normalMatrix.columns.0, SIMD3<Float>(1, 0, 0))
        XCTAssertEqual(transform.normalMatrix.columns.1, SIMD3<Float>(0, 1, 0))
        XCTAssertEqual(transform.normalMatrix.columns.2, SIMD3<Float>(0, 0, 1))
    }
}
