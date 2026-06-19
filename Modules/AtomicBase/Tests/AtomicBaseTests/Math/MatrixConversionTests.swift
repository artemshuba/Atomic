import XCTest
@testable import AtomicBase
import simd

final class MatrixConversionTests: XCTestCase {
    func testMatrix4x4UsesSIMDValueStorage() {
        XCTAssertEqual(MemoryLayout<Matrix4x4>.size, 64)
        XCTAssertEqual(MemoryLayout<Matrix4x4>.stride, MemoryLayout<simd_float4x4>.stride)
    }

    func testMatrix4x4MatchesSIMDReferenceForTRSOperations() {
        let translation = Vector3(3, -2, 5)
        let rotation = Vector3(0.25, -0.5, 1.1)
        let scale = Vector3(2, 0.75, 1.5)
        let matrix =
            Matrix4x4.translation(translation) *
            Matrix4x4.rotationZ(rotation.z) *
            Matrix4x4.rotationY(rotation.y) *
            Matrix4x4.rotationX(rotation.x) *
            Matrix4x4.scale(scale)
        let reference =
            simdTranslation(translation) *
            simdRotationZ(rotation.z) *
            simdRotationY(rotation.y) *
            simdRotationX(rotation.x) *
            simdScale(scale)
        let vector = Vector4(1.25, -0.5, 2.0, 1.0)
        let vectorReference = SIMD4<Float>(vector.x, vector.y, vector.z, vector.w)

        assertMatrix(matrix.metalSIMD, equals: reference)
        assertVector(matrix * vector, equals: reference * vectorReference)
        assertMatrix(matrix.inverse.metalSIMD, equals: reference.inverse)

        let expectedNormalMatrix = simd_float3x3(rows: [
            SIMD3<Float>(reference[0][0], reference[1][0], reference[2][0]),
            SIMD3<Float>(reference[0][1], reference[1][1], reference[2][1]),
            SIMD3<Float>(reference[0][2], reference[1][2], reference[2][2])
        ]).inverse.transpose
        assertMatrix(matrix.normalMatrix, equals: expectedNormalMatrix)
    }

    func testRowMajorArrayCompatibilitySetterUpdatesSIMDStorage() {
        var matrix = Matrix4x4.identity()
        matrix.m[3] = 10
        matrix.m[7] = 20
        matrix.m[11] = 30

        XCTAssertEqual(matrix[3], 10)
        XCTAssertEqual(matrix[7], 20)
        XCTAssertEqual(matrix[11], 30)
        assertVector(matrix * Vector4(0, 0, 0, 1), equals: SIMD4<Float>(10, 20, 30, 1))
    }
    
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

    private func simdTranslation(_ translation: Vector3) -> simd_float4x4 {
        simd_float4x4(rows: [
            SIMD4<Float>(1, 0, 0, translation.x),
            SIMD4<Float>(0, 1, 0, translation.y),
            SIMD4<Float>(0, 0, 1, translation.z),
            SIMD4<Float>(0, 0, 0, 1)
        ])
    }

    private func simdScale(_ scale: Vector3) -> simd_float4x4 {
        simd_float4x4(rows: [
            SIMD4<Float>(scale.x, 0, 0, 0),
            SIMD4<Float>(0, scale.y, 0, 0),
            SIMD4<Float>(0, 0, scale.z, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ])
    }

    private func simdRotationX(_ angle: Float) -> simd_float4x4 {
        let c = cos(angle)
        let s = sin(angle)
        return simd_float4x4(rows: [
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, c, -s, 0),
            SIMD4<Float>(0, s, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ])
    }

    private func simdRotationY(_ angle: Float) -> simd_float4x4 {
        let c = cos(angle)
        let s = sin(angle)
        return simd_float4x4(rows: [
            SIMD4<Float>(c, 0, s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(-s, 0, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ])
    }

    private func simdRotationZ(_ angle: Float) -> simd_float4x4 {
        let c = cos(angle)
        let s = sin(angle)
        return simd_float4x4(rows: [
            SIMD4<Float>(c, -s, 0, 0),
            SIMD4<Float>(s, c, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ])
    }

    private func assertMatrix(
        _ matrix: simd_float4x4,
        equals expected: simd_float4x4,
        accuracy: Float = 0.0001,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        for column in 0..<4 {
            for row in 0..<4 {
                XCTAssertEqual(matrix[column][row], expected[column][row], accuracy: accuracy, file: file, line: line)
            }
        }
    }

    private func assertMatrix(
        _ matrix: simd_float3x3,
        equals expected: simd_float3x3,
        accuracy: Float = 0.0001,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        for column in 0..<3 {
            for row in 0..<3 {
                XCTAssertEqual(matrix[column][row], expected[column][row], accuracy: accuracy, file: file, line: line)
            }
        }
    }

    private func assertVector(
        _ vector: Vector4,
        equals expected: SIMD4<Float>,
        accuracy: Float = 0.0001,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(vector.x, expected.x, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(vector.y, expected.y, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(vector.z, expected.z, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(vector.w, expected.w, accuracy: accuracy, file: file, line: line)
    }
}
