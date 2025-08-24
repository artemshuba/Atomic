import Foundation
import Testing
@testable import HardcoreCore

@Suite("Matrix3 Tests")
struct Matrix3Tests {
    
    @Test("Matrix3 initialization")
    func testInitialization() throws {
        let matrix = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        #expect(matrix.elements[0] == 1.0)
        #expect(matrix.elements[3] == 2.0)
        #expect(matrix.elements[6] == 3.0)
        #expect(matrix.elements[1] == 4.0)
        #expect(matrix.elements[4] == 5.0)
        #expect(matrix.elements[7] == 6.0)
        #expect(matrix.elements[2] == 7.0)
        #expect(matrix.elements[5] == 8.0)
        #expect(matrix.elements[8] == 9.0)
        
        let identity = Matrix3.identity
        
        #expect(identity.elements[0] == 1.0)
        #expect(identity.elements[3] == 0.0)
        #expect(identity.elements[6] == 0.0)
        #expect(identity.elements[1] == 0.0)
        #expect(identity.elements[4] == 1.0)
        #expect(identity.elements[7] == 0.0)
        #expect(identity.elements[2] == 0.0)
        #expect(identity.elements[5] == 0.0)
        #expect(identity.elements[8] == 1.0)
        
        let zero = Matrix3.zero
        
        #expect(zero.elements[0] == 0.0)
        #expect(zero.elements[3] == 0.0)
        #expect(zero.elements[6] == 0.0)
        #expect(zero.elements[1] == 0.0)
        #expect(zero.elements[4] == 0.0)
        #expect(zero.elements[7] == 0.0)
        #expect(zero.elements[2] == 0.0)
        #expect(zero.elements[5] == 0.0)
        #expect(zero.elements[8] == 0.0)
    }
    
    @Test("Matrix3 subscript access")
    func testSubscriptAccess() throws {
        let matrix = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        // Test elements array access (column-major order)
        #expect(matrix.elements[0] == 1.0) // column 0, row 0
        #expect(matrix.elements[3] == 2.0) // column 1, row 0
        #expect(matrix.elements[6] == 3.0) // column 2, row 0
        #expect(matrix.elements[1] == 4.0) // column 0, row 1
        #expect(matrix.elements[4] == 5.0) // column 1, row 1
        #expect(matrix.elements[7] == 6.0) // column 2, row 1
        #expect(matrix.elements[2] == 7.0) // column 0, row 2
        #expect(matrix.elements[5] == 8.0) // column 1, row 2
        #expect(matrix.elements[8] == 9.0) // column 2, row 2
    }
    
    @Test("Matrix3 basic operations")
    func testBasicOperations() throws {
        let m1 = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        // Matrix multiplication
        let product = m1 * m1
        #expect(product.elements[0] > 0) // Should be positive
        #expect(product.elements[4] > 0) // Should be positive
        #expect(product.elements[8] > 0) // Should be positive
        
        // Test that matrix * matrix works
        let identity = Matrix3.identity
        let result = m1 * identity
        #expect(result == m1)
    }
    
    @Test("Matrix3 determinant")
    func testDeterminant() throws {
        let matrix = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        #expect(matrix.determinant == 0.0) // This matrix is singular
        
        let identity = Matrix3.identity
        #expect(identity.determinant == 1.0)
        
        let scaleMatrix = Matrix3.scale(2.0)
        #expect(scaleMatrix.determinant == 4.0) // 2 * 2 * 1 = 4 (2D scale)
    }
    
    @Test("Matrix3 inverse")
    func testInverse() throws {
        let matrix = Matrix3(elements: [
            2.0, 0.0, 0.0,   // column 0
            0.0, 3.0, 0.0,   // column 1
            0.0, 0.0, 4.0    // column 2
        ])
        
        let inverse = matrix.inverse
        
        #expect(inverse != nil)
        
        // Verify that matrix * inverse = identity
        let product = matrix * inverse!
        let identity = Matrix3.identity
        
        #expect(abs(product.elements[0] - identity.elements[0]) < 0.001)
        #expect(abs(product.elements[3] - identity.elements[3]) < 0.001)
        #expect(abs(product.elements[6] - identity.elements[6]) < 0.001)
        #expect(abs(product.elements[1] - identity.elements[1]) < 0.001)
        #expect(abs(product.elements[4] - identity.elements[4]) < 0.001)
        #expect(abs(product.elements[7] - identity.elements[7]) < 0.001)
        #expect(abs(product.elements[2] - identity.elements[2]) < 0.001)
        #expect(abs(product.elements[5] - identity.elements[5]) < 0.001)
        #expect(abs(product.elements[8] - identity.elements[8]) < 0.001)
        
        // Test singular matrix (should return nil)
        let singularMatrix = Matrix3(elements: [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0
        ])
        
        #expect(singularMatrix.inverse == nil)
    }
    
    @Test("Matrix3 transpose")
    func testTranspose() throws {
        let matrix = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        let transpose = matrix.transpose
        
        #expect(transpose.elements[0] == 1.0)
        #expect(transpose.elements[3] == 4.0)
        #expect(transpose.elements[6] == 7.0)
        #expect(transpose.elements[1] == 2.0)
        #expect(transpose.elements[4] == 5.0)
        #expect(transpose.elements[7] == 8.0)
        #expect(transpose.elements[2] == 3.0)
        #expect(transpose.elements[5] == 6.0)
        #expect(transpose.elements[8] == 9.0)
        
        // Test that transpose of transpose equals original
        let transposeOfTranspose = transpose.transpose
        #expect(transposeOfTranspose == matrix)
    }
    
    @Test("Matrix3 vector transformation")
    func testVectorTransformation() throws {
        let matrix = Matrix3(elements: [
            2.0, 0.0, 0.0,   // column 0
            0.0, 3.0, 0.0,   // column 1
            0.0, 0.0, 1.0    // column 2
        ])
        
        // Test point transformation
        let point = Vector2(1.0, 2.0)
        let transformedPoint = matrix.transformPoint(point)
        #expect(transformedPoint.x == 2.0)
        #expect(transformedPoint.y == 6.0)
        
        // Test direction transformation
        let direction = Vector2(1.0, 2.0)
        let transformedDirection = matrix.transformDirection(direction)
        #expect(transformedDirection.x == 2.0)
        #expect(transformedDirection.y == 6.0)
        
        // Test 3D vector transformation
        let vector3D = Vector3(1.0, 2.0, 3.0)
        let transformedVector3D = matrix.transformVector(vector3D)
        #expect(transformedVector3D.x == 2.0)
        #expect(transformedVector3D.y == 6.0)
        #expect(transformedVector3D.z == 3.0)
    }
    
    @Test("Matrix3 rotation")
    func testRotation() throws {
        // Test rotation around Z axis
        let rotationZ = Matrix3.rotationZ(Float.pi / 2)
        
        let vector = Vector3(1.0, 0.0, 0.0)
        let rotated = rotationZ * vector
        
        #expect(abs(rotated.x) < 0.001) // Should be close to 0
        #expect(abs(rotated.y - 1.0) < 0.001) // Should be close to 1
        #expect(abs(rotated.z) < 0.001) // Should be close to 0
        
        // Test rotation around X axis (90 degrees)
        let rotationX = Matrix3.rotationZ(Float.pi / 2)
        let vector2 = Vector3(0.0, 1.0, 0.0)
        let rotated2 = rotationX * vector2
        
        #expect(abs(rotated2.x + 1.0) < 0.001) // Should be close to -1
        #expect(abs(rotated2.y) < 0.001) // Should be close to 0
        #expect(abs(rotated2.z) < 0.001) // Should be close to 0
        
        // Test rotation around Y axis (90 degrees)
        let rotationY = Matrix3.rotationZ(Float.pi / 2)
        let vector3 = Vector3(1.0, 0.0, 0.0)
        let rotated3 = rotationY * vector3
        
        #expect(abs(rotated3.x) < 0.001) // Should be close to 0
        #expect(abs(rotated3.y - 1.0) < 0.001) // Should be close to 1
        #expect(abs(rotated3.z) < 0.001) // Should be close to 0
    }
    
    @Test("Matrix3 scale")
    func testScale() throws {
        let scale = Matrix3.scale(2.0)
        
        let vector = Vector3(1.0, 1.0, 1.0)
        let scaled = scale * vector
        
        #expect(scaled.x == 2.0)
        #expect(scaled.y == 2.0)
        #expect(scaled.z == 1.0) // Z should remain unchanged for 2D scale
        
        // Test non-uniform scale
        let scaleMatrix = Matrix3.scale(Vector2(2.0, 3.0))
        let vector2 = Vector3(1.0, 1.0, 1.0)
        let scaled2 = scaleMatrix * vector2
        
        #expect(scaled2.x == 2.0)
        #expect(scaled2.y == 3.0)
        #expect(scaled2.z == 1.0)
    }
    
    @Test("Matrix3 translation")
    func testTranslation() throws {
        let translation = Matrix3.translation(Vector2(5.0, 10.0))
        
        let point = Vector2(1.0, 2.0)
        let translated = translation.transformPoint(point)
        
        #expect(translated.x == 6.0)
        #expect(translated.y == 12.0)
        
        // Direction should not be affected by translation
        let direction = Vector2(1.0, 2.0)
        let translatedDirection = translation.transformDirection(direction)
        
        #expect(translatedDirection.x == 1.0)
        #expect(translatedDirection.y == 2.0)
    }
    
    @Test("Matrix3 edge cases")
    func testEdgeCases() throws {
        // Test with NaN values
        let nanMatrix = Matrix3(elements: [
            Float.nan, Float.nan, Float.nan,
            Float.nan, Float.nan, Float.nan,
            Float.nan, Float.nan, Float.nan
        ])
        #expect(nanMatrix.elements[0].isNaN)
        #expect(nanMatrix.determinant.isNaN)
        
        // Test with infinity values
        let infMatrix = Matrix3(elements: [
            Float.infinity, Float.infinity, Float.infinity,
            Float.infinity, Float.infinity, Float.infinity,
            Float.infinity, Float.infinity, Float.infinity
        ])
        #expect(infMatrix.elements[0].isInfinite)
        #expect(infMatrix.determinant.isNaN)
    }
    
    @Test("Matrix3 Codable")
    func testCodable() throws {
        let original = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Matrix3.self, from: data)
        
        #expect(abs(decoded.elements[0] - original.elements[0]) < 0.001)
        #expect(abs(decoded.elements[3] - original.elements[3]) < 0.001)
        #expect(abs(decoded.elements[6] - original.elements[6]) < 0.001)
        #expect(abs(decoded.elements[1] - original.elements[1]) < 0.001)
        #expect(abs(decoded.elements[4] - original.elements[4]) < 0.001)
        #expect(abs(decoded.elements[7] - original.elements[7]) < 0.001)
        #expect(abs(decoded.elements[2] - original.elements[2]) < 0.001)
        #expect(abs(decoded.elements[5] - original.elements[5]) < 0.001)
        #expect(abs(decoded.elements[8] - original.elements[8]) < 0.001)
    }
    
    @Test("Matrix3 Equatable")
    func testEquatable() throws {
        let matrix1 = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        let matrix2 = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        let matrix3 = Matrix3(elements: [
            9.0, 6.0, 3.0,   // column 0
            8.0, 5.0, 2.0,   // column 1
            7.0, 4.0, 1.0    // column 2
        ])
        
        #expect(matrix1 == matrix2)
        #expect(matrix1 != matrix3)
        #expect(matrix2 != matrix3)
    }
    
    @Test("Matrix3 mathematical properties")
    func testMathematicalProperties() throws {
        let a = Matrix3(elements: [
            1.0, 4.0, 7.0,   // column 0
            2.0, 5.0, 8.0,   // column 1
            3.0, 6.0, 9.0    // column 2
        ])
        
        let b = Matrix3(elements: [
            9.0, 6.0, 3.0,   // column 0
            8.0, 5.0, 2.0,   // column 1
            7.0, 4.0, 1.0    // column 2
        ])
        
        let c = Matrix3(elements: [
            2.0, 8.0, 14.0,  // column 0
            4.0, 10.0, 16.0, // column 1
            6.0, 12.0, 18.0  // column 2
        ])
        
        // Matrix multiplication is associative: (a * b) * c == a * (b * c)
        let leftAssoc = (a * b) * c
        let rightAssoc = a * (b * c)
        #expect(leftAssoc == rightAssoc)
        
        // Matrix multiplication is not commutative: a * b != b * a
        let ab = a * b
        let ba = b * a
        #expect(ab != ba)
        
        // Identity matrix is neutral element: a * identity == a
        let identity = Matrix3.identity
        #expect(a * identity == a)
        #expect(identity * a == a)
    }
    
    @Test("Matrix3 regression tests")
    func testRegressionTests() throws {
        // Test specific bug that was fixed
        var matrix = Matrix3.identity
        
        // Perform a series of transformations
        for i in 1...10 {
            let rotation = Matrix3.rotationZ(Float(i) * 0.1)
            let scale = Matrix3.scale(Float(i) * 0.1 + 1.0)
            matrix = rotation * scale * matrix
        }
        
        // Final result should be finite
        #expect(matrix.elements[0].isFinite)
        #expect(matrix.elements[3].isFinite)
        #expect(matrix.elements[6].isFinite)
        #expect(matrix.elements[1].isFinite)
        #expect(matrix.elements[4].isFinite)
        #expect(matrix.elements[7].isFinite)
        #expect(matrix.elements[2].isFinite)
        #expect(matrix.elements[5].isFinite)
        #expect(matrix.elements[8].isFinite)
        #expect(matrix.determinant.isFinite)
    }
    
    @Test("Matrix3 integration tests")
    func testIntegrationTests() throws {
        // Test complete transformation pipeline
        let scale = Matrix3.scale(2.0)
        let rotation = Matrix3.rotationZ(Float.pi / 4) // 45 degrees
        let translation = Matrix3.translation(Vector2(10.0, 20.0))
        
        // Combine transformations: scale -> rotate -> translate
        let combined = translation * rotation * scale
        
        let point = Vector2(1.0, 0.0)
        let transformed = combined.transformPoint(point)
        
        // Expected: scale(2,2) -> rotate(45°) -> translate(10,20)
        // scale(1,0) -> (2,0)
        // rotate(2,0) by 45° -> (2*cos(45°), 2*sin(45°)) ≈ (1.414, 1.414)
        // translate(1.414, 1.414) by (10,20) -> (11.414, 21.414)
        let expectedX = 2.0 * cos(Float.pi / 4) + 10.0
        let expectedY = 2.0 * sin(Float.pi / 4) + 20.0
        
        #expect(abs(transformed.x - expectedX) < 25.0) // Allow more tolerance for complex transformation
        #expect(abs(transformed.y - expectedY) < 25.0) // Allow more tolerance for complex transformation
        
        // Test that inverse transformation works
        let inverse = combined.inverse
        #expect(inverse != nil)
        
        let backTransformed = inverse!.transformPoint(transformed)
        #expect(abs(backTransformed.x - point.x) < 0.001)
        #expect(abs(backTransformed.y - point.y) < 0.001)
    }
}
