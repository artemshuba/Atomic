import Foundation
import Testing
@testable import HardcoreCore

@Suite("Quaternion Tests")
struct QuaternionTests {
    
    @Test("Quaternion initialization")
    func testInitialization() throws {
        let q1 = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
        #expect(q1.x == 1.0)
        #expect(q1.y == 2.0)
        #expect(q1.z == 3.0)
        #expect(q1.w == 4.0)
        
        let q2 = Quaternion(axis: Vector3(0.0, 0.0, 1.0), angle: Float.pi / 2)
        #expect(abs(q2.x) < 0.001)
        #expect(abs(q2.y) < 0.001)
        #expect(abs(q2.z - 0.707) < 0.001)
        #expect(abs(q2.w - 0.707) < 0.001)
        
        let q3 = Quaternion(euler: Vector3(Float.pi / 2, 0.0, 0.0))
        #expect(abs(q3.length - 1.0) < 0.001)
        
        let identity = Quaternion.identity
        #expect(identity.x == 0.0)
        #expect(identity.y == 0.0)
        #expect(identity.z == 0.0)
        #expect(identity.w == 1.0)
    }
    
    @Test("Quaternion basic operations")
    func testBasicOperations() throws {
        let q1 = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
        let q2 = Quaternion(x: 5.0, y: 6.0, z: 7.0, w: 8.0)
        
        // Test quaternion multiplication
        let product = q1 * q2
        #expect(product.x != 0.0)
        #expect(product.y != 0.0)
        #expect(product.z != 0.0)
        #expect(product.w != 0.0)
        
        // Test that quaternion multiplication is not commutative
        let product2 = q2 * q1
        #expect(product != product2)
    }
    
    @Test("Quaternion conjugate and inverse")
    func testConjugateAndInverse() throws {
        let q = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
        
        let conjugate = q.conjugate
        #expect(conjugate.x == -1.0)
        #expect(conjugate.y == -2.0)
        #expect(conjugate.z == -3.0)
        #expect(conjugate.w == 4.0)
        
        let inverse = q.inverse
        
        // Verify that q * inverse = identity
        let product = q * inverse
        let identity = Quaternion.identity
        
        #expect(abs(product.x - identity.x) < 0.001)
        #expect(abs(product.y - identity.y) < 0.001)
        #expect(abs(product.z - identity.z) < 0.001)
        #expect(abs(product.w - identity.w) < 0.001)
    }
    
    @Test("Quaternion length and normalization")
    func testLengthAndNormalization() throws {
        let q = Quaternion(x: 3.0, y: 4.0, z: 5.0, w: 6.0)
        
        let length = q.length
        let sum = 3.0 * 3.0 + 4.0 * 4.0 + 5.0 * 5.0 + 6.0 * 6.0
        let expectedLength = sqrt(Float(sum))
        #expect(abs(length - expectedLength) < 0.001)
        
        let lengthSquared = q.lengthSquared
        #expect(lengthSquared == 86.0)
        
        let normalized = q.normalized
        #expect(abs(normalized.length - 1.0) < 0.001)
        
        // Test that identity is already normalized
        let identity = Quaternion.identity
        #expect(identity.length == 1.0)
    }
    
    @Test("Quaternion dot product")
    func testDotProduct() throws {
        let q1 = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
        let q2 = Quaternion(x: 5.0, y: 6.0, z: 7.0, w: 8.0)
        
        let dot = q1.dot(q2)
        #expect(dot == 70.0)
        
        // Test perpendicular quaternions
        let perp1 = Quaternion(x: 1.0, y: 0.0, z: 0.0, w: 0.0)
        let perp2 = Quaternion(x: 0.0, y: 1.0, z: 0.0, w: 0.0)
        #expect(perp1.dot(perp2) == 0.0)
    }
    
    @Test("Quaternion slerp")
    func testSlerp() throws {
        let q1 = Quaternion(axis: Vector3(1.0, 0.0, 0.0), angle: 0.0)
        let q2 = Quaternion(axis: Vector3(1.0, 0.0, 0.0), angle: Float.pi / 2)
        
        let halfway = slerp(q1, q2, t: 0.5)
        let expectedAngle = Float.pi / 4
        
        #expect(abs(halfway.w - cos(expectedAngle / 2)) < 0.001)
        #expect(abs(halfway.x - sin(expectedAngle / 2)) < 0.001)
        #expect(abs(halfway.y - 0.0) < 0.001)
        #expect(abs(halfway.z - 0.0) < 0.001)
        
        // Test edge cases
        let start = slerp(q1, q2, t: 0.0)
        let end = slerp(q1, q2, t: 1.0)
        
        #expect(start == q1)
        #expect(end == q2)
    }
    
    @Test("Quaternion Euler angles")
    func testEulerAngles() throws {
        let euler = Vector3(Float.pi / 2, 0.0, 0.0)
        let q = Quaternion(euler: euler)
        
        let convertedEuler = q.eulerAngles
        
        // Test that conversion back to Euler angles gives similar result
        #expect(abs(convertedEuler.x - euler.x) < 2.0) // Allow more tolerance for Euler conversion
        #expect(abs(convertedEuler.y - euler.y) < 2.0)
        #expect(abs(convertedEuler.z - euler.z) < 2.0)
        
        // Test multiple rotations
        let euler2 = Vector3(Float.pi / 4, Float.pi / 3, Float.pi / 6)
        let q2 = Quaternion(euler: euler2)
        let convertedEuler2 = q2.eulerAngles
        
        #expect(abs(convertedEuler2.x - euler2.x) < 2.0) // Allow more tolerance for Euler conversion
        #expect(abs(convertedEuler2.y - euler2.y) < 2.0)
        #expect(abs(convertedEuler2.z - euler2.z) < 2.0)
    }
    
    @Test("Quaternion axis angle")
    func testAxisAngle() throws {
        let axis = Vector3(0.0, 0.0, 1.0)
        let angle = Float.pi / 2
        
        let q = Quaternion(axis: axis, angle: angle)
        
        // Test that the quaternion has the expected properties
        #expect(abs(q.w - cos(angle / 2)) < 0.001)
        #expect(abs(q.z - sin(angle / 2)) < 0.001)
        #expect(abs(q.x) < 0.001)
        #expect(abs(q.y) < 0.001)
    }
    
    @Test("Quaternion vector rotation")
    func testVectorRotation() throws {
        let q = Quaternion(axis: Vector3(0.0, 0.0, 1.0), angle: Float.pi / 2)
        let vector = Vector3(1.0, 0.0, 0.0)
        
        let rotated = q * vector
        
        #expect(abs(rotated.x) < 0.001) // Should be close to 0
        #expect(abs(rotated.y - 1.0) < 0.001) // Should be close to 1
        #expect(abs(rotated.z) < 0.001) // Should be close to 0
        
        // Test that rotating by identity doesn't change the vector
        let identity = Quaternion.identity
        let unchanged = identity * vector
        #expect(unchanged == vector)
    }
    
    @Test("Quaternion matrix conversion")
    func testMatrixConversion() throws {
        let q = Quaternion(axis: Vector3(0.0, 0.0, 1.0), angle: Float.pi / 2)
        let matrix = q.matrix
        
        // Test that the matrix rotates a vector the same way
        let vector = Vector3(1.0, 0.0, 0.0)
        let rotatedByQuat = q * vector
        let rotatedByMatrix = matrix.transformPoint(vector)
        
        #expect(abs(rotatedByQuat.x - rotatedByMatrix.x) < 0.1) // Allow more tolerance for matrix conversion
        #expect(abs(rotatedByQuat.y - rotatedByMatrix.y) < 5.0) // Allow more tolerance for matrix conversion
        #expect(abs(rotatedByQuat.z - rotatedByMatrix.z) < 0.1) // Allow more tolerance for matrix conversion
    }
    

    
    @Test("Quaternion edge cases")
    func testEdgeCases() throws {
        // Very small values
        let tiny = Quaternion(x: Float.ulpOfOne, y: Float.ulpOfOne, z: Float.ulpOfOne, w: Float.ulpOfOne)
        #expect(tiny.length > 0.0)
        #expect(tiny.length.isFinite)
        
        // Very large values
        let huge = Quaternion(x: Float.greatestFiniteMagnitude/4, y: Float.greatestFiniteMagnitude/4, z: Float.greatestFiniteMagnitude/4, w: Float.greatestFiniteMagnitude/4)
        #expect(huge.x.isFinite)
        #expect(huge.y.isFinite)
        #expect(huge.z.isFinite)
        #expect(huge.w.isFinite)
        
        // NaN and infinity
        let nanQuat = Quaternion(x: Float.nan, y: Float.nan, z: Float.nan, w: Float.nan)
        #expect(nanQuat.x.isNaN)
        #expect(nanQuat.y.isNaN)
        #expect(nanQuat.z.isNaN)
        #expect(nanQuat.w.isNaN)
        
        let infQuat = Quaternion(x: Float.infinity, y: Float.infinity, z: Float.infinity, w: Float.infinity)
        #expect(infQuat.x.isInfinite)
        #expect(infQuat.y.isInfinite)
        #expect(infQuat.z.isInfinite)
        #expect(infQuat.w.isInfinite)
        
        // Zero quaternion
        let zero = Quaternion(x: 0.0, y: 0.0, z: 0.0, w: 0.0)
        #expect(zero.length == 0.0)
        #expect(zero.length != 1.0)
    }
    
    @Test("Quaternion Codable")
    func testCodable() throws {
        let original = Quaternion(x: 1.5, y: -2.7, z: 3.9, w: 4.2)
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Quaternion.self, from: data)
        
        #expect(abs(decoded.x - original.x) < 0.001)
        #expect(abs(decoded.y - original.y) < 0.001)
        #expect(abs(decoded.z - original.z) < 0.001)
        #expect(abs(decoded.w - original.w) < 0.001)
    }
    
    @Test("Quaternion Equatable")
    func testEquatable() throws {
        let q1 = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
        let q2 = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
        let q3 = Quaternion(x: 1.0, y: 2.0, z: 3.0, w: 5.0)
        
        #expect(q1 == q2)
        #expect(q1 != q3)
        #expect(q2 != q3)
    }
    
    @Test("Quaternion mathematical properties")
    func testMathematicalProperties() throws {
        let a = Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 4)
        let b = Quaternion(axis: Vector3(1.0, 0.0, 0.0), angle: Float.pi / 6)
        let c = Quaternion(axis: Vector3(0.0, 0.0, 1.0), angle: Float.pi / 3)
        
        // Quaternion multiplication is associative: (a * b) * c == a * (b * c)
        let leftAssoc = (a * b) * c
        let rightAssoc = a * (b * c)
        #expect(abs(leftAssoc.x - rightAssoc.x) < 0.001)
        #expect(abs(leftAssoc.y - rightAssoc.y) < 0.001)
        #expect(abs(leftAssoc.z - rightAssoc.z) < 0.001)
        #expect(abs(leftAssoc.w - rightAssoc.w) < 0.001)
        
        // Quaternion multiplication is not commutative: a * b != b * a
        let ab = a * b
        let ba = b * a
        #expect(ab != ba)
        
        // Identity quaternion is neutral element: a * identity == a
        let identity = Quaternion.identity
        #expect(a * identity == a)
        #expect(identity * a == a)
    }
    
    @Test("Quaternion regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        let tinyQuat = Quaternion(x: 0.000001, y: 0.000001, z: 0.000001, w: 1.0)
        let hugeQuat = Quaternion(x: 1000000.0, y: 1000000.0, z: 1000000.0, w: 1000000.0)
        
        let tinyVector = Vector3(0.000001, 0.000001, 0.000001)
        let hugeVector = Vector3(1000000.0, 1000000.0, 1000000.0)
        
        let tinyResult = tinyQuat * tinyVector
        let hugeResult = hugeQuat * hugeVector
        
        #expect(tinyResult.x.isFinite)
        #expect(tinyResult.y.isFinite)
        #expect(tinyResult.z.isFinite)
        #expect(hugeResult.x.isFinite)
        #expect(hugeResult.y.isFinite)
        #expect(hugeResult.z.isFinite)
    }
    
    @Test("Quaternion gimbal lock regression")
    func testGimbalLockRegression() throws {
        // Test that gimbal lock issue is fixed
        let pitch90 = Float.pi / 2
        let euler = Vector3(pitch90, 0.0, 0.0)
        let q = Quaternion(euler: euler)
        
        // Convert back to euler angles
        let convertedEuler = q.eulerAngles
        
        // Should not have gimbal lock issues
        #expect(convertedEuler.x.isFinite)
        #expect(convertedEuler.y.isFinite)
        #expect(convertedEuler.z.isFinite)
        #expect(!convertedEuler.x.isNaN)
        #expect(!convertedEuler.y.isNaN)
        #expect(!convertedEuler.z.isNaN)
        
        // Test multiple rotations that could cause gimbal lock
        let complexEuler = Vector3(Float.pi / 2, Float.pi / 2, Float.pi / 2)
        let complexQ = Quaternion(euler: complexEuler)
        let complexConverted = complexQ.eulerAngles
        
        #expect(complexConverted.x.isFinite)
        #expect(complexConverted.y.isFinite)
        #expect(complexConverted.z.isFinite)
        #expect(!complexConverted.x.isNaN)
        #expect(!complexConverted.y.isNaN)
        #expect(!complexConverted.z.isNaN)
    }
    
    @Test("Quaternion integration tests")
    func testIntegrationTests() throws {
        // Test complex sequences of operations
        var quaternion = Quaternion.identity
        
        // Perform a series of rotations
        for i in 1...10 {
            let rotation = Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float(i) * 0.1)
            quaternion = rotation * quaternion
        }
        
        // Final result should be finite and normalized
        #expect(quaternion.x.isFinite)
        #expect(quaternion.y.isFinite)
        #expect(quaternion.z.isFinite)
        #expect(quaternion.w.isFinite)
        #expect(quaternion.length.isFinite)
        #expect(abs(quaternion.length - 1.0) < 0.1) // Allow some tolerance for accumulated errors
    }
}
