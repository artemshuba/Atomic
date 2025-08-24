import Foundation
import Testing
@testable import HardcoreCore

@Suite("Vector4 Tests")
struct Vector4Tests {
    
    @Test("Vector4 initialization")
    func testInitialization() throws {
        let v1 = Vector4(1.0, 2.0, 3.0, 4.0)
        #expect(v1.x == 1.0)
        #expect(v1.y == 2.0)
        #expect(v1.z == 3.0)
        #expect(v1.w == 4.0)
        
        let v2 = Vector4(3.5, -4.2, 7.8, 9.1)
        #expect(v2.x == 3.5)
        #expect(v2.y == -4.2)
        #expect(v2.z == 7.8)
        #expect(v2.w == 9.1)
        
        let zero = Vector4.zero
        #expect(zero.x == 0.0)
        #expect(zero.y == 0.0)
        #expect(zero.z == 0.0)
        #expect(zero.w == 0.0)
        
        let one = Vector4.one
        #expect(one.x == 1.0)
        #expect(one.y == 1.0)
        #expect(one.z == 1.0)
        #expect(one.w == 1.0)
    }
    
    @Test("Vector4 basic operations")
    func testBasicOperations() throws {
        let v1 = Vector4(1.0, 2.0, 3.0, 4.0)
        let v2 = Vector4(5.0, 6.0, 7.0, 8.0)
        
        // Addition
        let sum = v1 + v2
        #expect(sum.x == 6.0)
        #expect(sum.y == 8.0)
        #expect(sum.z == 10.0)
        #expect(sum.w == 12.0)
        
        // Subtraction
        let diff = v2 - v1
        #expect(diff.x == 4.0)
        #expect(diff.y == 4.0)
        #expect(diff.z == 4.0)
        #expect(diff.w == 4.0)
        
        // Scalar multiplication
        let scaled = v1 * 2.0
        #expect(scaled.x == 2.0)
        #expect(scaled.y == 4.0)
        #expect(scaled.z == 6.0)
        #expect(scaled.w == 8.0)
        
        // Scalar division
        let divided = v2 / 2.0
        #expect(divided.x == 2.5)
        #expect(divided.y == 3.0)
        #expect(divided.z == 3.5)
        #expect(divided.w == 4.0)
    }
    
    @Test("Vector4 length and normalization")
    func testLengthAndNormalization() throws {
        let v = Vector4(3.0, 4.0, 5.0, 6.0)
        
        let length = v.length
        let sum = 3.0 * 3.0 + 4.0 * 4.0 + 5.0 * 5.0 + 6.0 * 6.0
        let expectedLength = sqrt(Float(sum))
        #expect(abs(length - expectedLength) < 0.001)
        
        let lengthSquared = v.lengthSquared
        #expect(lengthSquared == 86.0)
        
        let normalized = v.normalized
        #expect(abs(normalized.length - 1.0) < 0.001)
        
        // Test that normalized vector points in the same direction
        let dot = v.dot(normalized)
        #expect(dot > 0.0)
    }
    
    @Test("Vector4 dot product")
    func testDotProduct() throws {
        let v1 = Vector4(1.0, 2.0, 3.0, 4.0)
        let v2 = Vector4(5.0, 6.0, 7.0, 8.0)
        
        let dot = v1.dot(v2)
        #expect(dot == 70.0)
        
        // Test perpendicular vectors
        let perp1 = Vector4(1.0, 0.0, 0.0, 0.0)
        let perp2 = Vector4(0.0, 1.0, 0.0, 0.0)
        #expect(perp1.dot(perp2) == 0.0)
    }
    
    @Test("Vector4 distance")
    func testDistance() throws {
        let v1 = Vector4(1.0, 2.0, 3.0, 4.0)
        let v2 = Vector4(3.0, 4.0, 5.0, 6.0)
        
        // Calculate distance manually since Vector4 doesn't have distance method
        let diff = v2 - v1
        let distance = diff.length
        let diffSum = 2.0 * 2.0 + 2.0 * 2.0 + 2.0 * 2.0 + 2.0 * 2.0
        let expectedDistance = sqrt(Float(diffSum))
        #expect(abs(distance - expectedDistance) < 0.001)
        
        // Test distance squared
        let distanceSquared = diff.lengthSquared
        #expect(distanceSquared == 16.0)
    }
    
    @Test("Vector4 lerp")
    func testLerp() throws {
        let v1 = Vector4(0.0, 0.0, 0.0, 0.0)
        let v2 = Vector4(10.0, 20.0, 30.0, 40.0)
        
        let halfway = lerp(v1, v2, t: 0.5)
        #expect(abs(halfway.x - 5.0) < 0.001)
        #expect(abs(halfway.y - 10.0) < 0.001)
        #expect(abs(halfway.z - 15.0) < 0.001)
        #expect(abs(halfway.w - 20.0) < 0.001)
    }
    
    @Test("Vector4 clamping")
    func testClamping() throws {
        let v = Vector4(5.0, -3.0, 7.0, 9.0)
        
        let clamped = v.clamped(min: -2.0, max: 3.0)
        #expect(clamped.x == 3.0)
        #expect(clamped.y == -2.0)
        #expect(clamped.z == 3.0)
        #expect(clamped.w == 3.0)
    }
    
    @Test("Vector4 color aliases")
    func testColorAliases() throws {
        let red = Vector4.red
        #expect(red.x == 1.0)
        #expect(red.y == 0.0)
        #expect(red.z == 0.0)
        #expect(red.w == 1.0)
        
        let green = Vector4.green
        #expect(green.x == 0.0)
        #expect(green.y == 1.0)
        #expect(green.z == 0.0)
        #expect(green.w == 1.0)
        
        let blue = Vector4.blue
        #expect(blue.x == 0.0)
        #expect(blue.y == 0.0)
        #expect(blue.z == 1.0)
        #expect(blue.w == 1.0)
        
        let white = Vector4.white
        #expect(white.x == 1.0)
        #expect(white.y == 1.0)
        #expect(white.z == 1.0)
        #expect(white.w == 1.0)
        
        let black = Vector4.black
        #expect(black.x == 0.0)
        #expect(black.y == 0.0)
        #expect(black.z == 0.0)
        #expect(black.w == 1.0)
        
        let transparent = Vector4.transparent
        #expect(transparent.x == 0.0)
        #expect(transparent.y == 0.0)
        #expect(transparent.z == 0.0)
        #expect(transparent.w == 0.0)
    }
    
    @Test("Vector4 homogeneous coordinates")
    func testHomogeneousCoordinates() throws {
        // Test 3D point conversion
        let point3D = Vector3(2.0, 3.0, 4.0)
        let point4D = Vector4(point3D, w: 1.0)
        #expect(point4D.x == 2.0)
        #expect(point4D.y == 3.0)
        #expect(point4D.z == 4.0)
        #expect(point4D.w == 1.0)
        
        // Test 3D direction conversion
        let direction3D = Vector3(1.0, 0.0, 0.0)
        let direction4D = Vector4(direction3D, w: 0.0)
        #expect(direction4D.x == 1.0)
        #expect(direction4D.y == 0.0)
        #expect(direction4D.z == 0.0)
        #expect(direction4D.w == 0.0)
        
        // Test conversion back to 3D
        let backTo3D = point4D.xyz
        #expect(backTo3D == point3D)
    }
    
    @Test("Vector4 edge cases")
    func testEdgeCases() throws {
        // Very small values
        let tiny = Vector4(Float.ulpOfOne * 10, Float.ulpOfOne * 10, Float.ulpOfOne * 10, Float.ulpOfOne * 10)
        #expect(tiny.length > 0.0)
        
        // Very large values
        let huge = Vector4(Float.greatestFiniteMagnitude / 2, Float.greatestFiniteMagnitude / 2, Float.greatestFiniteMagnitude / 2, Float.greatestFiniteMagnitude / 2)
        #expect(huge.x.isFinite)
        #expect(huge.y.isFinite)
        #expect(huge.z.isFinite)
        #expect(huge.w.isFinite)
        
        // NaN and infinity
        let nanVec = Vector4(Float.nan, Float.nan, Float.nan, Float.nan)
        #expect(nanVec.x.isNaN)
        #expect(nanVec.y.isNaN)
        #expect(nanVec.z.isNaN)
        #expect(nanVec.w.isNaN)
        
        let infVec = Vector4(Float.infinity, Float.infinity, Float.infinity, Float.infinity)
        #expect(infVec.x.isInfinite)
        #expect(infVec.y.isInfinite)
        #expect(infVec.z.isInfinite)
        #expect(infVec.w.isInfinite)
        
        // Test w = 0 case (homogeneous coordinates)
        let zeroW = Vector4(1.0, 2.0, 3.0, 0.0)
        #expect(zeroW.w == 0.0)
        
        // Test very small w
        let tinyW = Vector4(1.0, 2.0, 3.0, Float.ulpOfOne)
        #expect(tinyW.w > 0.0)
        #expect(tinyW.w.isFinite)
    }
    
    @Test("Vector4 Codable")
    func testCodable() throws {
        let original = Vector4(1.5, -2.7, 3.9, 4.2)
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Vector4.self, from: data)
        
        #expect(abs(decoded.x - original.x) < 0.001)
        #expect(abs(decoded.y - original.y) < 0.001)
        #expect(abs(decoded.z - original.z) < 0.001)
        #expect(abs(decoded.w - original.w) < 0.001)
    }
    
    @Test("Vector4 Equatable")
    func testEquatable() throws {
        let v1 = Vector4(1.0, 2.0, 3.0, 4.0)
        let v2 = Vector4(1.0, 2.0, 3.0, 4.0)
        let v3 = Vector4(1.0, 2.0, 3.0, 5.0)
        
        #expect(v1 == v2)
        #expect(v1 != v3)
        #expect(v2 != v3)
    }
    
    @Test("Vector4 mathematical properties")
    func testMathematicalProperties() throws {
        let a = Vector4(1, 2, 3, 4)
        let b = Vector4(5, 6, 7, 8)
        let c = Vector4(9, 10, 11, 12)
        
        // Commutativity: a + b == b + a
        #expect(a + b == b + a)
        
        // Associativity: (a + b) + c == a + (b + c)
        #expect((a + b) + c == a + (b + c))
        
        // Distributivity: k * (a + b) == k * a + k * b
        let k: Float = 2.5
        #expect(k * (a + b) == k * a + k * b)
        
        // Dot product properties
        #expect(a.dot(b) == b.dot(a)) // Commutative
        #expect(a.dot(b + c) == a.dot(b) + a.dot(c)) // Distributive
        
        // Length properties
        #expect(abs((k * a).length - abs(k) * a.length) < 0.001)
        #expect((a + b).length <= a.length + b.length) // Triangle inequality
    }
    
    @Test("Vector4 regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        let v1 = Vector4(0.000001, 0.000001, 0.000001, 0.000001)
        let v2 = Vector4(1000000.0, 1000000.0, 1000000.0, 1000000.0)
        
        // Very small values should still work
        #expect(v1.length > 0.0)
        #expect(v1.length.isFinite)
        
        // Very large values should still work
        #expect(v2.length.isFinite)
        #expect(v2.length > 0.0)
        
        // Operations between very different magnitudes
        let sum = v1 + v2
        #expect(sum.x.isFinite)
        #expect(sum.y.isFinite)
        #expect(sum.z.isFinite)
        #expect(sum.w.isFinite)
        
        let diff = v2 - v1
        #expect(diff.x.isFinite)
        #expect(diff.y.isFinite)
        #expect(diff.z.isFinite)
        #expect(diff.w.isFinite)
    }
    
    @Test("Vector4 integration tests")
    func testIntegrationTests() throws {
        // Test complex sequences of operations
        let start = Vector4(1.0, 1.0, 1.0, 1.0)
        var current = start
        
        // Perform a series of transformations
        for i in 1...10 {
            current = current + Vector4(Float(i), Float(i), Float(i), Float(i))
            current = current * 1.1
            current = current.normalized
        }
        
        // Final result should be finite and normalized
        #expect(current.length.isFinite)
        #expect(abs(current.length - 1.0) < 0.1) // Allow some tolerance for accumulated errors
        #expect(current.x.isFinite)
        #expect(current.y.isFinite)
        #expect(current.z.isFinite)
        #expect(current.w.isFinite)
    }
}
