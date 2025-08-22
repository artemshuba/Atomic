import Foundation
import Testing
@testable import HardcoreCore

@Suite("Vector2 Tests")
struct Vector2Tests {
    
    @Test("Vector2 initialization")
    func testInitialization() throws {
        let v1 = Vector2(1.0, 2.0)
        #expect(v1.x == 1.0)
        #expect(v1.y == 2.0)
        
        let v2 = Vector2(3.5, -4.2)
        #expect(v2.x == 3.5)
        #expect(v2.y == -4.2)
        
        let zero = Vector2.zero
        #expect(zero.x == 0.0)
        #expect(zero.y == 0.0)
    }
    
    @Test("Vector2 basic operations")
    func testBasicOperations() throws {
        let v1 = Vector2(1.0, 2.0)
        let v2 = Vector2(3.0, 4.0)
        
        // Addition
        let sum = v1 + v2
        #expect(sum.x == 4.0)
        #expect(sum.y == 6.0)
        
        // Subtraction
        let diff = v2 - v1
        #expect(diff.x == 2.0)
        #expect(diff.y == 2.0)
        
        // Scalar multiplication
        let scaled = v1 * 2.0
        #expect(scaled.x == 2.0)
        #expect(scaled.y == 4.0)
        
        // Scalar division
        let divided = v2 / 2.0
        #expect(divided.x == 1.5)
        #expect(divided.y == 2.0)
    }
    
    @Test("Vector2 component-wise operations")
    func testComponentWiseOperations() throws {
        let v1 = Vector2(2.0, 3.0)
        let v2 = Vector2(4.0, 5.0)
        
        // Component-wise multiplication
        let componentProduct = Vector2(v1.x * v2.x, v1.y * v2.y)
        #expect(componentProduct.x == 8.0)
        #expect(componentProduct.y == 15.0)
        
        // Component-wise division
        let componentQuotient = Vector2(v2.x / v1.x, v2.y / v1.y)
        #expect(componentQuotient.x == 2.0)
        #expect(abs(componentQuotient.y - 5.0 / 3.0) < 0.001)
    }
    
    @Test("Vector2 length and normalization")
    func testLengthAndNormalization() throws {
        let v = Vector2(3.0, 4.0)
        
        let length = v.length
        #expect(abs(length - 5.0) < 0.001)
        
        let lengthSquared = v.lengthSquared
        #expect(lengthSquared == 25.0)
        
        let normalized = v.normalized
        #expect(abs(normalized.length - 1.0) < 0.001)
        #expect(abs(normalized.x - 0.6) < 0.001)
        #expect(abs(normalized.y - 0.8) < 0.001)
    }
    
    @Test("Vector2 dot product")
    func testDotProduct() throws {
        let v1 = Vector2(1.0, 2.0)
        let v2 = Vector2(3.0, 4.0)
        
        let dot = v1.dot(v2)
        #expect(dot == 11.0)
        
        // Test perpendicular vectors
        let perp1 = Vector2(1.0, 0.0)
        let perp2 = Vector2(0.0, 1.0)
        #expect(perp1.dot(perp2) == 0.0)
    }
    
    @Test("Vector2 distance")
    func testDistance() throws {
        let v1 = Vector2(0.0, 0.0)
        let v2 = Vector2(3.0, 4.0)
        
        let distance = v1.distance(to: v2)
        #expect(abs(distance - 5.0) < 0.001)
        
        let distanceSquared = v1.distanceSquared(to: v2)
        #expect(distanceSquared == 25.0)
    }
    
    @Test("Vector2 lerp")
    func testLerp() throws {
        let v1 = Vector2(0.0, 0.0)
        let v2 = Vector2(10.0, 20.0)
        
        let halfway = lerp(v1, v2, t: 0.5)
        #expect(abs(halfway.x - 5.0) < 0.001)
        #expect(abs(halfway.y - 10.0) < 0.001)
        
        let quarter = lerp(v1, v2, t: 0.25)
        #expect(abs(quarter.x - 2.5) < 0.001)
        #expect(abs(quarter.y - 5.0) < 0.001)
    }
    
    @Test("Vector2 clamping")
    func testClamping() throws {
        let v = Vector2(5.0, -3.0)
        
        let clamped = v.clamped(min: -2.0, max: 3.0)
        #expect(clamped.x == 3.0)
        #expect(clamped.y == -2.0)
        
        let v2 = Vector2(1.0, 2.0)
        let clamped2 = v2.clamped(min: -1.0, max: 1.0)
        #expect(clamped2.x == 1.0)
        #expect(clamped2.y == 1.0)
    }
    
    @Test("Vector2 reflection")
    func testReflection() throws {
        let v = Vector2(1.0, 1.0)
        let normal = Vector2(0.0, 1.0).normalized
        
        // Calculate reflection manually since Vector2 doesn't have reflected method
        let dot = v.dot(normal)
        let reflected = v - normal * (2.0 * dot)
        #expect(abs(reflected.x - 1.0) < 0.001)
        #expect(abs(reflected.y - (-1.0)) < 0.001)
        
        // Test reflection off different normal
        let normal2 = Vector2(1.0, 0.0).normalized
        let dot2 = v.dot(normal2)
        let reflected2 = v - normal2 * (2.0 * dot2)
        #expect(abs(reflected2.x - (-1.0)) < 0.001)
        #expect(abs(reflected2.y - 1.0) < 0.001)
    }
    
    @Test("Vector2 projection")
    func testProjection() throws {
        let v = Vector2(3.0, 4.0)
        let onto = Vector2(1.0, 0.0)
        
        // Calculate projection manually since Vector2 doesn't have projected method
        let dot = v.dot(onto)
        let ontoLengthSquared = onto.lengthSquared
        let projected = onto * (dot / ontoLengthSquared)
        #expect(abs(projected.x - 3.0) < 0.001)
        #expect(abs(projected.y - 0.0) < 0.001)
        
        // Test projection onto unit vector
        let ontoUnit = Vector2(0.0, 1.0)
        let dotUnit = v.dot(ontoUnit)
        let projectedUnit = ontoUnit * dotUnit
        #expect(abs(projectedUnit.x - 0.0) < 0.001)
        #expect(abs(projectedUnit.y - 4.0) < 0.001)
    }
    
    @Test("Vector2 angle")
    func testAngle() throws {
        let v1 = Vector2(1.0, 0.0)
        let v2 = Vector2(0.0, 1.0)
        
        // Calculate angle manually since Vector2 doesn't have angle method
        let dot = v1.dot(v2)
        let angle = acos(dot / (v1.length * v2.length))
        #expect(abs(angle - Float.pi / 2) < 0.001)
        
        let v3 = Vector2(-1.0, 0.0)
        let dot2 = v1.dot(v3)
        let angle2 = acos(dot2 / (v1.length * v3.length))
        #expect(abs(angle2 - Float.pi) < 0.001)
    }
    
    @Test("Vector2 constants")
    func testConstants() throws {
        let zero = Vector2.zero
        #expect(zero.x == 0.0)
        #expect(zero.y == 0.0)
        
        let one = Vector2.one
        #expect(one.x == 1.0)
        #expect(one.y == 1.0)
        
        let right = Vector2.right
        #expect(right.x == 1.0)
        #expect(right.y == 0.0)
        
        let up = Vector2.up
        #expect(up.x == 0.0)
        #expect(up.y == 1.0)
    }
    
    @Test("Vector2 edge cases")
    func testEdgeCases() throws {
        // Very small values
        let tiny = Vector2(Float.ulpOfOne * 10, Float.ulpOfOne * 10)
        #expect(tiny.length > 0.0)
        
        // Very large values
        let huge = Vector2(Float.greatestFiniteMagnitude / 2, Float.greatestFiniteMagnitude / 2)
        #expect(huge.x.isFinite)
        #expect(huge.y.isFinite)
        
        // NaN and infinity
        let nanVec = Vector2(Float.nan, Float.nan)
        #expect(nanVec.x.isNaN)
        #expect(nanVec.y.isNaN)
        
        let infVec = Vector2(Float.infinity, Float.infinity)
        #expect(infVec.x.isInfinite)
        #expect(infVec.y.isInfinite)
    }
    
    @Test("Vector2 Codable")
    func testCodable() throws {
        let original = Vector2(1.5, -2.7)
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Vector2.self, from: data)
        
        #expect(abs(decoded.x - original.x) < 0.001)
        #expect(abs(decoded.y - original.y) < 0.001)
    }
    
    @Test("Vector2 Equatable")
    func testEquatable() throws {
        let v1 = Vector2(1.0, 2.0)
        let v2 = Vector2(1.0, 2.0)
        let v3 = Vector2(1.0, 3.0)
        
        #expect(v1 == v2)
        #expect(v1 != v3)
        #expect(v2 != v3)
    }
    
    @Test("Vector2 mathematical properties")
    func testMathematicalProperties() throws {
        let a = Vector2(1, 2)
        let b = Vector2(3, 4)
        let c = Vector2(5, 6)
        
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
    
    @Test("Vector2 regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        let v1 = Vector2(0.000001, 0.000001)
        let v2 = Vector2(1000000.0, 1000000.0)
        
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
        
        let diff = v2 - v1
        #expect(diff.x.isFinite)
        #expect(diff.y.isFinite)
    }
    
    @Test("Vector2 integration tests")
    func testIntegrationTests() throws {
        // Test complex sequences of operations
        let start = Vector2(1.0, 1.0)
        var current = start
        
        // Perform a series of transformations
        for i in 1...10 {
            current = current + Vector2(Float(i), Float(i))
            current = current * 1.1
            current = current.normalized
        }
        
        // Final result should be finite and normalized
        #expect(current.length.isFinite)
        #expect(abs(current.length - 1.0) < 0.1) // Allow some tolerance for accumulated errors
        #expect(current.x.isFinite)
        #expect(current.y.isFinite)
    }
}
