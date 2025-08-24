import Foundation
import Testing
@testable import HardcoreCore

@Suite("Vector3 Tests")
struct Vector3Tests {
    
    @Test("Vector3 initialization")
    func testInitialization() throws {
        let v1 = Vector3(1.0, 2.0, 3.0)
        #expect(v1.x == 1.0)
        #expect(v1.y == 2.0)
        #expect(v1.z == 3.0)
        
        let v2 = Vector3(3.5, -4.2, 7.8)
        #expect(v2.x == 3.5)
        #expect(v2.y == -4.2)
        #expect(v2.z == 7.8)
        
        let zero = Vector3.zero
        #expect(zero.x == 0.0)
        #expect(zero.y == 0.0)
        #expect(zero.z == 0.0)
        
        // Test Vector2 + z constructor
        let v2d = Vector2(2.0, 3.0)
        let v3 = Vector3(v2d.x, v2d.y, 4.0)
        #expect(v3.x == 2.0)
        #expect(v3.y == 3.0)
        #expect(v3.z == 4.0)
    }
    
    @Test("Vector3 basic operations")
    func testBasicOperations() throws {
        let v1 = Vector3(1.0, 2.0, 3.0)
        let v2 = Vector3(4.0, 5.0, 6.0)
        
        // Addition
        let sum = v1 + v2
        #expect(sum.x == 5.0)
        #expect(sum.y == 7.0)
        #expect(sum.z == 9.0)
        
        // Subtraction
        let diff = v2 - v1
        #expect(diff.x == 3.0)
        #expect(diff.y == 3.0)
        #expect(diff.z == 3.0)
        
        // Scalar multiplication
        let scaled = v1 * 2.0
        #expect(scaled.x == 2.0)
        #expect(scaled.y == 4.0)
        #expect(scaled.z == 6.0)
        
        // Scalar division
        let divided = v2 / 2.0
        #expect(divided.x == 2.0)
        #expect(divided.y == 2.5)
        #expect(divided.z == 3.0)
    }
    
    @Test("Vector3 length and normalization")
    func testLengthAndNormalization() throws {
        let v = Vector3(3.0, 4.0, 5.0)
        
        let length = v.length
        let sum = 3.0 * 3.0 + 4.0 * 4.0 + 5.0 * 5.0
        let expectedLength = sqrt(Float(sum))
        #expect(abs(length - expectedLength) < 0.001)
        
        let lengthSquared = v.lengthSquared
        #expect(lengthSquared == 50.0)
        
        let normalized = v.normalized
        #expect(abs(normalized.length - 1.0) < 0.001)
        
        // Test that normalized vector points in the same direction
        let dot = v.dot(normalized)
        #expect(dot > 0.0)
    }
    
    @Test("Vector3 dot product")
    func testDotProduct() throws {
        let v1 = Vector3(1.0, 2.0, 3.0)
        let v2 = Vector3(4.0, 5.0, 6.0)
        
        let dot = v1.dot(v2)
        #expect(dot == 32.0)
        
        // Test perpendicular vectors
        let perp1 = Vector3(1.0, 0.0, 0.0)
        let perp2 = Vector3(0.0, 1.0, 0.0)
        #expect(perp1.dot(perp2) == 0.0)
    }
    
    @Test("Vector3 cross product")
    func testCrossProduct() throws {
        let v1 = Vector3(1.0, 0.0, 0.0)
        let v2 = Vector3(0.0, 1.0, 0.0)
        
        let cross = v1.cross(v2)
        #expect(cross.x == 0.0)
        #expect(cross.y == 0.0)
        #expect(cross.z == 1.0)
        
        // Test anti-commutativity
        let cross2 = v2.cross(v1)
        #expect(cross2.x == 0.0)
        #expect(cross2.y == 0.0)
        #expect(cross2.z == -1.0)
    }
    
    @Test("Vector3 distance")
    func testDistance() throws {
        let v1 = Vector3(1.0, 2.0, 3.0)
        let v2 = Vector3(4.0, 6.0, 8.0)
        
        let distance = v1.distance(to: v2)
        let diffSum = 3.0 * 3.0 + 4.0 * 4.0 + 5.0 * 5.0
        let expectedDistance = sqrt(Float(diffSum))
        #expect(abs(distance - expectedDistance) < 0.001)
        
        let distanceSquared = v1.distanceSquared(to: v2)
        #expect(distanceSquared == 50.0)
    }
    
    @Test("Vector3 lerp")
    func testLerp() throws {
        let v1 = Vector3(0.0, 0.0, 0.0)
        let v2 = Vector3(10.0, 20.0, 30.0)
        
        let halfway = lerp(v1, v2, t: 0.5)
        #expect(abs(halfway.x - 5.0) < 0.001)
        #expect(abs(halfway.y - 10.0) < 0.001)
        #expect(abs(halfway.z - 15.0) < 0.001)
    }
    
    @Test("Vector3 clamping")
    func testClamping() throws {
        let v = Vector3(5.0, -3.0, 7.0)
        
        let clamped = v.clamped(min: -2.0, max: 3.0)
        #expect(clamped.x == 3.0)
        #expect(clamped.y == -2.0)
        #expect(clamped.z == 3.0)
    }
    
    @Test("Vector3 reflection")
    func testReflection() throws {
        let v = Vector3(1.0, -1.0, 0.0)
        let normal = Vector3(0.0, 1.0, 0.0).normalized
        
        let reflected = v.reflected(around: normal)
        #expect(abs(reflected.x - 1.0) < 0.001)
        #expect(abs(reflected.y - 1.0) < 0.001)
        #expect(abs(reflected.z) < 0.001)
        
        // Test reflection off different normal
        let normal2 = Vector3(1.0, 0.0, 0.0).normalized
        let reflected2 = v.reflected(around: normal2)
        #expect(abs(reflected2.x - (-1.0)) < 0.001)
        #expect(abs(reflected2.y - (-1.0)) < 0.001)
        #expect(abs(reflected2.z) < 0.001)
    }
    
    @Test("Vector3 projection")
    func testProjection() throws {
        let v = Vector3(3.0, 4.0, 5.0)
        let onto = Vector3(1.0, 0.0, 0.0)
        
        let projected = v.projected(onto: onto)
        #expect(abs(projected.x - 3.0) < 0.001)
        #expect(abs(projected.y - 0.0) < 0.001)
        #expect(abs(projected.z - 0.0) < 0.001)
    }
    
    @Test("Vector3 angle")
    func testAngle() throws {
        let v1 = Vector3(1.0, 0.0, 0.0)
        let v2 = Vector3(0.0, 1.0, 0.0)
        
        let angle = v1.angle(to: v2)
        #expect(abs(angle - Float.pi / 2) < 0.001)
    }
    
    @Test("Vector3 constants")
    func testConstants() throws {
        let zero = Vector3.zero
        #expect(zero.x == 0.0)
        #expect(zero.y == 0.0)
        #expect(zero.z == 0.0)
        
        let one = Vector3.one
        #expect(one.x == 1.0)
        #expect(one.y == 1.0)
        #expect(one.z == 1.0)
        
        let right = Vector3.right
        #expect(right.x == 1.0)
        #expect(right.y == 0.0)
        #expect(right.z == 0.0)
        
        let up = Vector3.up
        #expect(up.x == 0.0)
        #expect(up.y == 1.0)
        #expect(up.z == 0.0)
        
        let forward = Vector3.forward
        #expect(forward.x == 0.0)
        #expect(forward.y == 0.0)
        #expect(forward.z == -1.0)
    }
    
    @Test("Vector3 edge cases")
    func testEdgeCases() throws {
        // Very small values
        let tiny = Vector3(Float.ulpOfOne * 10, Float.ulpOfOne * 10, Float.ulpOfOne * 10)
        #expect(tiny.length > 0.0)
        
        // Very large values
        let huge = Vector3(Float.greatestFiniteMagnitude / 2, Float.greatestFiniteMagnitude / 2, Float.greatestFiniteMagnitude / 2)
        #expect(huge.x.isFinite)
        #expect(huge.y.isFinite)
        #expect(huge.z.isFinite)
        
        // NaN and infinity
        let nanVec = Vector3(Float.nan, Float.nan, Float.nan)
        #expect(nanVec.x.isNaN)
        #expect(nanVec.y.isNaN)
        #expect(nanVec.z.isNaN)
        
        let infVec = Vector3(Float.infinity, Float.infinity, Float.infinity)
        #expect(infVec.x.isInfinite)
        #expect(infVec.y.isInfinite)
        #expect(infVec.z.isInfinite)
    }
    
    @Test("Vector3 Codable")
    func testCodable() throws {
        let original = Vector3(1.5, -2.7, 3.9)
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Vector3.self, from: data)
        
        #expect(abs(decoded.x - original.x) < 0.001)
        #expect(abs(decoded.y - original.y) < 0.001)
        #expect(abs(decoded.z - original.z) < 0.001)
    }
    
    @Test("Vector3 Equatable")
    func testEquatable() throws {
        let v1 = Vector3(1.0, 2.0, 3.0)
        let v2 = Vector3(1.0, 2.0, 3.0)
        let v3 = Vector3(1.0, 2.0, 4.0)
        
        #expect(v1 == v2)
        #expect(v1 != v3)
        #expect(v2 != v3)
    }
    
    @Test("Vector3 mathematical properties")
    func testMathematicalProperties() throws {
        let a = Vector3(1, 2, 3)
        let b = Vector3(4, 5, 6)
        let c = Vector3(7, 8, 9)
        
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
        
        // Cross product properties
        #expect(a.cross(b) == -(b.cross(a))) // Anti-commutative
        #expect(a.cross(b + c) == a.cross(b) + a.cross(c)) // Distributive
        
        // Length properties
        #expect(abs((k * a).length - abs(k) * a.length) < 0.001)
        #expect((a + b).length <= a.length + b.length) // Triangle inequality
    }
    
    @Test("Vector3 regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        let v1 = Vector3(0.000001, 0.000001, 0.000001)
        let v2 = Vector3(1000000.0, 1000000.0, 1000000.0)
        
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
        
        let diff = v2 - v1
        #expect(diff.x.isFinite)
        #expect(diff.y.isFinite)
        #expect(diff.z.isFinite)
    }
    
    @Test("Vector3 integration tests")
    func testIntegrationTests() throws {
        // Test complex sequences of operations
        let start = Vector3(1.0, 1.0, 1.0)
        var current = start
        
        // Perform a series of transformations
        for i in 1...10 {
            current = current + Vector3(Float(i), Float(i), Float(i))
            current = current * 1.1
            current = current.normalized
        }
        
        // Final result should be finite and normalized
        #expect(current.length.isFinite)
        #expect(abs(current.length - 1.0) < 0.1) // Allow some tolerance for accumulated errors
        #expect(current.x.isFinite)
        #expect(current.y.isFinite)
        #expect(current.z.isFinite)
    }
}
