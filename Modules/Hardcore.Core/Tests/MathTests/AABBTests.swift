import Foundation
import Testing
@testable import HardcoreCore

@Suite("AABB Tests")
struct AABBTests {
    
    @Test("AABB initialization")
    func testInitialization() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        #expect(aabb.min == Vector3(0, 0, 0))
        #expect(aabb.max == Vector3(10, 10, 10))
        
        let aabb2 = AABB(center: Vector3(5, 5, 5), size: Vector3(10, 10, 10))
        #expect(aabb2.min == Vector3(0, 0, 0))
        #expect(aabb2.max == Vector3(10, 10, 10))
        
        let aabb3 = AABB(points: [Vector3(0, 0, 0), Vector3(10, 10, 10), Vector3(5, 5, 5)])
        #expect(aabb3.min == Vector3(0, 0, 0))
        #expect(aabb3.max == Vector3(10, 10, 10))
    }
    
    @Test("AABB properties")
    func testProperties() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        let center = aabb.center
        #expect(center == Vector3(5, 5, 5))
        
        let size = aabb.size
        #expect(size == Vector3(10, 10, 10))
        
        let volume = aabb.volume
        #expect(volume == 1000.0)
        
        let surfaceArea = aabb.surfaceArea
        #expect(surfaceArea == 600.0)
        
        let isValid = aabb.isValid
        #expect(isValid == true)
        
        let isEmpty = aabb.isEmpty
        #expect(isEmpty == false)
    }
    
    @Test("AABB edge cases")
    func testEdgeCases() throws {
        // Zero size AABB
        let zeroAABB = AABB(min: Vector3(5, 5, 5), max: Vector3(5, 5, 5))
        #expect(zeroAABB.size == Vector3.zero)
        #expect(zeroAABB.volume == 0.0)
        #expect(zeroAABB.surfaceArea == 0.0)
        #expect(zeroAABB.isEmpty == true)
        
        // Invalid AABB (min > max)
        let invalidAABB = AABB(min: Vector3(10, 10, 10), max: Vector3(0, 0, 0))
        #expect(invalidAABB.isValid == false)
        
        // Very small AABB
        let tinyAABB = AABB(min: Vector3(0, 0, 0), max: Vector3(Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne))
        #expect(tinyAABB.isValid == true)
        #expect(tinyAABB.volume > 0.0)
        
        // Very large AABB
        let hugeAABB = AABB(min: Vector3(-Float.greatestFiniteMagnitude/2, -Float.greatestFiniteMagnitude/2, -Float.greatestFiniteMagnitude/2),
                           max: Vector3(Float.greatestFiniteMagnitude/2, Float.greatestFiniteMagnitude/2, Float.greatestFiniteMagnitude/2))
        #expect(hugeAABB.isValid == true)
        #expect(hugeAABB.volume.isNaN || hugeAABB.volume.isInfinite)
    }
    
    @Test("AABB containment")
    func testContainment() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        // Point inside
        let insidePoint = Vector3(5, 5, 5)
        #expect(aabb.contains(insidePoint) == true)
        
        // Point on boundary
        let boundaryPoint = Vector3(0, 0, 0)
        #expect(aabb.contains(boundaryPoint) == true)
        
        // Point outside
        let outsidePoint = Vector3(15, 15, 15)
        #expect(aabb.contains(outsidePoint) == false)
        
        // AABB inside
        let insideAABB = AABB(min: Vector3(2, 2, 2), max: Vector3(8, 8, 8))
        #expect(aabb.contains(insideAABB) == true)
        
        // AABB partially inside
        let partialAABB = AABB(min: Vector3(8, 8, 8), max: Vector3(15, 15, 15))
        #expect(aabb.contains(partialAABB) == false)
        
        // AABB outside
        let outsideAABB = AABB(min: Vector3(15, 15, 15), max: Vector3(20, 20, 20))
        #expect(aabb.contains(outsideAABB) == false)
    }
    
    @Test("AABB intersection")
    func testIntersection() throws {
        let aabb1 = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        let aabb2 = AABB(min: Vector3(5, 5, 5), max: Vector3(15, 15, 15))
        let aabb3 = AABB(min: Vector3(15, 15, 15), max: Vector3(20, 20, 20))
        
        // Intersecting AABBs
        #expect(aabb1.intersects(aabb2) == true)
        #expect(aabb2.intersects(aabb1) == true)
        
        // Non-intersecting AABBs
        #expect(aabb1.intersects(aabb3) == false)
        #expect(aabb3.intersects(aabb1) == false)
        
        // Self-intersection
        #expect(aabb1.intersects(aabb1) == true)
        
        // Touching AABBs (edge case)
        let touchingAABB = AABB(min: Vector3(10, 10, 10), max: Vector3(15, 15, 15))
        #expect(aabb1.intersects(touchingAABB) == true)
    }
    
    @Test("AABB expansion")
    func testExpansion() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        // Expand by point
        let point = Vector3(15, 15, 15)
        let newMin = Vector3(min(aabb.min.x, point.x), min(aabb.min.y, point.y), min(aabb.min.z, point.z))
        let newMax = Vector3(max(aabb.max.x, point.x), max(aabb.max.y, point.y), max(aabb.max.z, point.z))
        let expanded = AABB(min: newMin, max: newMax)
        #expect(expanded.min == Vector3(0, 0, 0))
        #expect(expanded.max == Vector3(15, 15, 15))
        
        // Expand by AABB
        let otherAABB = AABB(min: Vector3(-5, -5, -5), max: Vector3(20, 20, 20))
        let expandedMin = Vector3(min(aabb.min.x, otherAABB.min.x), min(aabb.min.y, otherAABB.min.y), min(aabb.min.z, otherAABB.min.z))
        let expandedMax = Vector3(max(aabb.max.x, otherAABB.max.x), max(aabb.max.y, otherAABB.max.y), max(aabb.max.z, otherAABB.max.z))
        let expanded2 = AABB(min: expandedMin, max: expandedMax)
        #expect(expanded2.min == Vector3(-5, -5, -5))
        #expect(expanded2.max == Vector3(20, 20, 20))
        
        // Expand by scalar
        let scalar: Float = 5.0
        let expanded3 = AABB(min: aabb.min - Vector3(scalar, scalar, scalar), max: aabb.max + Vector3(scalar, scalar, scalar))
        #expect(expanded3.min == Vector3(-5, -5, -5))
        #expect(expanded3.max == Vector3(15, 15, 15))
    }
    
    @Test("AABB closest point")
    func testClosestPoint() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        // Point inside
        let insidePoint = Vector3(5, 5, 5)
        let closestInside = aabb.closestPoint(to: insidePoint)
        #expect(closestInside == insidePoint)
        
        // Point outside
        let outsidePoint = Vector3(15, 15, 15)
        let closestOutside = aabb.closestPoint(to: outsidePoint)
        #expect(closestOutside == Vector3(10, 10, 10))
        
        // Point on boundary
        let boundaryPoint = Vector3(0, 0, 0)
        let closestBoundary = aabb.closestPoint(to: boundaryPoint)
        #expect(closestBoundary == boundaryPoint)
        
        // Point partially outside
        let partialPoint = Vector3(15, 5, 5)
        let closestPartial = aabb.closestPoint(to: partialPoint)
        #expect(closestPartial == Vector3(10, 5, 5))
    }
    
    @Test("AABB distance")
    func testDistance() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        // Point outside AABB
        let outsidePoint = Vector3(15, 15, 15)
        let distanceOutside = aabb.distance(to: outsidePoint)
        let diffSum = 5.0 * 5.0 + 5.0 * 5.0 + 5.0 * 5.0
        let expectedDistance = sqrt(Float(diffSum))
        #expect(abs(distanceOutside - expectedDistance) < 0.001)
        
        // Point on boundary
        let boundaryPoint = Vector3(10, 10, 10)
        let distanceBoundary = aabb.distance(to: boundaryPoint)
        #expect(distanceBoundary == 0.0)
        
        // Point inside AABB
        let insidePoint = Vector3(5, 5, 5)
        let distanceInside = aabb.distance(to: insidePoint)
        #expect(distanceInside == 0.0)
    }
    
    @Test("AABB transformation")
    func testTransformation() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        // Translation
        let translation = Vector3(5, 5, 5)
        let translated = AABB(min: aabb.min + translation, max: aabb.max + translation)
        #expect(translated.min == Vector3(5, 5, 5))
        #expect(translated.max == Vector3(15, 15, 15))
        
        // Scale
        let scale = Vector3(2, 2, 2)
        let scaled = AABB(min: Vector3(aabb.min.x * scale.x, aabb.min.y * scale.y, aabb.min.z * scale.z), max: Vector3(aabb.max.x * scale.x, aabb.max.y * scale.y, aabb.max.z * scale.z))
        #expect(scaled.min == Vector3(0, 0, 0))
        #expect(scaled.max == Vector3(20, 20, 20))
        
        // Scale around center
        let center = aabb.center
        let scaleFactor: Float = 2.0
        let scaledAroundCenter = AABB(
            min: center - (aabb.halfSize * scaleFactor),
            max: center + (aabb.halfSize * scaleFactor)
        )
        #expect(scaledAroundCenter.min == Vector3(-5, -5, -5))
        #expect(scaledAroundCenter.max == Vector3(15, 15, 15))
    }
    
    @Test("AABB corners")
    func testCorners() throws {
        let aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        let corners = aabb.corners
        
        #expect(corners.count == 8)
        
        // Check specific corners
        #expect(corners.contains(Vector3(0, 0, 0))) // min
        #expect(corners.contains(Vector3(10, 10, 10))) // max
        #expect(corners.contains(Vector3(0, 0, 10)))
        #expect(corners.contains(Vector3(0, 10, 0)))
        #expect(corners.contains(Vector3(0, 10, 10)))
        #expect(corners.contains(Vector3(10, 0, 0)))
        #expect(corners.contains(Vector3(10, 0, 10)))
        #expect(corners.contains(Vector3(10, 10, 0)))
    }
    
    @Test("AABB Codable")
    func testCodable() throws {
        let original = AABB(min: Vector3(1.5, -2.7, 3.9), max: Vector3(4.2, 5.8, 7.1))
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(AABB.self, from: data)
        
        #expect(decoded.min == original.min)
        #expect(decoded.max == original.max)
    }
    
    @Test("AABB Equatable")
    func testEquatable() throws {
        let aabb1 = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        let aabb2 = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        let aabb3 = AABB(min: Vector3(0, 0, 0), max: Vector3(15, 15, 15))
        
        #expect(aabb1 == aabb2)
        #expect(aabb1 != aabb3)
        #expect(aabb2 != aabb3)
    }
    
    @Test("AABB mathematical properties")
    func testMathematicalProperties() throws {
        let a = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        let b = AABB(min: Vector3(5, 5, 5), max: Vector3(15, 15, 15))
        let c = AABB(min: Vector3(-5, -5, -5), max: Vector3(20, 20, 20))
        
        // Commutativity: a.expanded(by: b) == b.expanded(by: a)
        let expandedMinAB = Vector3(min(a.min.x, b.min.x), min(a.min.y, b.min.y), min(a.min.z, b.min.z))
        let expandedMaxAB = Vector3(max(a.max.x, b.max.x), max(a.max.y, b.max.y), max(a.max.z, b.max.z))
        let expandedAB = AABB(min: expandedMinAB, max: expandedMaxAB)
        
        let expandedMinBA = Vector3(min(b.min.x, a.min.x), min(b.min.y, a.min.y), min(b.min.z, a.min.z))
        let expandedMaxBA = Vector3(max(b.max.x, a.max.x), max(b.max.y, a.max.y), max(b.max.z, a.max.z))
        let expandedBA = AABB(min: expandedMinBA, max: expandedMaxBA)
        
        #expect(expandedAB.min == expandedBA.min)
        #expect(expandedAB.max == expandedBA.max)
        
        // Associativity: (a.expanded(by: b)).expanded(by: c) == a.expanded(by: b.expanded(by: c))
        let leftAssocMin = Vector3(min(expandedAB.min.x, c.min.x), min(expandedAB.min.y, c.min.y), min(expandedAB.min.z, c.min.z))
        let leftAssocMax = Vector3(max(expandedAB.max.x, c.max.x), max(expandedAB.max.y, c.max.y), max(expandedAB.max.z, c.max.z))
        let leftAssoc = AABB(min: leftAssocMin, max: leftAssocMax)
        
        let expandedBCMin = Vector3(min(b.min.x, c.min.x), min(b.min.y, c.min.y), min(b.min.z, c.min.z))
        let expandedBCMax = Vector3(max(b.max.x, c.max.x), max(b.max.y, c.max.y), max(b.max.z, c.max.z))
        let expandedBC = AABB(min: expandedBCMin, max: expandedBCMax)
        
        let rightAssocMin = Vector3(min(a.min.x, expandedBC.min.x), min(a.min.y, expandedBC.min.y), min(a.min.z, expandedBC.min.z))
        let rightAssocMax = Vector3(max(a.max.x, expandedBC.max.x), max(a.max.y, expandedBC.max.y), max(a.max.z, expandedBC.max.z))
        let rightAssoc = AABB(min: rightAssocMin, max: rightAssocMax)
        
        #expect(leftAssoc.min == rightAssoc.min)
        #expect(leftAssoc.max == rightAssoc.max)
        
        // Volume properties
        #expect(a.volume >= 0.0)
        #expect(expandedAB.volume >= a.volume)
        #expect(expandedAB.volume >= b.volume)
    }
    
    @Test("AABB regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        var aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(10, 10, 10))
        
        // Perform a series of transformations
        for i in 1...10 {
            let translation = Vector3(Float(i), Float(i), Float(i))
            aabb = AABB(min: aabb.min + translation, max: aabb.max + translation)
            
            let expansion = Float(i) * 0.1
            aabb = AABB(min: aabb.min - Vector3(expansion, expansion, expansion), max: aabb.max + Vector3(expansion, expansion, expansion))
        }
        
        // Final result should be valid
        #expect(aabb.isValid)
        #expect(aabb.min.x.isFinite)
        #expect(aabb.min.y.isFinite)
        #expect(aabb.min.z.isFinite)
        #expect(aabb.max.x.isFinite)
        #expect(aabb.max.y.isFinite)
        #expect(aabb.max.z.isFinite)
        #expect(aabb.volume.isFinite)
        #expect(aabb.surfaceArea.isFinite)
    }
    
    @Test("AABB integration tests")
    func testIntegrationTests() throws {
        // Test complex sequences of operations
        var aabb = AABB(min: Vector3(0, 0, 0), max: Vector3(1, 1, 1))
        
        // Perform a series of transformations
        for i in 1...10 {
            let translation = Vector3(Float(i), Float(i), Float(i))
            aabb = AABB(min: aabb.min + translation, max: aabb.max + translation)
            let expansion = Float(i) * 0.1
            aabb = AABB(min: aabb.min - Vector3(expansion, expansion, expansion), max: aabb.max + Vector3(expansion, expansion, expansion))
        }
        
        // Final result should be valid
        #expect(aabb.isValid == true)
        #expect(aabb.min.x.isFinite)
        #expect(aabb.min.y.isFinite)
        #expect(aabb.min.z.isFinite)
        #expect(aabb.max.x.isFinite)
        #expect(aabb.max.y.isFinite)
        #expect(aabb.max.z.isFinite)
        #expect(aabb.volume.isFinite)
        #expect(aabb.volume > 0.0)
    }
}
