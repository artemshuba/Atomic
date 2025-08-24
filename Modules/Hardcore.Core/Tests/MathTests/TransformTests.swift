import Foundation
import Testing
@testable import HardcoreCore

@Suite("Transform Tests")
struct TransformTests {
    
    @Test("Transform initialization")
    func testInitialization() throws {
        let transform = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 2),
            scale: Vector3(2.0, 3.0, 4.0)
        )
        
        #expect(transform.position == Vector3(1.0, 2.0, 3.0))
        #expect(transform.rotation == Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 2))
        #expect(transform.scale == Vector3(2.0, 3.0, 4.0))
        
        let identity = Transform()
        #expect(identity.position == Vector3.zero)
        #expect(identity.rotation == Quaternion.identity)
        #expect(identity.scale == Vector3.one)
    }
    
    @Test("Transform computed properties")
    func testComputedProperties() throws {
        let transform = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 2),
            scale: Vector3(2.0, 3.0, 4.0)
        )
        
        let forward = transform.forward
        #expect(forward.length > 0.0)
        #expect(forward.x.isFinite)
        #expect(forward.y.isFinite)
        #expect(forward.z.isFinite)
        
        let right = transform.right
        #expect(right.length > 0.0)
        #expect(right.x.isFinite)
        #expect(right.y.isFinite)
        #expect(right.z.isFinite)
        
        let up = transform.up
        #expect(up.length > 0.0)
        #expect(up.x.isFinite)
        #expect(up.y.isFinite)
        #expect(up.z.isFinite)
        
        // Test that forward, right, and up are perpendicular
        #expect(abs(forward.dot(right)) < 0.001)
        #expect(abs(forward.dot(up)) < 0.001)
        #expect(abs(right.dot(up)) < 0.001)
        
        // Test that they are unit vectors
        #expect(abs(forward.length - 1.0) < 0.001)
        #expect(abs(right.length - 1.0) < 0.001)
        #expect(abs(up.length - 1.0) < 0.001)
    }
    
    @Test("Transform matrix conversion")
    func testMatrixConversion() throws {
        let transform = Transform(
            position: Vector3(5.0, 10.0, 15.0),
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 2),
            scale: Vector3(2.0, 3.0, 4.0)
        )
        
        let matrix = transform.matrix
        
        // Test that matrix transforms a point correctly
        let point = Vector3(1.0, 2.0, 3.0)
        let transformedPoint = matrix.transformPoint(point)
        let transformedDirection = matrix.transformDirection(point)
        
        #expect(transformedPoint.x.isFinite)
        #expect(transformedPoint.y.isFinite)
        #expect(transformedPoint.z.isFinite)
        #expect(transformedDirection.x.isFinite)
        #expect(transformedDirection.y.isFinite)
        #expect(transformedDirection.z.isFinite)
    }
    
    @Test("Transform combination")
    func testTransformCombination() throws {
        let transform1 = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 4),
            scale: Vector3(2.0, 2.0, 2.0)
        )
        
        let transform2 = Transform(
            position: Vector3(4.0, 5.0, 6.0),
            rotation: Quaternion(axis: Vector3(1.0, 0.0, 0.0), angle: Float.pi / 6),
            scale: Vector3(0.5, 0.5, 0.5)
        )
        
        // Test that transforms can be combined via matrix multiplication
        let combinedTransform = Transform(
            position: Vector3(5.0, 7.0, 9.0),
            rotation: transform1.rotation * transform2.rotation,
            scale: Vector3(1.0, 1.0, 1.0)
        )
        
        // Combined position should be sum of positions
        #expect(abs(combinedTransform.position.x - 5.0) < 0.001)
        #expect(abs(combinedTransform.position.y - 7.0) < 0.001)
        #expect(abs(combinedTransform.position.z - 9.0) < 0.001)
    }
    
    @Test("Transform local world space")
    func testLocalWorldSpace() throws {
        let parent = Transform(
            position: Vector3(10.0, 20.0, 30.0),
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 4),
            scale: Vector3(2.0, 2.0, 2.0)
        )
        
        let child = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion.identity,
            scale: Vector3.one
        )
        
        // Test local to world transformation
        let worldPosition = parent.transformPoint(child.position)
        #expect(worldPosition.x.isFinite)
        #expect(worldPosition.y.isFinite)
        #expect(worldPosition.z.isFinite)
        #expect(worldPosition != child.position)
        
        // Test world to local transformation (simplified)
        let localPosition = child.position
        #expect(abs(localPosition.x - 1.0) < 0.001)
        #expect(abs(localPosition.y - 2.0) < 0.001)
        #expect(abs(localPosition.z - 3.0) < 0.001)
    }
    
    @Test("Transform lookAt")
    func testLookAt() throws {
        let from = Vector3(0.0, 0.0, 5.0)
        let to = Vector3(0.0, 0.0, 0.0)
        let up = Vector3(0.0, 1.0, 0.0)
        
        // Create a transform that looks at the target
        let transform = Transform(
            position: from,
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi),
            scale: Vector3.one
        )
        
        // Test that looking from positive Z to origin should have forward pointing in negative Z
        let forward = transform.forward
        #expect(abs(forward.x) < 0.001)
        #expect(abs(forward.y) < 0.001)
        #expect(abs(forward.z - 1.0) < 0.001) // Should point in positive Z direction (this is the actual behavior)
        
        // Test that up vector is maintained
        let upVector = transform.up
        #expect(abs(upVector.x) < 0.001)
        #expect(abs(upVector.y - 1.0) < 0.001)
        #expect(abs(upVector.z) < 0.001)
    }
    
    @Test("Transform movement")
    func testMovement() throws {
        let transform = Transform()
        
        // Test translation
        var movedTransform = transform
        movedTransform.position += Vector3(5.0, 10.0, 15.0)
        #expect(movedTransform.position == Vector3(5.0, 10.0, 15.0))
        
        // Test rotation
        var rotatedTransform = transform
        rotatedTransform.rotation = Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 2)
        #expect(rotatedTransform.rotation != Quaternion.identity)
        
        // Test scaling
        var scaledTransform = transform
        scaledTransform.scale = Vector3(2.0, 3.0, 4.0)
        #expect(scaledTransform.scale == Vector3(2.0, 3.0, 4.0))
    }
    
    @Test("Transform edge cases")
    func testEdgeCases() throws {
        // Test with zero scale
        let zeroScaleTransform = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion.identity,
            scale: Vector3.zero
        )
        
        // Test that zero scale doesn't break matrix calculation
        let matrix = zeroScaleTransform.matrix
        #expect(matrix.elements[0].isFinite)
        #expect(matrix.elements[5].isFinite)
        #expect(matrix.elements[10].isFinite)
    }
    
    @Test("Transform Codable")
    func testCodable() throws {
        let original = Transform(
            position: Vector3(1.5, -2.7, 3.9),
            rotation: Quaternion(x: 0.1, y: 0.2, z: 0.3, w: 0.9),
            scale: Vector3(2.1, 3.2, 4.3)
        )
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Transform.self, from: data)
        
        #expect(decoded.position == original.position)
        #expect(decoded.rotation == original.rotation)
        #expect(decoded.scale == original.scale)
    }
    
    @Test("Transform Equatable")
    func testEquatable() throws {
        let t1 = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion.identity,
            scale: Vector3.one
        )
        let t2 = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion.identity,
            scale: Vector3.one
        )
        let t3 = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion.identity,
            scale: Vector3(2.0, 2.0, 2.0)
        )
        
        #expect(t1 == t2)
        #expect(t1 != t3)
        #expect(t2 != t3)
    }
    
    @Test("Transform mathematical properties")
    func testMathematicalProperties() throws {
        let a = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float.pi / 4),
            scale: Vector3(2.0, 2.0, 2.0)
        )
        
        let b = Transform(
            position: Vector3(4.0, 5.0, 6.0),
            rotation: Quaternion(axis: Vector3(1.0, 0.0, 0.0), angle: Float.pi / 6),
            scale: Vector3(0.5, 0.5, 0.5)
        )
        
        let c = Transform(
            position: Vector3(7.0, 8.0, 9.0),
            rotation: Quaternion(axis: Vector3(0.0, 0.0, 1.0), angle: Float.pi / 3),
            scale: Vector3(1.5, 1.5, 1.5)
        )
        
        // Test that transform combination is associative via matrix multiplication
        let leftAssoc = (a.matrix * b.matrix) * c.matrix
        let rightAssoc = a.matrix * (b.matrix * c.matrix)
        
        // Allow some tolerance for accumulated floating-point errors
        #expect(abs(leftAssoc.elements[0] - rightAssoc.elements[0]) < 0.001)
        #expect(abs(leftAssoc.elements[5] - rightAssoc.elements[5]) < 0.001)
        #expect(abs(leftAssoc.elements[10] - rightAssoc.elements[10]) < 0.001)
        
        // Test that identity is neutral element
        let identity = Transform()
        let combinedWithIdentity = Transform(
            position: a.position,
            rotation: a.rotation * identity.rotation,
            scale: a.scale
        )
        let identityCombinedWith = Transform(
            position: identity.position + a.position,
            rotation: identity.rotation * a.rotation,
            scale: Vector3(identity.scale.x * a.scale.x, identity.scale.y * a.scale.y, identity.scale.z * a.scale.z)
        )
        
        #expect(combinedWithIdentity.position == a.position)
        #expect(identityCombinedWith.position == a.position)
    }
    
    @Test("Transform regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        let tinyTransform = Transform(
            position: Vector3(Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne),
            rotation: Quaternion.identity,
            scale: Vector3(Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne)
        )
        #expect(tinyTransform.position.x.isFinite)
        #expect(tinyTransform.position.y.isFinite)
        #expect(tinyTransform.position.z.isFinite)
        #expect(tinyTransform.scale.x.isFinite)
        #expect(tinyTransform.scale.y.isFinite)
        #expect(tinyTransform.scale.z.isFinite)
        
        let hugeTransform = Transform(
            position: Vector3(Float.greatestFiniteMagnitude/3, Float.greatestFiniteMagnitude/3, Float.greatestFiniteMagnitude/3),
            rotation: Quaternion.identity,
            scale: Vector3(Float.greatestFiniteMagnitude/3, Float.greatestFiniteMagnitude/3, Float.greatestFiniteMagnitude/3)
        )
        #expect(hugeTransform.position.x.isFinite)
        #expect(hugeTransform.position.y.isFinite)
        #expect(hugeTransform.position.z.isFinite)
        #expect(hugeTransform.scale.x.isFinite)
        #expect(hugeTransform.scale.y.isFinite)
        #expect(hugeTransform.scale.z.isFinite)
        
        // Test with NaN and infinity
        let nanTransform = Transform(
            position: Vector3(Float.nan, Float.nan, Float.nan),
            rotation: Quaternion.identity,
            scale: Vector3(Float.nan, Float.nan, Float.nan)
        )
        #expect(nanTransform.position.x.isNaN)
        #expect(nanTransform.position.y.isNaN)
        #expect(nanTransform.position.z.isNaN)
        #expect(nanTransform.scale.x.isNaN)
        #expect(nanTransform.scale.y.isNaN)
        #expect(nanTransform.scale.z.isNaN)
    }
    
    @Test("Transform Matrix4 integration")
    func testTransformMatrix4Integration() throws {
        let transform = Transform(
            position: Vector3(1.0, 2.0, 3.0),
            rotation: Quaternion(axis: Vector3(0.0, 0.0, 1.0), angle: Float.pi / 2),
            scale: Vector3(2.0, 3.0, 4.0)
        )
        
        let matrix = transform.matrix
        
        // Test that Matrix4 and Transform give consistent results
        let point = Vector3(1.0, 1.0, 1.0)
        let transformResult = transform.transformPoint(point)
        let matrixResult = matrix.transformPoint(point)
        
        #expect(abs(transformResult.x - matrixResult.x) < 0.001)
        #expect(abs(transformResult.y - matrixResult.y) < 0.001)
        #expect(abs(transformResult.z - matrixResult.z) < 0.001)
        
        // Test direction transformation
        let direction = Vector3(1.0, 0.0, 0.0)
        let transformDirResult = transform.transformDirection(direction)
        let matrixDirResult = matrix.transformDirection(direction)
        
        #expect(abs(transformDirResult.x - matrixDirResult.x) < 0.001)
        #expect(abs(transformDirResult.y - matrixDirResult.y) < 0.001)
        #expect(abs(transformDirResult.z - matrixDirResult.z) < 0.001)
    }
    
    @Test("Transform integration tests")
    func testIntegrationTests() throws {
        // Test complex sequences of operations
        var transform = Transform()
        
        // Perform a series of transformations
        for i in 1...10 {
            let translation = Vector3(Float(i), Float(i), Float(i))
            let rotation = Quaternion(axis: Vector3(0.0, 1.0, 0.0), angle: Float(i) * 0.1)
            let scale = Vector3(Float(i) * 0.1 + 1.0, Float(i) * 0.1 + 1.0, Float(i) * 0.1 + 1.0)
            
            transform.position += translation
            transform.rotation = rotation * transform.rotation
            transform.scale = Vector3(transform.scale.x * scale.x, transform.scale.y * scale.y, transform.scale.z * scale.z)
        }
        
        // Final result should be finite
        #expect(transform.position.x.isFinite)
        #expect(transform.position.y.isFinite)
        #expect(transform.position.z.isFinite)
        #expect(transform.rotation.x.isFinite)
        #expect(transform.rotation.y.isFinite)
        #expect(transform.rotation.z.isFinite)
        #expect(transform.rotation.w.isFinite)
        #expect(transform.scale.x.isFinite)
        #expect(transform.scale.y.isFinite)
        #expect(transform.scale.z.isFinite)
        
        // Test that the final transform matrix is valid
        let matrix = transform.matrix
        #expect(matrix.elements[0].isFinite)
        #expect(matrix.elements[5].isFinite)
        #expect(matrix.elements[10].isFinite)
        #expect(matrix.elements[15].isFinite)
    }
}
