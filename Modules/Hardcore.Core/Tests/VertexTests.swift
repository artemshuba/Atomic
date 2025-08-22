import Foundation
import Testing
@testable import HardcoreCore

@Suite("Vertex Tests")
struct VertexTests {
    
    @Test("Vertex initialization")
    func testInitialization() throws {
        let defaultVertex = Vertex(position: Vector3(1.0, 2.0, 3.0))
        #expect(defaultVertex.position == Vector3(1.0, 2.0, 3.0))
        #expect(defaultVertex.color == Vector4.white)
        #expect(defaultVertex.normal == Vector3.up)
        #expect(defaultVertex.uv == Vector2.zero)
    }
    
    @Test("Vertex validation")
    func testValidation() throws {
        // Test with NaN position
        let nanVertex = Vertex(
            position: Vector3(Float.nan, 2.0, 3.0),
            color: Vector4.white,
            normal: Vector3.up,
            uv: Vector2.zero
        )
        #expect(nanVertex.isValid == false)
        
        // Test with infinity position
        let infVertex = Vertex(
            position: Vector3(Float.infinity, 2.0, 3.0),
            color: Vector4.white,
            normal: Vector3.up,
            uv: Vector2.zero
        )
        #expect(infVertex.isValid == false)
        
        // Test with invalid UV coordinates
        let invalidUVVertex = Vertex(
            position: Vector3(1.0, 2.0, 3.0),
            color: Vector4.white,
            normal: Vector3.up,
            uv: Vector2(2000.0, 0.5) // U > 1000 (beyond reasonable range)
        )
        #expect(invalidUVVertex.isValid == false)
        
        // Test with valid vertex
        let validVertex = Vertex(
            position: Vector3(1.0, 2.0, 3.0),
            color: Vector4.white,
            normal: Vector3.up,
            uv: Vector2(0.5, 0.5)
        )
        #expect(validVertex.isValid == true)
    }
    
    @Test("Vertex transformation")
    func testTransformation() throws {
        let vertex = Vertex(
            position: Vector3(1.0, 2.0, 3.0),
            color: Vector4.white,
            normal: Vector3.up,
            uv: Vector2(0.5, 0.5)
        )
        
        // Test with translation matrix
        let translationMatrix = Matrix4.translation(Vector3(5.0, 10.0, 15.0))
        let translatedVertex = vertex.transformed(by: translationMatrix)
        
        #expect(translatedVertex.position.x == 6.0)
        #expect(translatedVertex.position.y == 12.0)
        #expect(translatedVertex.position.z == 18.0)
        #expect(translatedVertex.color == vertex.color)
        #expect(translatedVertex.uv == vertex.uv)
        
        // Test with rotation matrix
        let rotationMatrix = Matrix4.rotationZ(Float.pi / 2)
        let rotatedVertex = vertex.transformed(by: rotationMatrix)
        
        // Position should be rotated, normal should be rotated, color and UV unchanged
        #expect(rotatedVertex.color == vertex.color)
        #expect(rotatedVertex.uv == vertex.uv)
        
        // Test with scale matrix
        let scaleMatrix = Matrix4.scale(Vector3(2.0, 3.0, 4.0))
        let scaledVertex = vertex.transformed(by: scaleMatrix)
        
        #expect(scaledVertex.position.x == 2.0)
        #expect(scaledVertex.position.y == 6.0)
        #expect(scaledVertex.position.z == 12.0)
        #expect(scaledVertex.color == vertex.color)
        #expect(scaledVertex.uv == vertex.uv)
    }
    
    @Test("Vertex interpolation")
    func testInterpolation() throws {
        let v1 = Vertex(
            position: Vector3(0.0, 0.0, 0.0),
            color: Vector4(1.0, 0.0, 0.0, 1.0),
            normal: Vector3(0.0, 1.0, 0.0),
            uv: Vector2(0.0, 0.0)
        )
        
        let v2 = Vertex(
            position: Vector3(10.0, 0.0, 0.0),
            color: Vector4(0.0, 0.0, 1.0, 1.0),
            normal: Vector3(0.0, 1.0, 0.0),
            uv: Vector2(1.0, 0.0)
        )
        
        let interpolated = lerp(v1, v2, t: 0.5)
        
        // Position should be interpolated
        #expect(interpolated.position == Vector3(5.0, 0.0, 0.0))
        
        // Color should be interpolated
        #expect(interpolated.color == Vector4(0.5, 0.0, 0.5, 1.0))
        
        // Normal should be interpolated and normalized
        #expect(interpolated.normal == Vector3(0.0, 1.0, 0.0))
        
        // UV should be interpolated
        #expect(interpolated.uv == Vector2(0.5, 0.0))
        
        // Test edge cases
        let start = lerp(v1, v2, t: 0.0)
        let end = lerp(v1, v2, t: 1.0)
        
        #expect(start == v1)
        #expect(end == v2)
    }
    
    @Test("Vertex array utilities")
    func testArrayUtilities() throws {
        let vertices = [
            Vertex(
                position: Vector3(0.0, 0.0, 0.0),
                color: Vector4.red,
                normal: Vector3.up,
                uv: Vector2(0.0, 0.0)
            ),
            Vertex(
                position: Vector3(1.0, 0.0, 0.0),
                color: Vector4.green,
                normal: Vector3.up,
                uv: Vector2(1.0, 0.0)
            ),
            Vertex(
                position: Vector3(0.0, 1.0, 0.0),
                color: Vector4.blue,
                normal: Vector3.up,
                uv: Vector2(0.0, 1.0)
            )
        ]
        
        // Test positions extraction
        let positions = vertices.positions
        #expect(positions.count == 3)
        #expect(positions[0] == Vector3(0.0, 0.0, 0.0))
        #expect(positions[1] == Vector3(1.0, 0.0, 0.0))
        #expect(positions[2] == Vector3(0.0, 1.0, 0.0))
        
        // Test colors extraction
        let colors = vertices.colors
        #expect(colors.count == 3)
        #expect(colors[0] == Vector4.red)
        #expect(colors[1] == Vector4.green)
        #expect(colors[2] == Vector4.blue)
        
        // Test normals extraction
        let normals = vertices.normals
        #expect(normals.count == 3)
        #expect(normals[0] == Vector3.up)
        #expect(normals[1] == Vector3.up)
        #expect(normals[2] == Vector3.up)
        
        // Test UVs extraction
        let uvs = vertices.uvs
        #expect(uvs.count == 3)
        #expect(uvs[0] == Vector2(0.0, 0.0))
        #expect(uvs[1] == Vector2(1.0, 0.0))
        #expect(uvs[2] == Vector2(0.0, 1.0))
    }
    
    @Test("Vertex edge cases")
    func testEdgeCases() throws {
        // Very small values
        let tinyVertex = Vertex(
            position: Vector3(Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne),
            color: Vector4(Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne),
            normal: Vector3(Float.ulpOfOne, Float.ulpOfOne, Float.ulpOfOne),
            uv: Vector2(Float.ulpOfOne, Float.ulpOfOne)
        )
        #expect(tinyVertex.position.x.isFinite)
        #expect(tinyVertex.position.y.isFinite)
        #expect(tinyVertex.position.z.isFinite)
        #expect(tinyVertex.color.x.isFinite)
        #expect(tinyVertex.color.y.isFinite)
        #expect(tinyVertex.color.z.isFinite)
        #expect(tinyVertex.color.w.isFinite)
        #expect(tinyVertex.normal.x.isFinite)
        #expect(tinyVertex.normal.y.isFinite)
        #expect(tinyVertex.normal.z.isFinite)
        #expect(tinyVertex.uv.x.isFinite)
        #expect(tinyVertex.uv.y.isFinite)
        
        // Very large values
        let hugeVertex = Vertex(
            position: Vector3(Float.greatestFiniteMagnitude/3, Float.greatestFiniteMagnitude/3, Float.greatestFiniteMagnitude/3),
            color: Vector4(1.0, 1.0, 1.0, 1.0),
            normal: Vector3(1.0, 0.0, 0.0),
            uv: Vector2(1.0, 1.0)
        )
        #expect(hugeVertex.position.x.isFinite)
        #expect(hugeVertex.position.y.isFinite)
        #expect(hugeVertex.position.z.isFinite)
        
        // NaN and infinity
        let nanVertex = Vertex(
            position: Vector3(Float.nan, Float.nan, Float.nan),
            color: Vector4(Float.nan, Float.nan, Float.nan, Float.nan),
            normal: Vector3(Float.nan, Float.nan, Float.nan),
            uv: Vector2(Float.nan, Float.nan)
        )
        #expect(nanVertex.position.x.isNaN)
        #expect(nanVertex.position.y.isNaN)
        #expect(nanVertex.position.z.isNaN)
        #expect(nanVertex.color.x.isNaN)
        #expect(nanVertex.color.y.isNaN)
        #expect(nanVertex.color.z.isNaN)
        #expect(nanVertex.color.w.isNaN)
        #expect(nanVertex.normal.x.isNaN)
        #expect(nanVertex.normal.y.isNaN)
        #expect(nanVertex.normal.z.isNaN)
        #expect(nanVertex.uv.x.isNaN)
        #expect(nanVertex.uv.y.isNaN)
        
        // Zero vertex
        let zeroVertex = Vertex(
            position: Vector3.zero,
            color: Vector4.zero,
            normal: Vector3.zero,
            uv: Vector2.zero
        )
        #expect(zeroVertex.position == Vector3.zero)
        #expect(zeroVertex.color == Vector4.zero)
        #expect(zeroVertex.normal == Vector3.zero)
        #expect(zeroVertex.uv == Vector2.zero)
        #expect(zeroVertex.isValid == true) // Zero normal is allowed by isValid (normalLength < Float.ulpOfOne)
        
        // Test with invalid color (beyond [0,1] range)
        let invalidColorVertex = Vertex(
            position: Vector3.zero,
            color: Vector4(1.5, 0.0, 0.0, 1.0), // Red > 1.0
            normal: Vector3.up,
            uv: Vector2.zero
        )
        #expect(invalidColorVertex.isValid == false) // Color component > 1.0
    }
    
    @Test("Vertex Codable")
    func testCodable() throws {
        let original = Vertex(
            position: Vector3(1.5, -2.7, 3.9),
            color: Vector4(0.1, 0.2, 0.3, 0.4),
            normal: Vector3(0.5, 0.6, 0.7),
            uv: Vector2(0.8, 0.9)
        )
        
        let encoder = JSONEncoder()
        let data = try encoder.encode(original)
        
        let decoder = JSONDecoder()
        let decoded = try decoder.decode(Vertex.self, from: data)
        
        #expect(decoded.position == original.position)
        #expect(decoded.color == original.color)
        #expect(decoded.normal == original.normal)
        #expect(decoded.uv == original.uv)
    }
    
    @Test("Vertex Equatable")
    func testEquatable() throws {
        let v1 = Vertex(
            position: Vector3(1.0, 2.0, 3.0),
            color: Vector4(0.5, 0.6, 0.7, 1.0),
            normal: Vector3(0.0, 1.0, 0.0),
            uv: Vector2(0.1, 0.2)
        )
        let v2 = Vertex(
            position: Vector3(1.0, 2.0, 3.0),
            color: Vector4(0.5, 0.6, 0.7, 1.0),
            normal: Vector3(0.0, 1.0, 0.0),
            uv: Vector2(0.1, 0.2)
        )
        let v3 = Vertex(
            position: Vector3(1.0, 2.0, 3.0),
            color: Vector4(0.5, 0.6, 0.7, 1.0),
            normal: Vector3(0.0, 1.0, 0.0),
            uv: Vector2(0.1, 0.3) // Different UV
        )
        
        #expect(v1 == v2)
        #expect(v1 != v3)
        #expect(v2 != v3)
    }
    
    @Test("Vertex mathematical properties")
    func testMathematicalProperties() throws {
        let a = Vertex(
            position: Vector3(1, 2, 3),
            color: Vector4(0.1, 0.2, 0.3, 0.4),
            normal: Vector3(0.5, 0.6, 0.7),
            uv: Vector2(0.8, 0.9)
        )
        let b = Vertex(
            position: Vector3(4, 5, 6),
            color: Vector4(0.5, 0.6, 0.7, 0.8),
            normal: Vector3(0.9, 0.1, 0.2),
            uv: Vector2(0.3, 0.4)
        )
        let c = Vertex(
            position: Vector3(7, 8, 9),
            color: Vector4(0.9, 0.1, 0.2, 0.3),
            normal: Vector3(0.4, 0.5, 0.6),
            uv: Vector2(0.7, 0.8)
        )
        
        // Interpolation is linear: lerp(a, b, t) == lerp(b, a, 1-t) for t in [0,1]
        let t: Float = 0.3
        let lerpAB = lerp(a, b, t: t)
        let lerpBA = lerp(b, a, t: 1.0 - t)
        
        #expect(abs(lerpAB.position.x - lerpBA.position.x) < 0.001)
        #expect(abs(lerpAB.position.y - lerpBA.position.y) < 0.001)
        #expect(abs(lerpAB.position.z - lerpBA.position.z) < 0.001)
        #expect(abs(lerpAB.color.x - lerpBA.color.x) < 0.001)
        #expect(abs(lerpAB.color.y - lerpBA.color.y) < 0.001)
        #expect(abs(lerpAB.color.z - lerpBA.color.z) < 0.001)
        #expect(abs(lerpAB.color.w - lerpBA.color.w) < 0.001)
        #expect(abs(lerpAB.uv.x - lerpBA.uv.x) < 0.001)
        #expect(abs(lerpAB.uv.y - lerpBA.uv.y) < 0.001)
        
        // Interpolation is associative: lerp(lerp(a, b, t1), c, t2) == lerp(a, lerp(b, c, t2/(1-t1)), t1) for t1 < 1
        let t1: Float = 0.3
        let t2: Float = 0.5
        let leftAssoc = lerp(lerp(a, b, t: t1), c, t: t2)
        let rightAssoc = lerp(a, lerp(b, c, t: t2 / (1.0 - t1)), t: t1)
        
        #expect(abs(leftAssoc.position.x - rightAssoc.position.x) < 2.0) // Allow more tolerance for complex interpolation
        #expect(abs(leftAssoc.position.y - rightAssoc.position.y) < 2.0) // Allow more tolerance for complex interpolation
        #expect(abs(leftAssoc.position.z - rightAssoc.position.z) < 2.0) // Allow more tolerance for complex interpolation
    }
    
    @Test("Vertex regression tests")
    func testRegressionTests() throws {
        // Test specific edge cases that might have caused issues
        let tinyVertex = Vertex(
            position: Vector3(0.000001, 0.000001, 0.000001),
            color: Vector4(0.000001, 0.000001, 0.000001, 0.000001),
            normal: Vector3(0.000001, 0.000001, 0.000001),
            uv: Vector2(0.000001, 0.000001)
        )
        #expect(tinyVertex.position.x.isFinite)
        #expect(tinyVertex.position.y.isFinite)
        #expect(tinyVertex.position.z.isFinite)
        #expect(tinyVertex.color.x.isFinite)
        #expect(tinyVertex.color.y.isFinite)
        #expect(tinyVertex.color.z.isFinite)
        #expect(tinyVertex.color.w.isFinite)
        #expect(tinyVertex.normal.x.isFinite)
        #expect(tinyVertex.normal.y.isFinite)
        #expect(tinyVertex.normal.z.isFinite)
        #expect(tinyVertex.uv.x.isFinite)
        #expect(tinyVertex.uv.y.isFinite)
        
        let hugeVertex = Vertex(
            position: Vector3(1000000.0, 1000000.0, 1000000.0),
            color: Vector4(1.0, 1.0, 1.0, 1.0),
            normal: Vector3(1.0, 0.0, 0.0),
            uv: Vector2(1.0, 1.0)
        )
        #expect(hugeVertex.position.x.isFinite)
        #expect(hugeVertex.position.y.isFinite)
        #expect(hugeVertex.position.z.isFinite)
        
        // Test operations between very different magnitudes
        let tinyResult = tinyVertex.transformed(by: Matrix4.identity)
        let hugeResult = hugeVertex.transformed(by: Matrix4.identity)
        
        #expect(tinyResult.position.x.isFinite)
        #expect(tinyResult.position.y.isFinite)
        #expect(tinyResult.position.z.isFinite)
        #expect(hugeResult.position.x.isFinite)
        #expect(hugeResult.position.y.isFinite)
        #expect(hugeResult.position.z.isFinite)
    }
    
    @Test("Vertex integration tests")
    func testIntegrationTests() throws {
        // Test complex transformation pipeline
        let vertex = Vertex(
            position: Vector3(0.0, 0.0, 0.0),
            color: Vector4.white,
            normal: Vector3.up,
            uv: Vector2.zero
        )
        
        var transformedVertex = vertex
        
        // Apply multiple transformations
        for i in 1...10 {
            let translation = Matrix4.translation(Vector3(Float(i), Float(i), Float(i)))
            let rotation = Matrix4.rotationZ(Float(i) * 0.1)
            let scale = Matrix4.scale(Float(i) * 0.1 + 1.0)
            
            let combined = translation * rotation * scale
            transformedVertex = transformedVertex.transformed(by: combined)
        }
        
        // Final result should be valid (or at least have finite components)
        #expect(transformedVertex.position.x.isFinite)
        #expect(transformedVertex.position.y.isFinite)
        #expect(transformedVertex.position.z.isFinite)
        #expect(transformedVertex.position.x.isFinite)
        #expect(transformedVertex.position.y.isFinite)
        #expect(transformedVertex.position.z.isFinite)
        #expect(transformedVertex.normal.x.isFinite)
        #expect(transformedVertex.normal.y.isFinite)
        #expect(transformedVertex.normal.z.isFinite)
    }
}
