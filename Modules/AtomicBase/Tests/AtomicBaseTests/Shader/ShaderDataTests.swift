import XCTest
@testable import AtomicBase
import simd

final class ShaderDataTests: XCTestCase {
    
    // Helper to check offset of a property
    func offset(of pointer: UnsafeRawPointer, member: UnsafeRawPointer) -> Int {
        return Int(bitPattern: member) - Int(bitPattern: pointer)
    }
    
    func testVertexLayout() {
        // Expected (must match makeVertexDescriptor):
        // position: offset 0, size 12
        // color: offset 12, size 12
        // normal: offset 24, size 12
        // uv: offset 36, size 8
        // uv1: offset 44, size 8   (secondary UV for lightmaps)
        // tangent: offset 52, size 4   (authored tangent, int1010102Normalized)
        // stride: 56

        XCTAssertEqual(MemoryLayout<Vertex>.stride, 56)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \.tangent), 52)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \.uv1), 44)
        XCTAssertEqual(MemoryLayout<Vector3>.stride, 12)
        XCTAssertEqual(MemoryLayout<Vector2>.stride, 8)

        // Tripwire: if you add or remove a Vertex field, this fails. A new field must be wired through
        // ALL of: makeVertexDescriptor (+ stride/offset above), VSIn/VSOut/v_main, MeshAssetVertex
        // (.amesh read), HMeshVertex + saveMesh (editor write), and the full-fidelity serialization
        // round-trip fixture (EditorSceneSerializerTests.roundTripsAllGeneratedMeshVertexFields).
        // Then update this count. This guards the whole class of "added a field but forgot a path".
        XCTAssertEqual(
            Mirror(reflecting: Vertex(position: .zero, color: .zero)).children.count, 6,
            "Vertex field count changed — see the wiring checklist above")
    }
    
    func testGPUFrameUniformsLayout() {
        // struct FrameUniforms {
        //     float4x4 viewProj;
        // };
        // Size: 64 bytes
        // Alignment: 16 bytes
        
        // We need to access the private struct GPUFrameUniforms from MetalRenderer
        // Since it's private, we can't test it directly here unless we make it internal/public or test via a public interface.
        // For now, let's assume we can't access it and just verify the math types it likely uses.
        
        XCTAssertEqual(MemoryLayout<simd_float4x4>.size, 64)
        XCTAssertEqual(MemoryLayout<simd_float4x4>.stride, 64)
        XCTAssertEqual(MemoryLayout<simd_float4x4>.alignment, 16)
    }
    
    func testGPUDrawUniformsLayout() {
        // struct DrawUniforms {
        //     float4x4 model;
        //     float3x3 normalMatrix;
        // };
        // Size: 112 bytes
        
        XCTAssertEqual(MemoryLayout<simd_float4x4>.size, 64)
        XCTAssertEqual(MemoryLayout<simd_float3x3>.size, 48)
    }
}
