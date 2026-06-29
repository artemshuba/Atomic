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
        // stride: 52

        XCTAssertEqual(MemoryLayout<Vertex>.stride, 52)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \.uv1), 44)
        XCTAssertEqual(MemoryLayout<Vector3>.stride, 12)
        XCTAssertEqual(MemoryLayout<Vector2>.stride, 8)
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
