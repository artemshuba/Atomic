//
//  ShaderAlignmentTests.swift
//  HardcoreEngineTests
//
//  Created by Artem Shuba on 27/11/2025.
//

import XCTest
import simd
@testable import HardcoreEngine

final class ShaderAlignmentTests: XCTestCase {
    
    func testLightDataAlignment() {
        let size = MemoryLayout<LightData>.size
        let stride = MemoryLayout<LightData>.stride
        let alignment = MemoryLayout<LightData>.alignment
        
        print("LightData: Size=\(size), Stride=\(stride), Alignment=\(alignment)")
        
        // Expected: 4 float4s (position, color) + 2 floats + 2 floats padding = 16 + 16 + 4 + 4 + 8 = 48 bytes?
        // Wait:
        // position: float4 (16)
        // color: float4 (16)
        // intensity: float (4)
        // range: float (4)
        // padding: float2 (8)
        // Total: 48 bytes.
        // Alignment: 16 (due to float4)
        // Stride: 48.
        
        XCTAssertEqual(size, 48, "LightData size should be 48 bytes")
        XCTAssertEqual(stride, 48, "LightData stride should be 48 bytes")
        XCTAssertEqual(alignment, 16, "LightData alignment should be 16 bytes")
        
        // Verify offsets
        XCTAssertEqual(MemoryLayout<LightData>.offset(of: \.position), 0)
        XCTAssertEqual(MemoryLayout<LightData>.offset(of: \.color), 16)
        XCTAssertEqual(MemoryLayout<LightData>.offset(of: \.intensity), 32)
        XCTAssertEqual(MemoryLayout<LightData>.offset(of: \.range), 36)
        XCTAssertEqual(MemoryLayout<LightData>.offset(of: \.padding), 40)
    }
    
    func testInstanceDataAlignment() {
        // struct InstanceData {
        //     var transformationMatrix: simd_float4x4 // 64
        //     var vertexBuffer: UInt64 // 8
        //     var indexBuffer: UInt64 // 8
        //     var textureIndex: Int32 // 4
        //     var padding: Int32 // 4
        // }
        // Total: 88 bytes?
        // Alignment: 16 (due to float4x4)
        // Stride: 96 (must be multiple of 16)
        
        let size = MemoryLayout<InstanceData>.size
        let stride = MemoryLayout<InstanceData>.stride
        let alignment = MemoryLayout<InstanceData>.alignment
        
        print("InstanceData: Size=\(size), Stride=\(stride), Alignment=\(alignment)")
        
        XCTAssertEqual(stride % 16, 0, "InstanceData stride must be multiple of 16")
    }
    
    func testUniformsAlignment() {
        // struct RayTracingUniforms {
        //     var viewInverse: simd_float4x4 // 64
        //     var projectionInverse: simd_float4x4 // 64
        //     var resolution: SIMD2<UInt32> // 8
        //     var lightCount: UInt32 // 4
        // }
        // Total: 140 bytes.
        // Alignment: 16.
        // Stride: 144 (multiple of 16).
        
        let stride = MemoryLayout<RayTracingUniforms>.stride
        XCTAssertEqual(stride % 16, 0, "RayTracingUniforms stride must be multiple of 16")
    }
}
