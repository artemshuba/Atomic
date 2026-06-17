//
//  ShaderAlignmentTests.swift
//  AtomicBaseTests
//
//  Created by Artem Shuba on 27/11/2025.
//

import XCTest
import simd
@testable import AtomicBase

final class ShaderAlignmentTests: XCTestCase {
    func testMaterialUniformsAlignment() {
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.size, 112)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.stride, 112)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.alignment, 16)

        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.flags), 16)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.extra), 32)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.surface), 48)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.textureOptions), 64)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.uvTransform), 80)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.textureFactors), 96)
    }

    func testMaterialUniformsSurfaceEncoding() {
        let uniforms = MaterialUniforms.surface(
            color: Vector3(0.2, 0.3, 0.4),
            colorEncoding: .linear,
            roughness: 0.2,
            metallic: 0.3,
            hasDiffuseTexture: true,
            hasSpecularTexture: true,
            hasNormalTexture: true,
            hasRoughnessTexture: true,
            hasMetallicTexture: true,
            hasAmbientOcclusionTexture: true,
            hasOcclusionRoughnessMetallicTexture: true,
            uvTransform: MaterialUVTransform(
                offset: Vector2(0.25, 0.5),
                scale: Vector2(2, 3)
            ),
            textureFactors: MaterialTextureFactors(
                roughness: 0.75,
                metallic: 0.5,
                ambientOcclusionStrength: 0.25
            ),
            lightingEnabled: false,
            isEmissive: true,
            usesVertexColor: true,
            specularStrength: 0.35,
            shininess: 48
        )

        XCTAssertEqual(uniforms.color, SIMD4<Float>(0.2, 0.3, 0.4, 1.0))
        XCTAssertEqual(uniforms.flags, SIMD4<Float>(1.0, 1.0, 1.0, 0.0))
        XCTAssertEqual(uniforms.extra, SIMD4<Float>(1.0, 1.0, 1.0, 1.0))
        XCTAssertEqual(uniforms.surface, SIMD4<Float>(0.2, 0.3, 0.35, 48.0))
        XCTAssertEqual(uniforms.textureOptions, SIMD4<Float>(1.0, 1.0, 0.0, 0.0))
        XCTAssertEqual(uniforms.uvTransform, SIMD4<Float>(0.25, 0.5, 2.0, 3.0))
        XCTAssertEqual(uniforms.textureFactors, SIMD4<Float>(0.75, 0.5, 0.25, 0.0))
    }

    func testMaterialUniformsConvertSRGBColorsToLinear() {
        let uniforms = MaterialUniforms.surface(color: Vector3(0.5, 0.5, 0.5))

        XCTAssertEqual(uniforms.color.x, 0.21404114, accuracy: 0.000001)
        XCTAssertEqual(uniforms.color.y, 0.21404114, accuracy: 0.000001)
        XCTAssertEqual(uniforms.color.z, 0.21404114, accuracy: 0.000001)
        XCTAssertEqual(uniforms.color.w, 1.0)
    }

    func testMaterialUniformsDefaultToDielectricSpecularStrength() {
        let uniforms = MaterialUniforms.surface()

        XCTAssertEqual(uniforms.surface.z, 0.5)
    }

    func testRasterFrameUniformsAlignment() {
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.size, 768)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.stride, 768)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.alignment, 16)

        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.viewProj), 0)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.cameraPositionAndTime), 64)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.ambientColorAndLightCount), 80)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.rendererOptions), 96)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.environmentLighting), 112)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.environmentSpecularLighting), 128)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade0), 144)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade1), 208)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade2), 272)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade3), 336)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeSplits), 400)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeTexelSizes), 416)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowOptions), 432)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowParameters), 448)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.cameraForward), 464)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.iblParameters), 480)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj0), 496)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj1), 560)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj2), 624)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj3), 688)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowParams), 752)

        // The mirror must stay byte-identical to the real GPU struct for this test to mean anything.
        XCTAssertEqual(MemoryLayout<GPUFrameUniforms>.stride, MemoryLayout<RasterFrameUniformsLayout>.stride)
    }

    func testRasterDrawUniformsAlignment() {
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.size, 112)
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.stride, 112)
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.alignment, 16)
    }

    func testSceneLightShaderLayout() {
        XCTAssertEqual(MemoryLayout<SceneLightLayout>.size, 64)
        XCTAssertEqual(MemoryLayout<SceneLightLayout>.stride, 64)
        XCTAssertEqual(MemoryLayout<SceneLightLayout>.alignment, 16)
        // The mirror must stay byte-identical to the GPULight the renderer uploads.
        XCTAssertEqual(MemoryLayout<GPULight>.stride, MemoryLayout<SceneLightLayout>.stride)
    }
}

private struct RasterFrameUniformsLayout {
    var viewProj: simd_float4x4
    var cameraPositionAndTime: SIMD4<Float>
    var ambientColorAndLightCount: SIMD4<Float>
    var rendererOptions: SIMD4<Float>
    var environmentLighting: SIMD4<Float>
    var environmentSpecularLighting: SIMD4<Float>
    var shadowCascade0: simd_float4x4
    var shadowCascade1: simd_float4x4
    var shadowCascade2: simd_float4x4
    var shadowCascade3: simd_float4x4
    var shadowCascadeSplits: SIMD4<Float>
    var shadowCascadeTexelSizes: SIMD4<Float>
    var shadowOptions: SIMD4<Float>
    var shadowParameters: SIMD4<Float>
    var cameraForward: SIMD4<Float>
    var iblParameters: SIMD4<Float>
    var spotShadowViewProj0: simd_float4x4
    var spotShadowViewProj1: simd_float4x4
    var spotShadowViewProj2: simd_float4x4
    var spotShadowViewProj3: simd_float4x4
    var spotShadowParams: SIMD4<Float>
}

private struct RasterDrawUniformsLayout {
    var model: simd_float4x4
    var normalMatrix: simd_float3x3
}

private struct SceneLightLayout {
    var positionAndType: SIMD4<Float>
    var directionAndRange: SIMD4<Float>
    var colorAndIntensity: SIMD4<Float>
    var shadowData: SIMD4<Float>
}
