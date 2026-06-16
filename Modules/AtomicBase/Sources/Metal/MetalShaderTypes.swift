import Metal
import simd

struct GPUFrameUniforms {
    var viewProj: simd_float4x4
    var cameraPositionAndTime: SIMD4<Float>
    var ambientColorAndLightCount: SIMD4<Float>
    var rendererOptions: SIMD4<Float>
    var environmentLighting: SIMD4<Float>
    var environmentSpecularLighting: SIMD4<Float>
    var shadowViewProj: simd_float4x4
    var shadowOptions: SIMD4<Float>
    var shadowParameters: SIMD4<Float>
    /// x = diffuse IBL enabled, y = specular IBL enabled, z = max specular mip level, w = IBL intensity.
    var iblParameters: SIMD4<Float>
}

struct GPUDrawUniforms {
    var model: simd_float4x4
    var normalMatrix: simd_float3x3
}

/// Per-mip parameters for the specular prefilter compute kernel (`ibl_prefilter`).
struct GPUIBLPrefilterParams {
    var roughness: Float
    var mipSize: UInt32
    var mipLevel: UInt32
    var envBaseSize: UInt32
}

struct GPUViewportGridVertex {
    var position: SIMD3<Float>
    var color: SIMD4<Float>
}

struct GPUViewportIconVertex {
    var position: SIMD2<Float>
    var color: SIMD4<Float>
}

struct GPUSelectionOutlineUniforms {
    var color: SIMD4<Float>
    var options: SIMD4<Float> // x=texel width, y=texel height, z=thickness pixels
}

struct GPUSelectionWireUniforms {
    var color: SIMD4<Float>
}

struct GPUSkyUniforms {
    var inverseViewProj: simd_float4x4
    var cameraPosition: SIMD4<Float>   // xyz
    var zenithColor: SIMD4<Float>      // linear rgb
    var horizonColor: SIMD4<Float>     // linear rgb
    var groundColor: SIMD4<Float>      // linear rgb
    var sunDirection: SIMD4<Float>     // xyz = normalized direction toward sun, w = glow exponent
    var sunColor: SIMD4<Float>         // rgb linear, w = intensity
    var environment: SIMD4<Float>      // x = sample equirect texture (0/1), y = intensity
}

struct GPUDownsampleUniforms {
    var sourceTexelSize: SIMD2<Float>
    var factor: UInt32
    var pad: UInt32 = 0
}

struct GPUSelectionWireVertex {
    var position: SIMD3<Float>
}

struct GPULight {
    var positionAndType: SIMD4<Float>
    var directionAndRange: SIMD4<Float>
    var colorAndIntensity: SIMD4<Float>

    static let empty = GPULight(
        positionAndType: SIMD4<Float>(0, 0, 0, 0),
        directionAndRange: SIMD4<Float>(0, -1, 0, 1),
        colorAndIntensity: SIMD4<Float>(0, 0, 0, 0)
    )
}

struct GPUMeshBuffers {
    var vertexBuffer: MTLBuffer
    var indexBuffer: MTLBuffer?
    var vertexCount: Int
    var indexCount: Int
    var memoryByteCount: Int
    var contentVersion: UInt64
}

struct MetalShadowFrame {
    var lightViewProjection: Matrix4x4
    var isEnabled: Bool
    var lightIndex: Int
}

extension Matrix4x4 {
    var metalSIMD: simd_float4x4 {
        simd_float4x4(rows: [
            SIMD4(m[0],  m[1],  m[2],  m[3]),
            SIMD4(m[4],  m[5],  m[6],  m[7]),
            SIMD4(m[8],  m[9],  m[10], m[11]),
            SIMD4(m[12], m[13], m[14], m[15]),
        ])
    }
}
