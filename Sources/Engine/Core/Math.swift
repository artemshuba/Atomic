import simd

/// Uniforms structure for Metal shaders
/// This must use SIMD types for Metal compatibility
struct Uniforms {
    var mvp: simd_float4x4
    var normalMatrix: simd_float3x3
    var lightDir: SIMD3<Float>  // world-space, normalized
    var baseColor: SIMD3<Float>
    var pad: Float = 0
}
