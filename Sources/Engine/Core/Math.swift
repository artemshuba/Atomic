import simd

/// Uniforms structure for Metal shaders
/// This must use SIMD types for Metal compatibility and match Metal's memory layout exactly
struct Uniforms {
    var mvp: simd_float4x4           // 64 bytes (4x4 float)
    var normalMatrix: simd_float3x3  // 48 bytes (3x3 float with padding)
    var lightDir: SIMD3<Float>       // 12 bytes
//    var lightDirPad: Float = 0       // 4 bytes padding
    var baseColor: SIMD3<Float>      // 12 bytes  
//    var baseColorPad: Float = 0      // 4 bytes padding
//    var pad: Float = 0               // 4 bytes
//    var pad2: Float = 0              // 4 bytes additional padding for Metal alignment
//    var pad3: Float = 0              // 4 bytes additional padding
//    var pad4: Float = 0              // 4 bytes additional padding
}

/*
 struct Uniforms {
     float4x4 mvp;
     float3x3 normalMatrix;
     float3 lightDir;
     float3 baseColor;
 };

 */
