import Foundation
import simd

/// Vertex structure used throughout the engine
/// This is the common vertex format that all loaders convert their data to
struct Vertex { 
    var pos: SIMD3<Float>      // 3D position
    var color: SIMD4<Float>    // Color
    var normal: SIMD3<Float>   // Surface normal
    var uv: SIMD2<Float>       // Texture coordinates
}
