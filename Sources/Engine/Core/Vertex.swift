import Foundation
import simd

/// Vertex structure used throughout the engine
/// This is the common vertex format that all loaders convert their data to
/// 
/// NOTE: Uses SIMD types for direct Metal compatibility and performance.
/// For higher-level operations, convert to/from Vector3 types as needed.
struct Vertex { 
    var pos: SIMD3<Float>      // 3D position
    var color: SIMD4<Float>    // Color (RGBA)
    var normal: SIMD3<Float>   // Surface normal
    var uv: SIMD2<Float>       // Texture coordinates (UV)
    
    // MARK: - Convenience Initializers
    
    /// Create vertex with Vector3 position (convenience)
    init(position: Vector3, color: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1), 
         normal: Vector3 = Vector3(0, 1, 0), uv: SIMD2<Float> = SIMD2<Float>(0, 0)) {
        self.pos = position.toSIMD
        self.color = color
        self.normal = normal.toSIMD
        self.uv = uv
    }
    
    /// Create vertex with SIMD types (direct)
    init(pos: SIMD3<Float>, color: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1),
         normal: SIMD3<Float> = SIMD3<Float>(0, 1, 0), uv: SIMD2<Float> = SIMD2<Float>(0, 0)) {
        self.pos = pos
        self.color = color
        self.normal = normal
        self.uv = uv
    }
    
    // MARK: - Vector3 Convenience Properties
    
    /// Get position as Vector3
    var position: Vector3 {
        get { Vector3(pos) }
        set { pos = newValue.toSIMD }
    }
    
    /// Get normal as Vector3
    var normalVector: Vector3 {
        get { Vector3(normal) }
        set { normal = newValue.toSIMD }
    }
}
