import Foundation

/// Vertex structure used throughout the engine
/// This is the common vertex format that all loaders convert their data to
/// 
/// NOTE: Now uses Core types internally for complete API independence.
/// SIMD conversion happens only in the Backend layer.
struct Vertex { 
    var pos: Vector3            // 3D position
    var color: Vector4          // Color (RGBA)
    var normal: Vector3         // Surface normal
    var uv: Vector2             // Texture coordinates (UV)
    
    // MARK: - Initializers
    
    /// Create vertex with Core types (primary)
    init(position: Vector3, color: Vector4 = Vector4(1, 1, 1, 1), 
         normal: Vector3 = Vector3(0, 1, 0), uv: Vector2 = Vector2(0, 0)) {
        self.pos = position
        self.color = color
        self.normal = normal
        self.uv = uv
    }
    
    // MARK: - Convenience Properties
    
    /// Get position as Vector3
    var position: Vector3 {
        get { return pos }
        set { pos = newValue }
    }
    
    /// Get normal as Vector3
    var normalVector: Vector3 {
        get { return normal }
        set { normal = newValue }
    }
}
