import Foundation

/// Vertex structure used throughout the engine.
public struct Vertex {
    public var position: Vector3       // 3D position
    public var color: Vector4          // Color (RGBA)
    public var normal: Vector3         // Surface normal
    public var uv: Vector2             // Texture coordinates (UV)
    
    // MARK: - Initializers

    public init(position: Vector3, color: Vector4 = Vector4(1, 1, 1, 1),
         normal: Vector3 = Vector3(0, 1, 0), uv: Vector2 = Vector2(0, 0)) {
        self.position = position
        self.color = color
        self.normal = normal
        self.uv = uv
    }
}
