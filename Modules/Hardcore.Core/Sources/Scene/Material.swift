import Foundation

/// Material defines the visual appearance of a mesh
public struct Material: Sendable {
    public let name: String
    public let texture: Texture?
    public let color: Vector3
    public let shininess: Float
    
    public init(name: String, texture: Texture? = nil, color: Vector3 = Vector3(1, 1, 1), shininess: Float = 32.0) {
        self.name = name
        self.texture = texture
        self.color = color
        self.shininess = shininess
    }
}
