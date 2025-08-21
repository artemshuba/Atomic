import Foundation
import Metal

/// Material defines the visual appearance of a mesh
struct Material {
    let name: String
    let texture: MTLTexture?
    let color: Vector3
    let shininess: Float
    
    init(name: String, texture: MTLTexture? = nil, color: Vector3 = Vector3(1, 1, 1), shininess: Float = 32.0) {
        self.name = name
        self.texture = texture
        self.color = color
        self.shininess = shininess
    }
    
    /// Default white material
    static let `default` = Material(name: "default")
    
    /// Default material with texture
    static func textured(name: String, texture: MTLTexture) -> Material {
        return Material(name: name, texture: texture)
    }
}
