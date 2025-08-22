import Foundation
import HardcoreCore

/// Represents an object in the 3D scene
class SceneObject {
    let id: UUID
    var transform: Transform
    var mesh: Mesh?
    var materials: [Material]
    
    init(id: UUID = UUID(), transform: Transform = Transform(), mesh: Mesh? = nil, materials: [Material] = [Material.default]) {
        self.id = id
        self.transform = transform
        self.mesh = mesh
        self.materials = materials
    }
}
