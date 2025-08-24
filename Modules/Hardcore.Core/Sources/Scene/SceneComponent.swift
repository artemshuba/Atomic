import Foundation

public protocol SceneComponent: AnyObject {
    var id: UUID { get }

    func update(deltaTime: Float)
}

public class MeshObject: SceneComponent {
    public let id: UUID
    public var transform: Transform
    public var mesh: Mesh?
    public var materials: [Material]
    
    public init(id: UUID = UUID(), transform: Transform = Transform(), mesh: Mesh? = nil, materials: [Material] = [Material.default]) {
        self.id = id
        self.transform = transform
        self.mesh = mesh
        self.materials = materials
    }
    
    public func update(deltaTime: Float) {
        
    }
}
