import Foundation
import HardcoreEngine

public class Explosion: Component {
    public var node: Node?
    
    private var lifeTime: Float = 0.5
    private var currentScale: Float = 0.1
    private let maxScale: Float = 2.0
    
    public init() {}
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        
        lifeTime -= deltaTime
        if lifeTime <= 0 {
            node.removeFromParent()
            return
        }
        
        // Grow
        currentScale += (maxScale - currentScale) * 5.0 * deltaTime
        node.scale = Vector3(currentScale, currentScale, currentScale)
        
        // Ensure mesh component exists (hacky setup here, usually prefab)
        if node.getComponent(MeshComponent.self) == nil {
            let mesh = Mesh.generateBox(width: 1, height: 1, depth: 1)
            // Use orange/red color for explosion
            let material = BasicMaterial(color: Vector3(1.0, 0.5, 0.0))
            let meshComp = MeshComponent(mesh: mesh, material: material)
            node.addComponent(meshComp)
        }
    }
}
