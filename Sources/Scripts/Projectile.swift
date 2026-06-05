import Foundation
import HardcoreEngine

public class Projectile: Component {
    public var node: Node?
    
    private let speed: Float
    private let damage: Float
    private let collisionSystem: CollisionSystem
    private var lifeTime: Float = 5.0
    
    public init(speed: Float, damage: Float, collisionSystem: CollisionSystem) {
        self.speed = speed
        self.damage = damage
        self.collisionSystem = collisionSystem
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        
        lifeTime -= deltaTime
        if lifeTime <= 0 {
            node.removeFromParent()
            return
        }
        
        // Physics Update
        let start = node.position
        let move = velocity * deltaTime
        let end = start + move
        
        // Trace
        let trace = collisionSystem.trace(start: start, end: end, shape: .point)
        
        if trace.fraction < 1.0 {
            // Hit!
            print("Projectile hit at \(trace.endPos)")
            explode(at: trace.endPos, normal: trace.planeNormal ?? Vector3(0, 1, 0))
            node.removeFromParent()
        } else {
            node.position = end
        }
    }
    
    public var velocity: Vector3 = .zero
    
    public func launch(from origin: Vector3, direction: Vector3) {
        guard let node = node else { return }
        node.position = origin
        self.velocity = direction * speed
        
        // Orient node to face direction
        node.lookAt(target: origin + direction)
        
        // Adjust for model orientation (missile.mdl faces +X)
        // If lookAt aligns -Z to direction.
        // We need to rotate missile so its +X aligns with -Z.
        // Rotate Y +90 deg: X -> -Z.
        // We can add local rotation or adjust the node hierarchy.
        // For simplicity, let's assume lookAt aligns -Z.
        // If we rotate the mesh node inside the projectile node, it would be cleaner.
        // But Projectile IS a component on the node.
        // Let's add a rotation offset to the node's rotation.
        // Euler angles are tricky to compose.
        // Let's try adding PI/2 to Y.
        node.rotation.y += Float.pi / 2
    }
    
    private func explode(at position: Vector3, normal: Vector3) {
        // Spawn explosion entity
        // For now, just print.
        // We will implement Explosion component next.
        print("BOOM!")
        
        // Create explosion node
        let explosionNode = Node(name: "Explosion")
        explosionNode.position = position
        
        // Add Explosion component
        let explosion = Explosion()
        explosionNode.addComponent(explosion)
        
        // Add to scene (how? we don't have reference to scene/root here easily)
        // We can add to parent of projectile?
        if let parent = node?.parent {
            parent.addChild(explosionNode)
        }
    }
}
