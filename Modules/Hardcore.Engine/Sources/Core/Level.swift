import Foundation

@MainActor
public protocol Level {
    var scene: Scene { get }
    var collisionSystem: CollisionSystem? { get }
    
    func update(deltaTime: Float)
}

// Default implementation for update
public extension Level {
    func update(deltaTime: Float) {
        scene.update(deltaTime)
    }
}
