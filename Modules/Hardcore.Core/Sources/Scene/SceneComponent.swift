import Foundation

public protocol SceneComponent: AnyObject {
    func setup(withContext context: SceneContext)
    
    func update(deltaTime: Float, context: SceneContext)
}
