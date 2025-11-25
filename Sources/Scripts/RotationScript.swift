import Foundation
import HardcoreEngine

public class RotationScript: Component {
    public weak var node: Node?
    public var rotationSpeed: Vector3
    
    public init(speed: Vector3) {
        self.rotationSpeed = speed
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        node.rotation = node.rotation + rotationSpeed * deltaTime
    }
}
