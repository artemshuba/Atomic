//
//  RotationComponent.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation

public class RotationComponent: Component {
    public weak var node: Node?
    public var speed: Vector3
    
    public init(speed: Vector3) {
        self.speed = speed
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        node.rotation = node.rotation + speed * deltaTime
    }
}
