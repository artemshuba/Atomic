//
//  OrbitComponent.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation

public class OrbitComponent: Component {
    public weak var node: Node?
    
    public var center: Vector3
    public var radius: Float
    public var speed: Float
    public var axis: Vector3
    
    private var angle: Float = 0
    
    public var centerNode: Node?
    
    public init(center: Vector3 = .zero, radius: Float, speed: Float, axis: Vector3 = Vector3(0, 1, 0), centerNode: Node? = nil) {
        self.center = center
        self.radius = radius
        self.speed = speed
        self.axis = axis
        self.centerNode = centerNode
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        
        angle += speed * deltaTime
        
        let orbitCenter = centerNode?.position ?? center
        
        let x = radius * cos(angle)
        let z = radius * sin(angle)
        
        node.position = orbitCenter + Vector3(x, 0, z)
    }
}
