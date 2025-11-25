//
//  FlyCameraScript.swift
//  DemoApp
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import HardcoreEngine

public class FlyCameraScript: Component {
    public weak var node: Node?
    public var moveSpeed: Float = 10.0
    public var rotationSpeed: Float = 0.002
    
    public init() {}
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        
        // Rotation
        let mouseDelta = Input.shared.getMouseDelta()
        if Input.shared.isLeftMouseButtonPressed {
            node.rotation.y += mouseDelta.x * rotationSpeed
            node.rotation.x += mouseDelta.y * rotationSpeed
        }
        
        // Clamp pitch
        node.rotation.x = max(-1.5, min(1.5, node.rotation.x))
        
        // Movement
        var moveDir = Vector3(0, 0, 0)
        let rotation = node.rotation
        
        let forward = Vector3(sin(rotation.y), 0, cos(rotation.y))
        let right = Vector3(cos(rotation.y), 0, -sin(rotation.y))
        
        if Input.shared.isKeyPressed(KeyCode.w) { moveDir = moveDir - forward }
        if Input.shared.isKeyPressed(KeyCode.s) { moveDir = moveDir + forward }
        if Input.shared.isKeyPressed(KeyCode.a) { moveDir = moveDir - right }
        if Input.shared.isKeyPressed(KeyCode.d) { moveDir = moveDir + right }
        
        if Input.shared.isKeyPressed(KeyCode.space) { moveDir.y += 1 }
        if Input.shared.isKeyPressed(KeyCode.shift) { moveDir.y -= 1 }
        
        if moveDir.length() > 0 {
            moveDir = moveDir.normalized() * moveSpeed * deltaTime
            node.position = node.position + moveDir
        }
    }
}
