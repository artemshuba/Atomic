//
//  Node.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation

@MainActor
public final class Node {
    public var name: String
    
    public var position: Vector3 = Vector3(0, 0, 0) { didSet { isDirty = true } }
    public var rotation: Vector3 = Vector3(0, 0, 0) { didSet { isDirty = true } } // Euler angles in radians
    public var scale: Vector3 = Vector3(1, 1, 1) { didSet { isDirty = true } }
    
    public private(set) weak var parent: Node?
    public private(set) var children: [Node] = []
    public private(set) var components: [Component] = []
    
    private var isDirty = true
    private var _modelMatrix: Matrix4x4 = .identity()
    
    public var modelMatrix: Matrix4x4 {
        if isDirty {
            let t = Matrix4x4.translation(position)
            let rX = Matrix4x4.rotationX(rotation.x)
            let rY = Matrix4x4.rotationY(rotation.y)
            let rZ = Matrix4x4.rotationZ(rotation.z)
            let s = Matrix4x4.scale(scale)
            _modelMatrix = t * (rZ * rY * rX) * s
            isDirty = false
        }
        return _modelMatrix
    }
    
    public var worldMatrix: Matrix4x4 {
        if let parent = parent {
            return parent.worldMatrix * modelMatrix
        }
        return modelMatrix
    }
    
    public var worldPosition: Vector3 {
        let m = worldMatrix
        return Vector3(m.m[3], m.m[7], m.m[11])
    }

    public var forward: Vector3 {
        worldDirection(local: Vector3(0, 0, -1))
    }

    public var right: Vector3 {
        worldDirection(local: Vector3(1, 0, 0))
    }

    public var up: Vector3 {
        worldDirection(local: Vector3(0, 1, 0))
    }
    
    public init(name: String = "Node") {
        self.name = name
    }
    
    // MARK: - Hierarchy
    
    public func addChild(_ node: Node) {
        if node.parent != nil {
            node.removeFromParent()
        }
        children.append(node)
        node.parent = self
    }
    
    public func removeChild(_ node: Node) {
        if let index = children.firstIndex(where: { $0 === node }) {
            children.remove(at: index)
            node.parent = nil
        }
    }
    
    public func removeFromParent() {
        parent?.removeChild(self)
    }
    
    // MARK: - Components
    
    public func addComponent(_ component: Component) {
        if components.contains(where: { $0 === component }) {
            return
        }

        component.node?.removeComponent(component)
        component.node = self
        components.append(component)

        if let attachable = component as? ComponentAttachable {
            attachable.onAttach()
        }
    }
    
    public func getComponent<T: Component>(_ type: T.Type) -> T? {
        return components.first(where: { $0 is T }) as? T
    }
    
    public func removeComponent(_ component: Component) {
        if let index = components.firstIndex(where: { $0 === component }) {
            components.remove(at: index)
            if let detachable = component as? ComponentDetachable {
                detachable.onDetach()
            }
            component.node = nil
        }
    }
    
    // MARK: - Update
    
    func update(deltaTime: Float) {
        for component in components {
            component.update(deltaTime: deltaTime)
        }
        
        for child in children {
            child.update(deltaTime: deltaTime)
        }
    }
    // MARK: - Transform Helpers

    public func worldDirection(local direction: Vector3) -> Vector3 {
        let transformed = worldMatrix * Vector4(direction.x, direction.y, direction.z, 0)
        return Vector3(transformed.x, transformed.y, transformed.z).normalized()
    }
    
    /// Rotates this unparented node so its local `-Z` axis points at `target`.
    public func lookAt(target: Vector3, up: Vector3 = Vector3(0, 1, 0)) {
        let forward = (target - position).normalized()
        guard forward.length() > 0 else { return }

        let yaw = atan2(-forward.x, -forward.z)
        let pitch = asin(forward.y)
        self.rotation = Vector3(pitch, yaw, 0)
    }
}
