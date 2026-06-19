//
//  Node.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import simd

@MainActor
public final class Node {
    public var name: String
    
    public var position: Vector3 = Vector3(0, 0, 0) { didSet { markLocalTransformDirty() } }
    public var rotation: Vector3 = Vector3(0, 0, 0) { didSet { markLocalTransformDirty() } } // Euler angles in radians
    public var scale: Vector3 = Vector3(1, 1, 1) { didSet { markLocalTransformDirty() } }
    
    public private(set) weak var parent: Node?
    public private(set) var children: [Node] = []
    public private(set) var components: [Component] = []
    public private(set) var worldTransformVersion: UInt64 = 0
    
    private var isLocalTransformDirty = true
    private var isWorldTransformDirty = true
    private var cachedModelMatrix: Matrix4x4 = .identity()
    private var cachedWorldMatrix: Matrix4x4 = .identity()
    private var cachedWorldNormalMatrix = matrix_identity_float3x3
    
    public var modelMatrix: Matrix4x4 {
        if isLocalTransformDirty {
            let t = Matrix4x4.translation(position)
            let rX = Matrix4x4.rotationX(rotation.x)
            let rY = Matrix4x4.rotationY(rotation.y)
            let rZ = Matrix4x4.rotationZ(rotation.z)
            let s = Matrix4x4.scale(scale)
            cachedModelMatrix = t * (rZ * rY * rX) * s
            isLocalTransformDirty = false
        }
        return cachedModelMatrix
    }
    
    public var worldMatrix: Matrix4x4 {
        if isWorldTransformDirty {
            if let parent {
                cachedWorldMatrix = parent.worldMatrix * modelMatrix
            } else {
                cachedWorldMatrix = modelMatrix
            }
            cachedWorldNormalMatrix = cachedWorldMatrix.normalMatrix
            isWorldTransformDirty = false
        }
        return cachedWorldMatrix
    }

    public var worldNormalMatrix: simd_float3x3 {
        _ = worldMatrix
        return cachedWorldNormalMatrix
    }
    
    public var worldPosition: Vector3 {
        let matrix = worldMatrix
        return Vector3(matrix[3], matrix[7], matrix[11])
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
        insertChild(node, at: children.count)
    }

    public func insertChild(_ node: Node, at index: Int) {
        guard canAddChild(node) else {
            return
        }

        var insertionIndex = max(0, min(index, children.count))
        if node.parent != nil {
            if node.parent === self,
               let existingIndex = children.firstIndex(where: { $0 === node }),
               existingIndex < insertionIndex {
                insertionIndex -= 1
            }
            node.removeFromParent()
        }
        children.insert(node, at: insertionIndex)
        node.parent = self
        node.markWorldTransformDirty()
    }

    public func canAddChild(_ node: Node) -> Bool {
        node !== self && !isDescendant(of: node)
    }

    public func isDescendant(of possibleAncestor: Node) -> Bool {
        var current = parent
        while let node = current {
            if node === possibleAncestor {
                return true
            }
            current = node.parent
        }
        return false
    }
    
    public func removeChild(_ node: Node) {
        if let index = children.firstIndex(where: { $0 === node }) {
            children.remove(at: index)
            node.parent = nil
            node.markWorldTransformDirty()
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
    
    /// Rotates this unparented node so its local `-Z` axis points at `target` with zero roll.
    public func lookAt(target: Vector3) {
        let toTarget = target - position
        guard toTarget.length() > 0 else { return }

        let forward = toTarget.normalized()
        let yaw = atan2(-forward.x, -forward.z)
        let pitch = asin(forward.y)
        self.rotation = Vector3(pitch, yaw, 0)
    }

    private func markLocalTransformDirty() {
        isLocalTransformDirty = true
        markWorldTransformDirty()
    }

    private func markWorldTransformDirty() {
        worldTransformVersion &+= 1
        isWorldTransformDirty = true

        for child in children {
            child.markWorldTransformDirty()
        }
    }
}
