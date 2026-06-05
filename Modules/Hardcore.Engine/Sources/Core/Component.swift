//
//  Component.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation

@MainActor
public protocol Component: AnyObject {
    var node: Node? { get set }
    func update(deltaTime: Float)
}

public protocol ComponentAttachable: Component {
    func onAttach()
}

public protocol ComponentDetachable: Component {
    func onDetach()
}

extension Component {
    public func update(deltaTime: Float) {}
}

public class MeshComponent: Component {
    public weak var node: Node?
    public var mesh: Mesh
    public var material: Material? // Will be defined later
    
    public init(mesh: Mesh, material: Material? = nil) {
        self.mesh = mesh
        self.material = material
    }
}

public class CameraComponent: Component {
    public weak var node: Node?
    
    public var fov: Float = 65.0
    public var near: Float = 0.1
    public var far: Float = 1000.0
    public var aspect: Float = 1.0
    
    public var projectionMatrix: Matrix4x4 {
        let fovRadians = fov * .pi / 180.0
        return Matrix4x4.perspective(fovY: fovRadians, aspect: aspect, near: near, far: far)
    }
    
    public var viewMatrix: Matrix4x4 {
        guard let node = node else { return .identity() }
        // View matrix is the inverse of the camera's world matrix
        // But for simple FPS camera, we often construct it from position and rotation
        // Let's use the node's world matrix inverse
        return node.worldMatrix.inverse
    }
    
    public init() {}
}
