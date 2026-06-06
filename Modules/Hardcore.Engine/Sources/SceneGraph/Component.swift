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
    public var isSelectable: Bool
    
    public init(mesh: Mesh, material: Material? = nil, isSelectable: Bool = true) {
        self.mesh = mesh
        self.material = material
        self.isSelectable = isSelectable
    }
}

public class CameraComponent: Component {
    public weak var node: Node?

    public var projection = CameraProjection()

    public var fieldOfViewYDegrees: Float {
        get { projection.fieldOfViewYDegrees }
        set { projection.fieldOfViewYDegrees = newValue }
    }

    public var fieldOfViewYRadians: Float {
        get { projection.fieldOfViewYRadians }
        set { projection.fieldOfViewYRadians = newValue }
    }

    public var fov: Float {
        get { fieldOfViewYDegrees }
        set { fieldOfViewYDegrees = newValue }
    }

    public var near: Float {
        get { projection.nearClip }
        set { projection.nearClip = newValue }
    }

    public var far: Float {
        get { projection.farClip }
        set { projection.farClip = newValue }
    }

    public var aspect: Float {
        get { projection.aspectRatio }
        set { projection.aspectRatio = newValue }
    }

    public var projectionMatrix: Matrix4x4 {
        projection.matrix
    }
    
    public var viewMatrix: Matrix4x4 {
        guard let node = node else { return .identity() }
        return node.worldMatrix.inverse
    }
    
    public init(
        fieldOfViewYDegrees: Float = CameraProjection.defaultFieldOfViewYDegrees,
        near: Float = CameraProjection.defaultNearClip,
        far: Float = CameraProjection.defaultFarClip,
        aspect: Float = CameraProjection.defaultAspectRatio
    ) {
        self.projection = CameraProjection(
            fieldOfViewYDegrees: fieldOfViewYDegrees,
            aspectRatio: aspect,
            nearClip: near,
            farClip: far
        )
    }

    public convenience init(
        fov: Float,
        near: Float = CameraProjection.defaultNearClip,
        far: Float = CameraProjection.defaultFarClip,
        aspect: Float = CameraProjection.defaultAspectRatio
    ) {
        self.init(fieldOfViewYDegrees: fov, near: near, far: far, aspect: aspect)
    }

    public func setAspect(width: Float, height: Float) {
        projection.setAspect(width: width, height: height)
    }
}
