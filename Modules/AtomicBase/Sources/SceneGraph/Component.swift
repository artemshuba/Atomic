//
//  Component.swift
//  AtomicBase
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

public enum MeshRenderLayer: Int, Sendable, Equatable {
    /// Editor/background surfaces rendered before viewport helpers and regular scene geometry.
    case background
    /// Regular scene geometry rendered over background surfaces and viewport helpers.
    case main
}

public class MeshComponent: Component {
    public weak var node: Node?
    public var mesh: Mesh {
        didSet {
            cachedWorldBounds = nil
            cachedWorldBoundsNode = nil
            cachedWorldBoundsMeshID = nil
            cachedWorldBoundsTransformVersion = nil
        }
    }
    public var material: Material? // Will be defined later
    public var isSelectable: Bool
    public var renderLayer: MeshRenderLayer
    /// Whether this mesh casts shadows. Receivers that never cast — large ground planes, floor
    /// slabs — should set this `false`: they still *receive* shadows (the forward pass samples the
    /// shadow map for every fragment), but excluding them from the caster set keeps the directional
    /// shadow fit tight to the real occluders, so a given bias stays small in world space instead
    /// of being stretched into peter-panning by a huge ground plane.
    public var castsShadows: Bool

    private var cachedWorldBounds: AxisAlignedBoundingBox?
    private weak var cachedWorldBoundsNode: Node?
    private var cachedWorldBoundsMeshID: UUID?
    private var cachedWorldBoundsTransformVersion: UInt64?

    public var worldBounds: AxisAlignedBoundingBox? {
        guard let node,
              let localBounds = mesh.bounds else {
            return nil
        }

        if cachedWorldBoundsNode === node,
           cachedWorldBoundsMeshID == mesh.id,
           cachedWorldBoundsTransformVersion == node.worldTransformVersion,
           let cachedWorldBounds {
            return cachedWorldBounds
        }

        let worldBounds = localBounds.transformed(by: node.worldMatrix)
        cachedWorldBounds = worldBounds
        cachedWorldBoundsNode = node
        cachedWorldBoundsMeshID = mesh.id
        cachedWorldBoundsTransformVersion = node.worldTransformVersion
        return worldBounds
    }
    
    public init(
        mesh: Mesh,
        material: Material? = nil,
        isSelectable: Bool = true,
        castsShadows: Bool = true,
        renderLayer: MeshRenderLayer = .main
    ) {
        self.mesh = mesh
        self.material = material
        self.isSelectable = isSelectable
        self.castsShadows = castsShadows
        self.renderLayer = renderLayer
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

    /// Optical-center shift of the projection in clip/NDC units (see `CameraProjection`).
    /// `RenderLoop` derives this from the viewport safe-area insets.
    public var principalPointOffset: SIMD2<Float> {
        get { projection.principalPointOffset }
        set { projection.principalPointOffset = newValue }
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
