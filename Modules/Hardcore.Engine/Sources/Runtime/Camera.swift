//
//  Camera.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public final class Camera {
    public var position = Vector3.zero
    /// Euler angles in radians: x = pitch, y = yaw, z = roll. Local forward is `-Z`.
    public var rotation: Vector3 = .init(0, 0, 0)

    public var projectionParameters = CameraProjection(
        fieldOfViewYRadians: .pi / 3,
        aspectRatio: 1,
        nearClip: 0.01,
        farClip: 100
    )

    public var fovY: Float {
        get { projectionParameters.fieldOfViewYRadians }
        set { projectionParameters.fieldOfViewYRadians = newValue }
    }

    public var fieldOfViewYDegrees: Float {
        get { projectionParameters.fieldOfViewYDegrees }
        set { projectionParameters.fieldOfViewYDegrees = newValue }
    }

    public var near: Float {
        get { projectionParameters.nearClip }
        set { projectionParameters.nearClip = newValue }
    }

    public var far: Float {
        get { projectionParameters.farClip }
        set { projectionParameters.farClip = newValue }
    }

    public var aspect: Float {
        get { projectionParameters.aspectRatio }
        set { projectionParameters.aspectRatio = newValue }
    }

    public var forward: Vector3 {
        let f4 = rotationMatrixZYX(rotation) * Vector4(0, 0, -1, 0)
        return Vector3(f4.x, f4.y, f4.z).normalized()
    }

    public var up: Vector3 {
        let u4 = rotationMatrixZYX(rotation) * Vector4(0, 1, 0, 0)
        return Vector3(u4.x, u4.y, u4.z).normalized()
    }

    /// View = lookAt(eye, eye + forward, up), using the engine's Metal-style local axes.
    public var view: Matrix4x4 {
        .lookAt(eye: position, target: position + forward, up: up)
    }
    
    public var projection: Matrix4x4 {
        projectionParameters.matrix
    }
    
    public init() {
        
    }
    
    public init(position: Vector3, rotation: Vector3 = .zero) {
        self.position = position
        self.rotation = rotation
    }

    public func setAspect(width: Float, height: Float) {
        projectionParameters.setAspect(width: width, height: height)
    }

    public func lookAt(target: Vector3) {
        let forward = (target - position).normalized()
        guard forward.length() > 0 else { return }

        let yaw = atan2(-forward.x, -forward.z)
        let pitch = asin(forward.y)
        rotation = Vector3(pitch, yaw, 0)
    }
    
    private func rotationMatrixZYX(_ e: Vector3) -> Matrix4x4 {
        let rx = Matrix4x4.rotationX(e.x)
        let ry = Matrix4x4.rotationY(e.y)
        let rz = Matrix4x4.rotationZ(e.z)
        return rz * (ry * rx)
    }
}

public extension Float {
    var toDegrees: Float { self * 180 / .pi }
    var toRadians: Float { self * .pi / 180 }
}
