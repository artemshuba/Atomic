//
//  Camera.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public final class Camera {
    public var position = Vector3.zero
    /// Euler angles in radians: x = pitch (up/down), y = yaw (left/right), z = roll
    public var rotation: Vector3 = .init(0, 0, 0)
    
    public var fovY: Float = .pi / 3
    public var near: Float = 0.01
    public var far:  Float = 100
    public var aspect: Float = 1
    
    /// View = lookAt(eye, eye + forward, up), where forward/up derived from rotation.
    public var view: Matrix4x4 {
        let R = rotationMatrixZYX(rotation)              // world rotation of the camera
        let f4 = R * Vector4(0, 0, 1, 0)                // camera forward in world (w = 0 for directions)
        let u4 = R * Vector4(0, 1,  0, 0)                // camera up in world
        let forward = Vector3(f4.x, f4.y, f4.z).normalized()
        let up      = Vector3(u4.x, u4.y, u4.z).normalized()
        return .lookAt(eye: position, target: position + forward, up: up)
    }
    
    public var projection: Matrix4x4 {
        .perspective(fovY: fovY, aspect: aspect, near: near, far: far)
    }
    
    public init() {
        
    }
    
    public init(position: Vector3, rotation: Vector3 = .zero) {
        self.position = position
        self.rotation = rotation
    }
    
    // Helper: build rotation from Euler Z * Y * X (roll * yaw * pitch)
    private func rotationMatrixZYX(_ e: Vector3) -> Matrix4x4 {
        let rx = Matrix4x4.rotationX(e.x)
        let ry = Matrix4x4.rotationY(e.y)
        let rz = Matrix4x4.rotationZ(e.z)
        // World = Rz * Ry * Rx  (YXZ/XYZ — вопрос вкуса; фиксируем ZYX и тестами)
        return rz * (ry * rx)
    }
}

extension Float {
    var toDegrees: Float { self * 180 / .pi }
    var toRadians: Float { self * .pi / 180 }
}
