//
//  Transform.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// A value-type local transform (position, Euler rotation in radians, scale). ``Node`` holds its
/// transform as individual properties; this is a standalone bundle for callers that pass transforms
/// around.
public struct Transform {
    /// Local-space position.
    public var position: Vector3
    /// Local-space Euler rotation in **radians** (applied Z·Y·X).
    public var rotation: Vector3
    /// Local-space scale.
    public var scale: Vector3
    
    var localMatrix: Matrix4x4 {
        let t = Matrix4x4.translation(position)
        let rX = Matrix4x4.rotationX(rotation.x)
        let rY = Matrix4x4.rotationY(rotation.y)
        let rZ = Matrix4x4.rotationZ(rotation.z)
        let s = Matrix4x4.scale(scale)
        return t * (rZ * rY * rX) * s
    }
    
    /// Creates a local transform.
    public init(position: Vector3 = Vector3(0, 0, 0), rotation: Vector3 = Vector3(0, 0, 0), scale: Vector3 = Vector3(1, 1, 1)) {
        self.position = position
        self.rotation = rotation
        self.scale = scale
    }
}
