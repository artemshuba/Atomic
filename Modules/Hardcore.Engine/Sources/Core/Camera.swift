//
//  Camera.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public final class Camera {
    public var position = Vector3.zero
    public var target   = Vector3.zero
    public var up       = Vector3(0, 1, 0)
    
    public var fovY: Float = .pi/3
    public var near: Float = 0.01
    public var far:  Float = 100
    public var aspect: Float = 1
    
    public var view: Matrix4x4 { .lookAt(eye: position, target: target, up: up) }
    public var projection: Matrix4x4 { .perspective(fovY: fovY, aspect: aspect, near: near, far: far) }
    
    public init() {
        
    }
    
    public init(position: Vector3, target: Vector3) {
        self.position = position
        self.target   = target
    }
}
