//
//  Scene.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public struct RenderItem {
    public var mesh: Mesh
    public var transform: Transform
    
    public init(mesh: Mesh, transform: Transform) {
        self.mesh = mesh
        self.transform = transform
    }
}

public class Scene {
    public var camera: Camera
    public var items: [RenderItem]
    
    public init(camera: Camera, items: [RenderItem] = []) {
        self.camera = camera
        self.items = items
    }
    
    func update(_ deltaTime: Float) {
        
    }
}
