//
//  Engine.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

@MainActor
public final class Engine {
    private let renderer: Renderer
    
    private let fixedDelta: Float = 1.0 / 60.0
    private var deltaAccumulator: Float = 0
    private var maxFrameDelta: Float = 1.0 / 10.0
    
    public private(set) var scene: Scene?

    public private(set) var currentScene: Scene?
    public private(set) var currentLevel: Level?
    
    // Deprecated: bspMap and collisionSystem are now part of currentLevel
    // public private(set) var bspMap: BSPMap?
    // public private(set) var collisionSystem: BSPCollision?
    
    private var currentDrawableSize: CGSize = .zero
    
    public init(renderer: Renderer) {
        self.renderer = renderer
    }
    
    public func updateDrawableSize(to size: CGSize) {
        currentDrawableSize = size
        // Updating camera aspect
        if let scene = scene, let cameraNode = scene.activeCamera, let camera = cameraNode.getComponent(CameraComponent.self) {
            camera.aspect = Float(size.width / max(size.height, 1))
        }
    }
    
    public func setScene(_ scene: Scene) {
        self.scene = scene
        renderer.clearResourceCache()
        // Apply current aspect ratio to the new scene's camera
        if currentDrawableSize.width > 0 && currentDrawableSize.height > 0 {
            updateDrawableSize(to: currentDrawableSize)
        }
    }

    public func loadLevel(_ level: Level) {
        self.currentLevel = level
        self.setScene(level.scene)
    }

    public func tick(_ deltaTime: Float) {
        // Clamp deltaTime to avoid physics explosions on first frame or lag spikes
        let dt = min(deltaTime, 0.1)
        
        guard let scene = scene else { return }
        
        // --- Update (fixed step) ---
        let clampedDelta = min(dt, maxFrameDelta)
        deltaAccumulator += clampedDelta
        while deltaAccumulator >= fixedDelta {
            scene.update(fixedDelta)
            deltaAccumulator -= fixedDelta
        }
        
        renderer.render(scene: scene)
    }
}
