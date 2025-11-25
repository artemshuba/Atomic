//
//  Engine.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public final class Engine {
    private let renderer: Renderer
    
    private let fixedDelta: Float = 1.0 / 60.0
    private var deltaAccumulator: Float = 0
    private var maxFrameDelta: Float = 1.0 / 10.0
    
    public private(set) var scene: Scene?

    public init(renderer: Renderer) {
        self.renderer = renderer
    }
    
    private var currentDrawableSize: CGSize = .zero
    
    public func updateDrawableSize(to size: CGSize) {
        currentDrawableSize = size
        // Updating camera aspect
        if let scene = scene, let cameraNode = scene.activeCamera, let camera = cameraNode.getComponent(CameraComponent.self) {
            camera.aspect = Float(size.width / max(size.height, 1))
        }
    }
    
    public func setScene(_ scene: Scene) {
        self.scene = scene
        // Apply current aspect ratio to the new scene's camera
        if currentDrawableSize.width > 0 && currentDrawableSize.height > 0 {
            updateDrawableSize(to: currentDrawableSize)
        }
    }

    public func tick(_ deltaTime: Float) {
        guard let scene else { return }
        
        // --- Update (fixed step) ---
        let clampedDelta = min(deltaTime, maxFrameDelta)
        deltaAccumulator += clampedDelta
        while deltaAccumulator >= fixedDelta {
            scene.update(fixedDelta)
            deltaAccumulator -= fixedDelta
        }
        
        renderer.render(scene: scene)
    }
}
