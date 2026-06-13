//
//  Engine.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import OSLog

@MainActor
public final class Engine {
    private static let logger = Logger(subsystem: "com.ashuba.AtomicFoundation", category: "Engine")

    private let renderer: Renderer
    
    private let fixedDelta: Float = 1.0 / 60.0
    private var deltaAccumulator: Float = 0
    private var maxFrameDelta: Float = 1.0 / 10.0
    
    public private(set) var scene: Scene?
    public var renderCameraOverride: Node? {
        didSet {
            Self.logger.info(
                "Render camera override set name='\(self.renderCameraOverride?.name ?? "nil", privacy: .public)' hasCamera=\(self.renderCameraOverride?.getComponent(CameraComponent.self) != nil, privacy: .public)"
            )
            applyDrawableSizeToRenderCamera()
        }
    }
    private var didLogMissingRenderCamera = false
    
    private var currentDrawableSize: CGSize = .zero

    /// Most recent drawable size in pixels reported by the host view, or zero
    /// before the first layout. Hosts use this to size offscreen still renders
    /// to match the live viewport.
    public var drawableSize: CGSize {
        currentDrawableSize
    }

    public init(renderer: Renderer) {
        self.renderer = renderer
    }
    
    public func updateDrawableSize(to size: CGSize) {
        currentDrawableSize = size
        if let scene = scene, let cameraNode = scene.activeCamera, let camera = cameraNode.getComponent(CameraComponent.self) {
            camera.setAspect(width: Float(size.width), height: Float(size.height))
        }
        applyDrawableSizeToRenderCamera()
    }
    
    public func setScene(_ scene: Scene) {
        self.scene = scene
        renderer.clearResourceCache()
        if currentDrawableSize.width > 0 && currentDrawableSize.height > 0 {
            updateDrawableSize(to: currentDrawableSize)
        }
    }

    public func tick(_ deltaTime: Float) {
        guard let scene = scene else { return }

        // --- Update (fixed step) ---
        let clampedDelta = min(deltaTime, maxFrameDelta)
        deltaAccumulator += clampedDelta
        while deltaAccumulator >= fixedDelta {
            scene.update(fixedDelta)
            deltaAccumulator -= fixedDelta
        }
        renderCameraOverride?.update(deltaTime: clampedDelta)

        if renderCameraOverride == nil && scene.activeCamera == nil && !didLogMissingRenderCamera {
            Self.logger.warning("Rendering scene without viewport override or scene active camera")
            didLogMissingRenderCamera = true
        } else if renderCameraOverride != nil || scene.activeCamera != nil {
            didLogMissingRenderCamera = false
        }
        
        renderer.render(scene: scene, cameraOverride: renderCameraOverride)
    }

    private func applyDrawableSizeToRenderCamera() {
        guard currentDrawableSize.width > 0,
              currentDrawableSize.height > 0,
              let camera = renderCameraOverride?.getComponent(CameraComponent.self) else {
            return
        }

        camera.setAspect(width: Float(currentDrawableSize.width), height: Float(currentDrawableSize.height))
    }
}
