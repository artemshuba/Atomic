//
//  MetalView.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//

import SwiftUI
import MetalKit
import QuartzCore
import HardcoreCore
import HardcoreEngine
import HardcoreInput
import HardcoreMetal

public struct MetalView: NSViewRepresentable {
    let engine: Engine
    let onReady: (() -> Void)?
    
    public init(engine: Engine, onReady: (() -> Void)? = nil) {
        self.engine = engine
        self.onReady = onReady
    }
    
    public final class Coordinator: NSObject, MTKViewDelegate {
        private let engine: Engine
        private var inputManager: InputManager?
        private let onReady: (() -> Void)?
        private var lastMousePosition: CGPoint = .zero
        private var lastFrameTime: CFTimeInterval = 0
        
        init(engine: Engine, onReady: (() -> Void)?) {
            self.engine = engine
            self.onReady = onReady
            self.lastFrameTime = CACurrentMediaTime()
        }

        func configure(view: MTKView) {
            // Get Metal device from the engine's renderer
            guard let metalRenderer = engine.currentRenderer as? MetalRenderer,
                  let metalDevice = metalRenderer.graphicsDevice as? MetalGraphicsDevice,
                  let mtlDevice = metalDevice.metalDevice else {
                print("Failed to get MTLDevice from engine")
                view.isPaused = true
                return
            }
            
            // Configure the view
            view.device = mtlDevice
            view.colorPixelFormat = .bgra8Unorm
            view.depthStencilPixelFormat = .depth32Float
            view.preferredFramesPerSecond = 60
            view.enableSetNeedsDisplay = false
            view.isPaused = false
            view.delegate = self

            // Notify that view is ready
            onReady?()
        }

        public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        public func draw(in view: MTKView) {
            // Calculate delta time
            let currentTime = CACurrentMediaTime()
            let deltaTime = currentTime - lastFrameTime
            lastFrameTime = currentTime
            
            // Update engine with real delta time
            engine.update(deltaTime: deltaTime)
            
            // Render the frame
            engine.render(in: view)
        }
        
        // MARK: - Input Handling
        
        func handleKeyPress(_ key: String) {
            // TODO: cache
            let inputManager = engine.scene?.component(ofType: InputManager.self)
            inputManager?.handleKeyPress(key)
        }
        
        func handleKeyRelease(_ key: String) {
            let inputManager = engine.scene?.component(ofType: InputManager.self)
            inputManager?.handleKeyRelease(key)
        }
        
        func handleMouseMovement(deltaX: Float, deltaY: Float) {
            let inputManager = engine.scene?.component(ofType: InputManager.self)
            inputManager?.handleMouseMovement(deltaX: deltaX, deltaY: deltaY)
        }
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(engine: engine, onReady: onReady)
    }

    public func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero)
        context.coordinator.configure(view: v)
        
        // Add input handling
        let inputView = InputHandlingView(coordinator: context.coordinator)
        v.addSubview(inputView)
        inputView.frame = v.bounds
        inputView.autoresizingMask = [.width, .height]
        
        return v
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {}
}

// MARK: - Input Handling View

class InputHandlingView: NSView {
    private let coordinator: MetalView.Coordinator
    
    init(coordinator: MetalView.Coordinator) {
        self.coordinator = coordinator
        super.init(frame: .zero)
        
        // Enable input
        self.wantsRestingTouches = true
        self.allowedTouchTypes = [.direct]
    }
    
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }
    
    override var acceptsFirstResponder: Bool { true }
    
    override func keyDown(with event: NSEvent) {
        let key = event.charactersIgnoringModifiers ?? ""
        coordinator.handleKeyPress(key)
    }
    
    override func keyUp(with event: NSEvent) {
        let key = event.charactersIgnoringModifiers ?? ""
        coordinator.handleKeyRelease(key)
    }
    
    override func mouseDragged(with event: NSEvent) {
        let deltaX = Float(event.deltaX)
        let deltaY = Float(event.deltaY)
        coordinator.handleMouseMovement(deltaX: deltaX, deltaY: deltaY)
    }
    
    override func mouseDown(with event: NSEvent) {
        // Capture mouse for continuous movement
        self.window?.makeFirstResponder(self)
    }
}
