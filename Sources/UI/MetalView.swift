//
//  MetalView.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//

import SwiftUI
import MetalKit

struct MetalView: NSViewRepresentable { // use UIViewRepresentable on iOS
    typealias NSViewType = MTKView
    
    let onEngineReady: ((Engine) -> Void)?
    
    init(onEngineReady: ((Engine) -> Void)? = nil) {
        self.onEngineReady = onEngineReady
    }
    
    final class Coordinator: NSObject, MTKViewDelegate {
        private var engine: Engine?
        private let onEngineReady: ((Engine) -> Void)?
        private var lastMousePosition: CGPoint = .zero
        
        init(onEngineReady: ((Engine) -> Void)?) {
            self.onEngineReady = onEngineReady
        }

        func configure(view: MTKView) {
            do {
                let engine = try Engine()
                self.engine = engine
                
                // Set Metal device for the view (CRITICAL!)
                view.device = engine.currentRenderer.device
                view.colorPixelFormat = .bgra8Unorm
                view.depthStencilPixelFormat = .depth32Float  // Enable depth buffer
                view.preferredFramesPerSecond = 60
                view.enableSetNeedsDisplay = false
                view.isPaused = false
                view.delegate = self
                
                // Notify that engine is ready
                onEngineReady?(engine)
            } catch {
                print("Engine init failed: \(error)")
                view.isPaused = true
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { 
            // Update logic and render
            engine?.update(deltaTime: 1.0 / 60.0)
            engine?.render(in: view)
        }
        
        // MARK: - Input Handling
        
        func handleKeyPress(_ key: String) {
            engine?.currentScene.inputManager.handleKeyPress(key)
        }
        
        func handleKeyRelease(_ key: String) {
            engine?.currentScene.inputManager.handleKeyRelease(key)
        }
        
        func handleMouseMovement(deltaX: Float, deltaY: Float) {
            engine?.currentScene.inputManager.handleMouseMovement(deltaX: deltaX, deltaY: deltaY)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(onEngineReady: onEngineReady) }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero)
        context.coordinator.configure(view: v)
        
        // Add input handling
        let inputView = InputHandlingView(coordinator: context.coordinator)
        v.addSubview(inputView)
        inputView.frame = v.bounds
        inputView.autoresizingMask = [.width, .height]
        
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {}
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
