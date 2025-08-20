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
    
    let onRendererReady: ((Renderer) -> Void)?
    
    init(onRendererReady: ((Renderer) -> Void)? = nil) {
        self.onRendererReady = onRendererReady
    }
    
    final class Coordinator: NSObject, MTKViewDelegate {
        private var renderer: Renderer?
        private let onRendererReady: ((Renderer) -> Void)?
        private var lastMousePosition: CGPoint = .zero
        
        init(onRendererReady: ((Renderer) -> Void)?) {
            self.onRendererReady = onRendererReady
        }

        func configure(view: MTKView) {
            let device = MTLCreateSystemDefaultDevice()
            guard let dev = device else {
                print("No Metal device available"); view.isPaused = true; return
            }
            view.device = dev
            view.colorPixelFormat = .bgra8Unorm
            view.depthStencilPixelFormat = .depth32Float  // Enable depth buffer
            view.preferredFramesPerSecond = 60
            view.enableSetNeedsDisplay = false
            view.isPaused = false

            do {
                let r = try Renderer(device: dev, backbufferFormat: view.colorPixelFormat)
                renderer = r
                view.delegate = self
                
                // Notify that renderer is ready
                onRendererReady?(r)
            } catch {
                print("Renderer init failed: \(error)")
                view.isPaused = true
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { renderer?.draw(in: view) }
        
        // MARK: - Input Handling
        
        func handleKeyPress(_ key: String) {
            renderer?.handleKeyPress(key)
        }
        
        func handleMouseMovement(deltaX: Float, deltaY: Float) {
            renderer?.handleMouseMovement(deltaX: deltaX, deltaY: deltaY)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(onRendererReady: onRendererReady) }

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
