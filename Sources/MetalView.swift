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
        func draw(in view: MTKView) { renderer?.draw(into: view) }
    }

    func makeCoordinator() -> Coordinator { Coordinator(onRendererReady: onRendererReady) }

    func makeNSView(context: Context) -> MTKView {
        let v = MTKView(frame: .zero)
        context.coordinator.configure(view: v)
        return v
    }

    func updateNSView(_ nsView: MTKView, context: Context) {}
}
