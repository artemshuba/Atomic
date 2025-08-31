//
//  EngineHostView.swift
//  DemoApp
//
//  Created by Artem Shuba on 31/08/2025.
//

import SwiftUI
import MetalKit
import HardcoreEngine

struct EngineHostView: View {
    private let engine: Engine
    private let renderer: MetalRenderer
    
    init(engine: Engine, renderer: MetalRenderer) {
        self.engine = engine
        self.renderer = renderer
    }
    
    var body: some View {
        MetalContainerView(engine: engine, renderer: renderer)
    }
}

#if os(iOS)
typealias PlatformVR = UIViewRepresentable
#else
typealias PlatformVR = NSViewRepresentable
#endif

private struct MetalContainerView: PlatformVR {
    let engine: Engine
    let renderer: MetalRenderer
    
    func makeCoordinator() -> Coordinator { Coordinator(engine: engine, renderer: renderer) }

    #if os(iOS)
    func makeUIView(context: Context) -> MTKView { setup(mtk: MTKView(frame: .zero), ctx: context) }
    func updateUIView(_ view: MTKView, context: Context) {}
    #else
    func makeNSView(context: Context) -> MTKView { setup(mtk: MTKView(frame: .zero), ctx: context) }
    func updateNSView(_ view: MTKView, context: Context) {}
    #endif

    private func setup(mtk: MTKView, ctx: Context) -> MTKView {
        mtk.isPaused = false
        mtk.enableSetNeedsDisplay = false
        mtk.preferredFramesPerSecond = 60

        mtk.delegate = ctx.coordinator
        
        try! renderer.attachTo(view: mtk)

        return mtk
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        private let engine: Engine
        private let renderer: MetalRenderer
        private var last: CFTimeInterval = CACurrentMediaTime()

        init(engine: Engine, renderer: MetalRenderer) {
            self.engine = engine
            self.renderer = renderer
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            engine.updateDrawableSize(to: size)
        }

        func draw(in view: MTKView) {
            let now = CACurrentMediaTime()
            let dt = Float(now - last)
            last = now
            engine.tick(dt)
        }
    }
}
