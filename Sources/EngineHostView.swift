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
    private let renderer: Renderer
    
    init(engine: Engine, renderer: Renderer) {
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
    let renderer: Renderer
    
    func makeCoordinator() -> Coordinator { Coordinator(engine: engine, renderer: renderer) }

    private func setup(mtk: GameMTKView, ctx: Context) -> MTKView {
        mtk.isPaused = false
        mtk.enableSetNeedsDisplay = false
        mtk.preferredFramesPerSecond = 60

        mtk.delegate = ctx.coordinator
        
        try! renderer.attachTo(view: mtk)

        return mtk
    }
    
    #if os(macOS)
    func makeNSView(context: Context) -> MTKView { setup(mtk: GameMTKView(), ctx: context) }
    func updateNSView(_ view: MTKView, context: Context) {}
    #endif

    #if os(iOS)
    func makeUIView(context: Context) -> MTKView { setup(mtk: GameMTKView(), ctx: context) }
    func updateUIView(_ view: MTKView, context: Context) {}
    #endif
}

class GameMTKView: MTKView {
    override var acceptsFirstResponder: Bool { true }
    
    override func keyDown(with event: NSEvent) {
        Input.shared.setKeyPressed(event.keyCode, pressed: true)
    }
    
    override func keyUp(with event: NSEvent) {
        Input.shared.setKeyPressed(event.keyCode, pressed: false)
    }
    
    override func flagsChanged(with event: NSEvent) {
        // Track Shift (56)
        // We can check event.modifierFlags.contains(.shift)
        // But to fit our Input system which tracks keyCodes, we can just check the specific key code of the event
        // flagsChanged events still have a keyCode for the modifier that changed.
        
        // However, flagsChanged doesn't tell us if it was pressed or released directly via a simple bool property like isARepeat
        // We have to check the flags.
        
        let isShiftPressed = event.modifierFlags.contains(.shift)
        Input.shared.setKeyPressed(KeyCode.shift, pressed: isShiftPressed)
        
        // We could add others if needed (Ctrl, Opt, Cmd)
    }
    
    override func mouseDown(with event: NSEvent) {
        print("Mouse Down")
        Input.shared.setLeftMouseButtonPressed(true)
    }
    
    override func mouseUp(with event: NSEvent) {
        print("Mouse Up")
        Input.shared.setLeftMouseButtonPressed(false)
    }
    
    override func mouseMoved(with event: NSEvent) {
        // Only capture if we are key window
        guard window?.isKeyWindow == true else { return }
        
        // Use delta directly
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }
    
    override func mouseDragged(with event: NSEvent) {
        // Same logic as mouseMoved, but for when button is pressed
        guard window?.isKeyWindow == true else { return }
        
        let deltaX = Float(event.deltaX)
        let deltaY = Float(event.deltaY)
        Input.shared.setMouseDelta(Vector2(deltaX, deltaY))
    }
    
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        // Enable mouse moved events
        window?.acceptsMouseMovedEvents = true
    }
}

extension MetalContainerView {
    final class Coordinator: NSObject, MTKViewDelegate {
        private let engine: Engine
        private let renderer: Renderer
        private var last: CFTimeInterval = CACurrentMediaTime()

        init(engine: Engine, renderer: Renderer) {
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
