import MetalKit
import QuartzCore
import SwiftUI

#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif

public struct EngineView: View {
    private let runtime: EngineRuntime

    public init(runtime: EngineRuntime) {
        self.runtime = runtime
    }

    public init(sceneBuilder: EngineSceneBuilder? = nil) throws {
        self.runtime = try EngineRuntime(sceneBuilder: sceneBuilder)
    }

    public var body: some View {
        EngineMetalContainerView(runtime: runtime)
    }
}

#if os(iOS)
private typealias PlatformViewRepresentable = UIViewRepresentable
#else
private typealias PlatformViewRepresentable = NSViewRepresentable
#endif

private struct EngineMetalContainerView: PlatformViewRepresentable {
    let runtime: EngineRuntime

    func makeCoordinator() -> Coordinator {
        Coordinator(runtime: runtime)
    }

    private func setup(mtkView: EngineMTKView, context: Context) -> MTKView {
        mtkView.isPaused = false
        mtkView.enableSetNeedsDisplay = false
        mtkView.preferredFramesPerSecond = 60
        mtkView.delegate = context.coordinator

        do {
            try runtime.renderer.attachTo(view: mtkView)
        } catch {
            assertionFailure("Failed to attach renderer to MTKView: \(error)")
        }

        return mtkView
    }

    #if os(macOS)
    func makeNSView(context: Context) -> MTKView {
        setup(mtkView: EngineMTKView(), context: context)
    }

    func updateNSView(_ view: MTKView, context: Context) {}
    #endif

    #if os(iOS)
    func makeUIView(context: Context) -> MTKView {
        setup(mtkView: EngineMTKView(), context: context)
    }

    func updateUIView(_ view: MTKView, context: Context) {}
    #endif
}

private final class EngineMTKView: MTKView {
    #if os(macOS)
    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        Input.shared.setKeyPressed(event.keyCode, pressed: true)
    }

    override func keyUp(with event: NSEvent) {
        Input.shared.setKeyPressed(event.keyCode, pressed: false)
    }

    override func flagsChanged(with event: NSEvent) {
        Input.shared.setKeyPressed(KeyCode.shift, pressed: event.modifierFlags.contains(.shift))
    }

    override func mouseDown(with event: NSEvent) {
        Input.shared.setLeftMouseButtonPressed(true)
    }

    override func mouseUp(with event: NSEvent) {
        Input.shared.setLeftMouseButtonPressed(false)
    }

    override func rightMouseDown(with event: NSEvent) {
        Input.shared.setRightMouseButtonPressed(true)
    }

    override func rightMouseUp(with event: NSEvent) {
        Input.shared.setRightMouseButtonPressed(false)
    }

    override func mouseMoved(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }

    override func mouseDragged(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }

    override func rightMouseDragged(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        Input.shared.setMouseDelta(Vector2(Float(event.deltaX), Float(event.deltaY)))
    }

    override func scrollWheel(with event: NSEvent) {
        guard window?.isKeyWindow == true else { return }
        Input.shared.addScrollDelta(Float(event.scrollingDeltaY))
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.acceptsMouseMovedEvents = true
        window?.makeFirstResponder(self)
    }
    #endif
}

private extension EngineMetalContainerView {
    final class Coordinator: NSObject, MTKViewDelegate {
        private let runtime: EngineRuntime
        private var lastFrameTime: CFTimeInterval = CACurrentMediaTime()

        init(runtime: EngineRuntime) {
            self.runtime = runtime
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            runtime.engine.updateDrawableSize(to: size)
            runtime.renderer.updateDrawableSize(to: size)
        }

        func draw(in view: MTKView) {
            let now = CACurrentMediaTime()
            let deltaTime = Float(now - lastFrameTime)
            lastFrameTime = now
            runtime.engine.tick(deltaTime)
        }
    }
}
