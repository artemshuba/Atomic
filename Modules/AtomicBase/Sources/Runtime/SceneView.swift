import MetalKit
import QuartzCore
import SwiftUI

#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif

public struct SceneView: View {
    private let runtime: SceneRuntime

    public init(runtime: SceneRuntime) {
        self.runtime = runtime
    }

    public init(sceneBuilder: SceneRuntimeBuilder? = nil) throws {
        self.runtime = try SceneRuntime(sceneBuilder: sceneBuilder)
    }

    public var body: some View {
        SceneMetalContainerView(runtime: runtime)
    }
}

#if os(iOS)
private typealias PlatformViewRepresentable = UIViewRepresentable
#else
private typealias PlatformViewRepresentable = NSViewRepresentable
#endif

private struct SceneMetalContainerView: PlatformViewRepresentable {
    let runtime: SceneRuntime

    func makeCoordinator() -> Coordinator {
        Coordinator(runtime: runtime)
    }

    private func setup(mtkView: SceneMTKView, context: Context) -> MTKView {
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
        setup(mtkView: SceneMTKView(), context: context)
    }

    func updateNSView(_ view: MTKView, context: Context) {}
    #endif

    #if os(iOS)
    func makeUIView(context: Context) -> MTKView {
        setup(mtkView: SceneMTKView(), context: context)
    }

    func updateUIView(_ view: MTKView, context: Context) {}
    #endif
}

private final class SceneMTKView: MTKView {}

private extension SceneMetalContainerView {
    final class Coordinator: NSObject, MTKViewDelegate {
        private let runtime: SceneRuntime
        private var lastFrameTime: CFTimeInterval = CACurrentMediaTime()

        init(runtime: SceneRuntime) {
            self.runtime = runtime
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            runtime.renderLoop.updateDrawableSize(to: size)
            runtime.renderer.updateDrawableSize(to: size)
        }

        func draw(in view: MTKView) {
            let now = CACurrentMediaTime()
            let deltaTime = Float(now - lastFrameTime)
            lastFrameTime = now
            runtime.renderLoop.tick(deltaTime)
        }
    }
}
