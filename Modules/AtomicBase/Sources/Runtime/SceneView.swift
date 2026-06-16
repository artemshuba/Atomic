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
        mtkView.updatePreferredFrameRateForDisplay()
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

private final class SceneMTKView: MTKView {
    #if os(macOS)
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        // The screen is only known once the view is in a window, and it can change when the
        // window is dragged to another display, so refresh the target rate here.
        updatePreferredFrameRateForDisplay()
    }
    #endif

    /// Renders at the active display's refresh rate — up to 120 Hz on ProMotion, 60 Hz on a
    /// standard display. The system caps the request to what the display can actually drive,
    /// so the fallback (used before the view is attached to a window) is safe to set high.
    func updatePreferredFrameRateForDisplay() {
        #if os(macOS)
        preferredFramesPerSecond = window?.screen?.maximumFramesPerSecond ?? 120
        #else
        preferredFramesPerSecond = window?.screen.maximumFramesPerSecond ?? 120
        #endif
    }
}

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
            // Report the chrome the view extends under (when the host uses `.ignoresSafeArea`)
            // so the camera frames content within the visible region. Cheap to set each frame:
            // the render loop ignores it unless it changed.
            runtime.renderLoop.viewportSafeAreaInsets = Self.viewportSafeAreaInsets(of: view)
            runtime.renderLoop.tick(deltaTime)
        }

        /// The view's safe-area insets converted from points into the drawable's pixel space,
        /// matching `RenderLoop.drawableSize`. `@MainActor`: it reads main-actor view geometry and
        /// is only ever called from the `MTKViewDelegate` callbacks, which run on the main thread.
        @MainActor
        private static func viewportSafeAreaInsets(of view: MTKView) -> ViewportSafeAreaInsets {
            let bounds = view.bounds
            let drawable = view.drawableSize
            guard bounds.width > 0, bounds.height > 0,
                  drawable.width > 0, drawable.height > 0 else {
                return .zero
            }

            let scaleX = Float(drawable.width / bounds.width)
            let scaleY = Float(drawable.height / bounds.height)
            let insets = view.safeAreaInsets
            return ViewportSafeAreaInsets(top: Float(insets.top) * scaleY,
                                          left: Float(insets.left) * scaleX,
                                          bottom: Float(insets.bottom) * scaleY,
                                          right: Float(insets.right) * scaleX)
        }
    }
}
