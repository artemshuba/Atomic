// Metal-backed SwiftUI host adapter.
import MetalKit
import QuartzCore
import SwiftUI

#if os(macOS)
import AppKit
#elseif canImport(UIKit)
import UIKit
#endif

/// How a ``SceneView`` drives redraws.
public enum SceneViewRenderingMode: Sendable, Equatable {
    /// Redraw every display refresh — for animated/interactive scenes.
    case continuous
    /// Redraw only when the runtime requests it (`requestRender`/`requestContinuousRendering`) —
    /// for mostly-static scenes, to save power.
    case onDemand
}

/// A SwiftUI view that hosts a ``SceneRuntime`` in a Metal-backed view and drives its render loop.
public struct SceneView: View {
    private let runtime: SceneRuntime
    private let renderingMode: SceneViewRenderingMode

    /// Hosts an existing runtime.
    public init(runtime: SceneRuntime, renderingMode: SceneViewRenderingMode = .continuous) {
        self.runtime = runtime
        self.renderingMode = renderingMode
    }

    /// Creates a runtime from `sceneBuilder` and hosts it.
    /// - Throws: Rethrows failures from creating the runtime or building the scene.
    public init(
        sceneBuilder: SceneRuntimeBuilder? = nil,
        renderingMode: SceneViewRenderingMode = .continuous
    ) throws {
        self.runtime = try SceneRuntime(sceneBuilder: sceneBuilder)
        self.renderingMode = renderingMode
    }

    /// SwiftUI body hosting the Metal scene container.
    public var body: some View {
        SceneMetalContainerView(runtime: runtime, renderingMode: renderingMode)
    }
}

#if canImport(UIKit)
private typealias PlatformViewRepresentable = UIViewRepresentable
#else
private typealias PlatformViewRepresentable = NSViewRepresentable
#endif

private struct SceneMetalContainerView: PlatformViewRepresentable {
    let runtime: SceneRuntime
    let renderingMode: SceneViewRenderingMode

    func makeCoordinator() -> Coordinator {
        Coordinator(runtime: runtime)
    }

    private func setup(mtkView: SceneMTKView, context: Context) -> MTKView {
        mtkView.updatePreferredFrameRateForDisplay()
        mtkView.delegate = context.coordinator
        context.coordinator.attach(to: mtkView, renderingMode: renderingMode)

        guard let renderer = runtime.renderer as? any MetalRendererHost else {
            assertionFailure("SceneView requires a Metal-compatible renderer host")
            return mtkView
        }
        do {
            try renderer.attachTo(view: mtkView)
        } catch {
            assertionFailure("Failed to attach renderer to MTKView: \(error)")
        }
        context.coordinator.drawWhenPrepared()

        return mtkView
    }

    #if os(macOS)
    func makeNSView(context: Context) -> MTKView {
        setup(mtkView: SceneMTKView(), context: context)
    }

    func updateNSView(_ view: MTKView, context: Context) {
        context.coordinator.updateRenderingMode(renderingMode, view: view)
        context.coordinator.requestRender()
    }
    #endif

    #if canImport(UIKit)
    func makeUIView(context: Context) -> MTKView {
        setup(mtkView: SceneMTKView(), context: context)
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.updateRenderingMode(renderingMode, view: view)
        context.coordinator.requestRender()
    }
    #endif
}

private final class SceneMTKView: MTKView {
    #if os(macOS)
    /// The window's title bar is the window's, though the scene is drawn on under it (``NSView/liesUnderTitleBar(_:)``).
    override func hitTest(_ point: NSPoint) -> NSView? {
        liesUnderTitleBar(point) ? nil : super.hitTest(point)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        // The screen is only known once the view is in a window, and it can change when the
        // window is dragged to another display, so refresh the target rate here.
        updatePreferredFrameRateForDisplay()
    }
    #else
    override func didMoveToWindow() {
        super.didMoveToWindow()
        updatePreferredFrameRateForDisplay()
    }
    #endif

    /// Renders at the active display's refresh rate — up to 120 Hz on ProMotion, 60 Hz on a
    /// standard display. The system caps the request to what the display can actually drive,
    /// so the fallback (used before the view is attached to a window) is safe to set high.
    func updatePreferredFrameRateForDisplay() {
        preferredFramesPerSecond = displayMaximumFramesPerSecond ?? 120
    }
}

private extension SceneMetalContainerView {
    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        private let runtime: SceneRuntime
        private var lastFrameTime: CFTimeInterval = CACurrentMediaTime()
        private weak var view: MTKView?
        private var renderingMode: SceneViewRenderingMode = .continuous
        private var continuousRenderUntil: CFTimeInterval = 0
        #if canImport(UIKit)
        /// The system refuses GPU work from an app in the background.
        private var isInBackground = false
        #endif

        init(runtime: SceneRuntime) {
            self.runtime = runtime
            super.init()
            #if canImport(UIKit)
            observeAppInBackground()
            #endif
        }

        #if canImport(UIKit)
        private func observeAppInBackground() {
            NotificationCenter.default.addObserver(
                self, selector: #selector(didEnterBackground),
                name: UIApplication.didEnterBackgroundNotification, object: nil)
            NotificationCenter.default.addObserver(
                self, selector: #selector(willEnterForeground),
                name: UIApplication.willEnterForegroundNotification, object: nil)
        }

        @objc private func didEnterBackground() {
            isInBackground = true
            // A frame still on its way must reach the GPU before this returns.
            (runtime.renderer as? MetalRenderer)?.finishSubmittingFrames()
        }

        @objc private func willEnterForeground() {
            isInBackground = false
            lastFrameTime = CACurrentMediaTime()
            requestRender()
        }
        #endif

        func attach(to view: MTKView, renderingMode: SceneViewRenderingMode) {
            self.view = view
            updateRenderingMode(renderingMode, view: view)
            runtime.renderLoop.renderRequestHandler = { [weak self] in
                self?.requestRender()
            }
            runtime.renderLoop.continuousRenderingRequestHandler = { [weak self] duration in
                self?.requestContinuousRendering(for: duration)
            }
            requestRender()
        }

        /// Draws a frame once the renderer, still building its pipelines, has them.
        func drawWhenPrepared() {
            guard let renderer = runtime.renderer as? MetalRenderer, !renderer.isPrepared else { return }

            Task { [weak self] in
                try? await renderer.prepare(forView: true)
                self?.requestRender()
            }
        }

        func updateRenderingMode(_ renderingMode: SceneViewRenderingMode, view: MTKView) {
            let shouldConfigure = self.renderingMode != renderingMode || self.view !== view
            self.renderingMode = renderingMode
            self.view = view
            if shouldConfigure {
                configure(view: view)
            }
        }

        func requestRender() {
            guard renderingMode == .onDemand else { return }
            DispatchQueue.main.async { [weak self] in
                guard let self, let view = self.view else { return }
                self.setNeedsDisplay(view)
            }
        }

        private func requestContinuousRendering(for duration: TimeInterval) {
            guard renderingMode == .onDemand else { return }
            continuousRenderUntil = max(continuousRenderUntil, CACurrentMediaTime() + duration)
            guard let view else { return }
            view.enableSetNeedsDisplay = false
            view.isPaused = false
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            runtime.renderLoop.updateDrawableSize(to: size)
            runtime.renderer.updateDrawableSize(to: size)
        }

        func draw(in view: MTKView) {
            #if canImport(UIKit)
            guard !isInBackground else { return }
            #endif

            let now = CACurrentMediaTime()
            let deltaTime = Float(now - lastFrameTime)
            lastFrameTime = now
            // Report the chrome the view extends under (when the host uses `.ignoresSafeArea`)
            // so the camera frames content within the visible region. Cheap to set each frame:
            // the render loop ignores it unless it changed.
            runtime.renderLoop.viewportSafeAreaInsets = Self.viewportSafeAreaInsets(of: view)
            runtime.renderLoop.tick(deltaTime)
            finishOnDemandFrameIfNeeded(view)
        }

        private func configure(view: MTKView) {
            switch renderingMode {
            case .continuous:
                view.isPaused = false
                view.enableSetNeedsDisplay = false
            case .onDemand:
                view.enableSetNeedsDisplay = true
                view.isPaused = true
            }
        }

        private func finishOnDemandFrameIfNeeded(_ view: MTKView) {
            guard renderingMode == .onDemand,
                  CACurrentMediaTime() >= continuousRenderUntil else {
                return
            }
            view.enableSetNeedsDisplay = true
            view.isPaused = true
        }

        private func setNeedsDisplay(_ view: MTKView) {
            #if os(macOS)
            view.setNeedsDisplay(view.bounds)
            #else
            view.setNeedsDisplay()
            #endif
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
