//
//  RenderLoop.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import OSLog

/// Parts of the drawable covered by host UI (toolbar, sidebars, inspector), in the same
/// pixel space as the drawable size. The render loop uses these to shift the camera's
/// optical center so content frames within the *visible* region while still rendering
/// edge-to-edge under that UI. Default `.zero` means the whole drawable is visible.
public struct ViewportSafeAreaInsets: Equatable, Sendable {
    /// Top covered inset in pixels.
    public var top: Float
    /// Left covered inset in pixels.
    public var left: Float
    /// Bottom covered inset in pixels.
    public var bottom: Float
    /// Right covered inset in pixels.
    public var right: Float

    /// Insets with no covered viewport edges.
    public static let zero = ViewportSafeAreaInsets()

    /// Creates viewport safe-area insets.
    public init(top: Float = 0, left: Float = 0, bottom: Float = 0, right: Float = 0) {
        self.top = top
        self.left = left
        self.bottom = bottom
        self.right = right
    }
}

/// Coordinates fixed-step scene updates and renderer frame submission for a ``SceneView``.
@MainActor
public final class RenderLoop {
    private static let logger = AtomicLog.logger("RenderLoop")
    /// Default temporary continuous rendering window for interaction/easing.
    public static let defaultContinuousRenderDuration: TimeInterval = 0.5

    private let renderer: Renderer
    
    private let fixedDelta: Float = 1.0 / 60.0
    private var deltaAccumulator: Float = 0
    private var maxFrameDelta: Float = 1.0 / 10.0
    
    /// Scene currently driven by this loop.
    public private(set) var scene: Scene?
    /// Optional camera node used instead of the scene's active camera.
    public var renderCameraOverride: Node? {
        didSet {
            Self.logger.info(
                "Render camera override set name='\(self.renderCameraOverride?.name ?? "nil", privacy: .public)' hasCamera=\(self.renderCameraOverride?.getComponent(CameraComponent.self) != nil, privacy: .public)"
            )
            applyDrawableSizeToRenderCamera()
            requestRender()
        }
    }
    private var didLogMissingRenderCamera = false
    
    private var currentDrawableSize: CGSize = .zero
    var renderRequestHandler: (@MainActor () -> Void)?
    var continuousRenderingRequestHandler: (@MainActor (TimeInterval) -> Void)?

    /// Fires once per render tick, after the renderer has produced a frame (so `renderer.stats` is
    /// current). Internal multicast; hosts subscribe via `SceneRuntime.addRenderObserver(_:)`.
    let frameRendered = EventSource<Void>()

    /// Drawable regions covered by host chrome. Setting this re-frames the camera so
    /// content stays centered in the visible area (the content itself still renders
    /// edge-to-edge under the chrome). In the same pixel space as `drawableSize`.
    public var viewportSafeAreaInsets: ViewportSafeAreaInsets = .zero {
        didSet {
            guard oldValue != viewportSafeAreaInsets else { return }
            applyProjectionLayoutToCameras()
            requestRender()
        }
    }

    /// Most recent drawable size in pixels reported by the host view, or zero
    /// before the first layout. Hosts use this to size offscreen still renders
    /// to match the live viewport.
    public var drawableSize: CGSize {
        currentDrawableSize
    }

    /// Creates a render loop for a renderer.
    public init(renderer: Renderer) {
        self.renderer = renderer
    }

    /// Updates the current drawable size in pixels and requests a redraw.
    public func updateDrawableSize(to size: CGSize) {
        currentDrawableSize = size
        applyProjectionLayoutToCameras()
        requestRender()
    }
    
    /// Sets the scene driven by this loop and clears renderer resource caches.
    public func setScene(_ scene: Scene) {
        self.scene = scene
        renderer.clearResourceCache()
        if currentDrawableSize.width > 0 && currentDrawableSize.height > 0 {
            updateDrawableSize(to: currentDrawableSize)
        }
        requestRender()
    }

    /// Requests one host-view redraw when the attached `SceneView` is in on-demand mode.
    /// Continuous `SceneView` instances ignore this because the display link is already active.
    public func requestRender() {
        renderRequestHandler?()
    }

    /// Requests temporary continuous drawing, useful for input drags, scroll inertia, and
    /// short camera easing while an otherwise static view is configured for on-demand rendering.
    public func requestContinuousRendering(for duration: TimeInterval = RenderLoop.defaultContinuousRenderDuration) {
        continuousRenderingRequestHandler?(max(0, duration))
    }

    /// Advances simulation and submits one render frame.
    public func tick(_ deltaTime: Float) {
        guard let scene = scene else { return }

        // --- Update (fixed step) ---
        let clampedDelta = min(deltaTime, maxFrameDelta)
        deltaAccumulator += clampedDelta
        while deltaAccumulator >= fixedDelta {
            scene.update(fixedDelta)
            deltaAccumulator -= fixedDelta
        }
        renderCameraOverride?.update(deltaTime: clampedDelta)

        if renderCameraOverride == nil && scene.activeCamera == nil && !didLogMissingRenderCamera {
            Self.logger.warning("Rendering scene without viewport override or scene active camera")
            didLogMissingRenderCamera = true
        } else if renderCameraOverride != nil || scene.activeCamera != nil {
            didLogMissingRenderCamera = false
        }
        
        renderer.render(scene: scene, cameraOverride: renderCameraOverride) { [weak self] in
            guard let self else { return }
            // Keep on-demand hosts awake while the renderer is loading resources or while a progressive
            // preview is still converging (sample accumulation, denoise, upscale). Each still-unconverged
            // frame re-arms the window; once converged the window lapses and the view idles.
            if renderer.hasPendingRenderResources || renderer.wantsContinuousRendering {
                requestContinuousRendering(for: RenderLoop.defaultContinuousRenderDuration)
            }

            frameRendered.send()
        }
    }

    /// Re-applies aspect + safe-area framing to every camera the loop may render through.
    private func applyProjectionLayoutToCameras() {
        if let camera = scene?.activeCamera?.getComponent(CameraComponent.self) {
            applyProjectionLayout(to: camera)
        }
        applyDrawableSizeToRenderCamera()
    }

    private func applyDrawableSizeToRenderCamera() {
        guard let camera = renderCameraOverride?.getComponent(CameraComponent.self) else { return }
        applyProjectionLayout(to: camera)
    }

    private func applyProjectionLayout(to camera: CameraComponent) {
        guard currentDrawableSize.width > 0, currentDrawableSize.height > 0 else { return }
        camera.setAspect(width: Float(currentDrawableSize.width), height: Float(currentDrawableSize.height))
        camera.principalPointOffset = principalPointOffset(for: currentDrawableSize)
    }

    /// Clip-space optical-center shift that frames content within the safe area while the
    /// drawable still renders edge-to-edge. A point on the view axis projects to `-offset`,
    /// so a wider right inset (e.g. an inspector) pushes content left, into the visible part.
    private func principalPointOffset(for size: CGSize) -> SIMD2<Float> {
        guard size.width > 0, size.height > 0 else { return .zero }
        let x = (viewportSafeAreaInsets.right - viewportSafeAreaInsets.left) / Float(size.width)
        let y = (viewportSafeAreaInsets.top - viewportSafeAreaInsets.bottom) / Float(size.height)
        return SIMD2<Float>(x, y)
    }
}
