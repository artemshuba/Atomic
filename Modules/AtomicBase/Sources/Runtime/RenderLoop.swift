// atomic-feature: runtime.hierarchy_timing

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

    /// Default fixed simulation step in seconds (60 Hz). Hosts that do not set
    /// ``fixedDelta`` get this exact value, preserving pre-0.8 timing byte-for-byte.
    public static let defaultFixedDelta: Float = 1.0 / 60.0
    /// Smallest permitted fixed step in seconds (1000 Hz). Steps below this risk starving
    /// rendering under the per-frame catch-up loop, so ``fixedDelta`` clamps up to it.
    public static let minimumFixedDelta: Float = 1.0 / 1000.0
    /// Largest permitted fixed step in seconds (10 Hz). Steps above this make component
    /// motion visibly coarse, so ``fixedDelta`` clamps down to it.
    public static let maximumFixedDelta: Float = 1.0 / 10.0

    private let renderer: Renderer

    private var _fixedDelta: Float = RenderLoop.defaultFixedDelta

    /// Fixed simulation step in seconds used to advance the scene. Defaults to
    /// ``defaultFixedDelta`` (60 Hz). See ``ENGINE_CONTRACTS`` "Tick Contract" for the full
    /// semantics; the essentials:
    ///
    /// - The scene advances in whole steps of this size; ``tick(_:)`` accumulates elapsed
    ///   real time and drains it one fixed step at a time. Rendering always shows the latest
    ///   completed simulation state — there is no render-state interpolation.
    /// - The value is clamped to the range ``minimumFixedDelta`` … ``maximumFixedDelta``
    ///   (1000 Hz … 10 Hz) on assignment. Reads return the clamped value. NaN assignments leave
    ///   the current step unchanged; infinities clamp to the corresponding endpoint.
    /// - Assigning mid-run is safe: only the step size changes. The accumulator (elapsed but
    ///   un-simulated time) is left untouched. The next ``tick(_:)`` drains it at the new step;
    ///   choosing a smaller step can therefore run more updates for the already-accrued time.
    ///
    /// - Important: On displays refreshing faster than `1 / fixedDelta`, component-driven
    ///   motion advances unevenly (e.g. 0-1-0-1 steps per frame at 120 Hz for a 60 Hz step),
    ///   because rendering shows the latest state without interpolation. This is the documented
    ///   latest-state policy. Matching a stable display rate reduces quantization; it does not
    ///   remove variable-cadence jitter. Rendering and simulation frequency are independent.
    public var fixedDelta: Float {
        get { _fixedDelta }
        set {
            guard !newValue.isNaN else { return }
            _fixedDelta = min(max(newValue, Self.minimumFixedDelta), Self.maximumFixedDelta)
        }
    }

    /// Whether ``tick(_:)`` advances the scene once per frame, by the time the frame took, instead of in
    /// steps of ``fixedDelta``. Off by default.
    ///
    /// Then every frame shows a new state on any display: with 60 Hz steps every second frame at 120 Hz
    /// repeats the last one, and a step as long as the frame still skips or doubles when the frames'
    /// timing varies. For viewports whose components follow the pointer or ease by elapsed time. A
    /// simulation that must repeat exactly (physics, replays) keeps the fixed steps. The elapsed time is
    /// clamped as for fixed steps, and a tick with none does not advance the scene.
    public var updatesOncePerFrame = false {
        didSet { deltaAccumulator = 0 }
    }

    private var deltaAccumulator: Float = 0
    private var maxFrameDelta: Float = 1.0 / 10.0

    /// Scene currently driven by this loop.
    public private(set) var scene: Scene?
    /// Optional camera node used instead of the scene's active camera.
    public var renderCameraOverride: Node? {
        didSet {
            Self.logger.info(
                "Render camera override set name='\(self.renderCameraOverride?.name ?? "nil")' hasCamera=\(self.renderCameraOverride?.getComponent(CameraComponent.self) != nil)"
            )
            applyDrawableSizeToRenderCamera()
            requestRender()
        }
    }
    private var didLogMissingRenderCamera = false
    /// A tick the renderer coalesced because the previous frame was still encoding. An on-demand host
    /// draws only when asked, so the request is replayed once a frame completes; otherwise a change
    /// made during that frame (a settings switch) would wait for the next camera move.
    private var hasCoalescedRenderRequest = false

    private var currentDrawableSize: CGSize = .zero
    var renderRequestHandler: (@MainActor () -> Void)?
    var continuousRenderingRequestHandler: (@MainActor (TimeInterval) -> Void)?

    /// While `true`, every ``tick(_:)`` re-arms a continuous-render window so the loop keeps drawing —
    /// and therefore keeps stepping the scene — indefinitely, **without** relying on the host toggling
    /// the view's render mode.
    ///
    /// Set by a host that needs guaranteed continuous stepping, e.g. the editor while a physics
    /// simulation is *playing*: the on-demand→continuous switch normally rides a SwiftUI-observed render
    /// mode down to the `MTKView`, and if that propagation is delayed or dropped (notably right after a
    /// Pause→Resume) the one-shot continuous window lapses and the run silently stalls. Keeping this set
    /// while playing makes the run robust to that: the loop re-arms itself each frame. Clear it on
    /// pause/stop so the viewport can idle again.
    ///
    /// - Important: this only keeps an *already-drawing* loop alive; the host must still kick one frame
    ///   (e.g. `requestContinuousRendering()`) when it sets this, so the first tick runs.
    public var keepsSteppingContinuously = false

    /// Whether the loop applies the scene's ``Scene/renderSettings`` (exposure, tone mapping, bloom,
    /// grade, AO, GI, reflections, volumetrics, fog, shadows, authored anti-aliasing) to the renderer
    /// through ``Renderer/applySceneRenderSettings(_:)``. Off by default, so hosts that set renderer
    /// state directly keep it.
    ///
    /// When on, the next ``tick(_:)`` applies the current scene's settings, and later ticks apply
    /// them again only after the scene's settings change or another scene is installed; a direct
    /// renderer edit in between lasts until then. Editors that compose scene settings with their own
    /// layers leave this off and apply the composition themselves.
    public var appliesSceneRenderSettings = false {
        didSet {
            guard appliesSceneRenderSettings != oldValue else { return }
            appliedRenderSettings = nil
            requestRender()
        }
    }
    /// The scene and settings revision last applied while ``appliesSceneRenderSettings`` is on.
    private var appliedRenderSettings: (scene: ObjectIdentifier, revision: UInt64)?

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
        renderer.clearResourceCache()
        install(scene)
    }

    /// Puts `scene` in place of the current scene, keeping the renderer's GPU resources: for a host that
    /// rebuilds the same model as a new scene (after an edit). Meshes and textures the new scene shares
    /// with the old one keep their buffers instead of uploading again; the next frame releases whatever
    /// it no longer draws, as it does after any edit. Temporal history (antialiasing, upscalers,
    /// path-tracer accumulation) carries on and resets itself where the content changed.
    ///
    /// To switch to an unrelated scene, use ``setScene(_:)``.
    public func replaceScene(_ scene: Scene) {
        if let replaced = self.scene {
            scene.continuityID = replaced.continuityID
        }
        install(scene)
    }

    private func install(_ scene: Scene) {
        self.scene = scene
        appliedRenderSettings = nil
        if currentDrawableSize.width > 0 && currentDrawableSize.height > 0 {
            updateDrawableSize(to: currentDrawableSize)
        }
        requestRender()
    }

    /// Releases the loop's references on host teardown (document/window close): drops the current scene,
    /// the render-request handlers (which capture the host view coordinator), the camera override, and
    /// every frame-rendered observer. Tells the renderer to release its resources too. After this the
    /// loop is inert and must not be ticked again. Idempotent.
    public func teardown() {
        teardownHostState()
        renderer.teardown()
    }

    /// Drops loop/host state while leaving renderer teardown to the owning backend lifecycle.
    package func teardownHostState() {
        renderRequestHandler = nil
        continuousRenderingRequestHandler = nil
        renderCameraOverride = nil
        scene = nil
        frameRendered.removeAllObservers()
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
    /// Negative or non-finite elapsed time contributes zero simulation/camera time; rendering still
    /// proceeds. Finite stalls are capped at 100 ms, so a resumed host does not simulate the whole pause.
    public func tick(_ deltaTime: Float) {
        guard let scene = scene else { return }

        // A host that needs guaranteed continuous stepping (e.g. the editor while a physics run is
        // playing) keeps `keepsSteppingContinuously` set; re-arm the window each tick so the loop can't
        // stall waiting on a delayed render-mode change to the view.
        if keepsSteppingContinuously {
            requestContinuousRendering(for: RenderLoop.defaultContinuousRenderDuration)
        }

        // --- Update ---
        let clampedDelta = deltaTime.isFinite ? min(max(0, deltaTime), maxFrameDelta) : 0
        if !updatesOncePerFrame {
            advanceInFixedSteps(scene, by: clampedDelta)
        } else if clampedDelta > 0 {
            scene.update(clampedDelta)
        }
        renderCameraOverride?.updateDetachedSubtree(deltaTime: clampedDelta)
        applySceneRenderSettingsIfNeeded(scene)

        if renderCameraOverride == nil && scene.activeCamera == nil && !didLogMissingRenderCamera {
            Self.logger.warning("Rendering scene without viewport override or scene active camera")
            didLogMissingRenderCamera = true
        } else if renderCameraOverride != nil || scene.activeCamera != nil {
            didLogMissingRenderCamera = false
        }

        renderer.render(scene: scene, cameraOverride: renderCameraOverride) { [weak self] outcome in
            guard let self else { return }
            if outcome == .coalesced {
                hasCoalescedRenderRequest = true
            } else if hasCoalescedRenderRequest {
                hasCoalescedRenderRequest = false
                requestRender()
            }
            // Keep on-demand hosts awake while the renderer is loading resources or while a progressive
            // preview is still converging (sample accumulation, denoise, upscale). Each still-unconverged
            // frame re-arms the window; once converged the window lapses and the view idles.
            if renderer.hasPendingRenderResources || renderer.wantsContinuousRendering {
                requestContinuousRendering(for: RenderLoop.defaultContinuousRenderDuration)
            }

            // Only frames that actually reached presentation count as "rendered": coalesced ticks
            // (display link running ahead of the render worker) used to fire this too, which made
            // the viewport FPS readout show the display refresh rate instead of the frame rate.
            if outcome == .presented {
                frameRendered.send()
            }
        }
    }

    /// Accumulates `delta` seconds of elapsed real time and drains it one fixed step at a time. The
    /// remainder (less than one step) is carried in `deltaAccumulator` to the next tick — never
    /// discarded — so long-run simulation time stays accurate. Rendering shows the latest completed
    /// state without interpolating by that remainder (a tradeoff documented in
    /// `fixedDelta`).
    private func advanceInFixedSteps(_ scene: Scene, by delta: Float) {
        let step = _fixedDelta
        deltaAccumulator += delta
        while deltaAccumulator >= step {
            scene.update(step)
            deltaAccumulator -= step
        }
    }

    /// Applies `scene`'s render settings when ``appliesSceneRenderSettings`` is on and they changed
    /// (or the scene did) since the last application. Two integer compares on an unchanged frame.
    private func applySceneRenderSettingsIfNeeded(_ scene: Scene) {
        guard appliesSceneRenderSettings else { return }
        let key = (scene: ObjectIdentifier(scene), revision: scene.revisions.renderSettingsRevision)
        if let applied = appliedRenderSettings, applied == key { return }
        renderer.applySceneRenderSettings(scene.renderSettings)
        appliedRenderSettings = key
    }

    /// Advances the scene by exactly one fixed step, without rendering, for headless and scripted
    /// (scenario) driving where each tick must be deterministic and no drawable is present.
    ///
    /// Unlike ``tick(_:)`` — which accumulates wall-clock time, drains it in whole fixed steps, and
    /// updates ``renderCameraOverride`` by the real frame delta — this advances both the scene and
    /// the camera override by the same `fixedDeltaTime` and submits no render frame. The caller owns
    /// the tick cadence and any ``Input`` state applied before each step.
    ///
    /// - Parameter fixedDeltaTime: The simulation step in seconds; pass a positive value. Callers
    ///   wanting timing parity with live playback use ``fixedDelta``. The value is used as given and
    ///   is not clamped or quantized, so identical step sequences produce identical simulation.
    /// - Note: Does not render, request a redraw, or fire the frame-rendered event, and reads or
    ///   clears no ``Input`` transient state — the caller (e.g. a scenario runner) manages input
    ///   each tick. No-op when no scene is set or the supplied step is non-finite or non-positive.
    public func step(fixedDeltaTime: Float) {
        guard let scene = scene, fixedDeltaTime.isFinite, fixedDeltaTime > 0 else { return }
        scene.update(fixedDeltaTime)
        renderCameraOverride?.updateDetachedSubtree(deltaTime: fixedDeltaTime)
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
