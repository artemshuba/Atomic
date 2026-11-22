import Foundation

/// The services a ``SceneRuntimeBuilder`` can use while constructing a scene.
@MainActor
public struct SceneRuntimeContext {
    /// The renderer that will draw scenes built in this context.
    public let renderer: any Renderer
    /// The registry used to resolve and load assets referenced by the scene.
    public let resources: AssetRegistry

}

/// Builds the initial ``Scene`` for a ``SceneRuntime``, given access to the renderer and assets.
public typealias SceneRuntimeBuilder = @MainActor (SceneRuntimeContext) throws -> Scene

/// Owns the pieces needed to drive a scene: the ``RenderLoop``, the ``Renderer``, and the
/// ``AssetRegistry``. This is the engine's main entry point — create one, set a scene, and host it
/// with a ``SceneView``.
@MainActor
public final class SceneRuntime {
    private let backend: any RenderBackend
    var sceneInstallationID = UUID()
    /// Drives per-frame updates and rendering of the current scene.
    public let renderLoop: RenderLoop
    /// The renderer the loop submits frames to.
    public let renderer: any Renderer
    /// The registry used to load assets into scenes.
    public let resources: AssetRegistry
    /// Background-safe registry for URL-backed scene build products.
    public let sceneBuildProducts: SceneBuildProductLoaderRegistry
    /// Stable identity of the backend selected when this runtime was created.
    public let backendID: RenderBackendID
    /// Backend features hosts can use without importing a native GPU API.
    public let rendererCapabilities: RendererCapabilities

    /// Backend-injected designated initializer. Public Apple-platform conveniences live with the
    /// Metal adapter so this neutral runtime source does not select a concrete GPU implementation.
    package init(
        backend: any RenderBackend,
        resources: AssetRegistry = AssetRegistry(),
        sceneBuildProducts: SceneBuildProductLoaderRegistry = .engineDefaults(),
        sceneBuilder: SceneRuntimeBuilder? = nil
    ) throws {
        let renderer = backend.compatibilityRenderer
        self.backend = backend
        self.renderer = renderer
        self.resources = resources
        self.sceneBuildProducts = sceneBuildProducts
        self.backendID = backend.id
        self.rendererCapabilities = backend.capabilities
        self.renderLoop = RenderLoop(renderer: renderer)

        if let sceneBuilder {
            try rebuildScene(using: sceneBuilder)
        }
    }

    /// Package construction seam used by built-in backends and backend lifecycle tests.
    package convenience init(
        backendFactory: any RenderBackendFactory,
        configuration: RenderConfiguration = RenderConfiguration(),
        resources: AssetRegistry = AssetRegistry(),
        sceneBuildProducts: SceneBuildProductLoaderRegistry = .engineDefaults(),
        sceneBuilder: SceneRuntimeBuilder? = nil
    ) throws {
        let backend = try backendFactory.makeBackend(configuration: configuration)
        try self.init(
            backend: backend,
            resources: resources,
            sceneBuildProducts: sceneBuildProducts,
            sceneBuilder: sceneBuilder
        )
    }

    /// The context passed to scene builders, bundling the renderer and asset registry.
    public var context: SceneRuntimeContext {
        SceneRuntimeContext(renderer: renderer, resources: resources)
    }

    /// Makes `scene` the scene the loop updates and renders, superseding pending async installations.
    ///
    /// - Performance: This clears the renderer's GPU resource cache, so meshes and textures are
    ///   re-uploaded on the next frame. Swap scenes when needed, not every frame.
    public func setScene(_ scene: Scene) {
        sceneInstallationID = UUID()
        renderLoop.setScene(scene)
    }

    /// Puts `scene` in place of the current one, keeping the renderer's GPU resources, superseding pending
    /// async installations: for a host that rebuilds the same model as a new scene. See
    /// ``RenderLoop/replaceScene(_:)``.
    public func replaceScene(_ scene: Scene) {
        sceneInstallationID = UUID()
        renderLoop.replaceScene(scene)
    }

    /// Whether the scene's ``Scene/renderSettings`` drive the renderer: when on, the loop applies
    /// them before the next frame and again after every change to them or a scene swap. Off by
    /// default; see ``RenderLoop/appliesSceneRenderSettings``.
    public var appliesSceneRenderSettings: Bool {
        get { renderLoop.appliesSceneRenderSettings }
        set { renderLoop.appliesSceneRenderSettings = newValue }
    }

    /// Requests a single redraw. No-op for views already rendering continuously.
    public func requestRender() {
        renderLoop.requestRender()
    }

    /// Requests temporary continuous rendering, e.g. during input drags or camera easing.
    public func requestContinuousRendering(for duration: TimeInterval = RenderLoop.defaultContinuousRenderDuration) {
        renderLoop.requestContinuousRendering(for: duration)
    }

    /// Registers `observer` to be called once per render tick, after a frame has been produced (so
    /// `renderer.stats` is current). Fires only when frames actually render — an idle on-demand
    /// runtime produces no callbacks. Multiple observers are supported.
    ///
    /// - Returns: a subscription; the observer stays active until it is cancelled or deallocated.
    ///   A game HUD can read `renderer.stats` here, or a host can drive a stats display without
    ///   polling on a timer.
    @discardableResult
    public func addRenderObserver(_ observer: @escaping @MainActor () -> Void) -> EventSubscription {
        // `frameRendered` is fired from `RenderLoop.tick`, which always runs on the main actor, so
        // bridging the non-isolated event back to a `@MainActor` observer is safe.
        renderLoop.frameRendered.addObserver { _ in
            MainActor.assumeIsolated { observer() }
        }
    }

    /// Rebuilds the scene with `builder` and the current ``context``, then installs it.
    public func rebuildScene(using builder: SceneRuntimeBuilder) throws {
        let scene = try builder(context)
        setScene(scene)
    }

    /// Releases the runtime's live engine state on host teardown (document/window close): tears down the
    /// render loop (which drops the scene, the host-view render handlers, every render observer, and the
    /// renderer's GPU resource caches + path-tracer compute stack). Call this from the owning
    /// document/store when the last window closes, so the runtime — and the hundreds of MB of GPU caches
    /// it holds — can deallocate instead of outliving the closed document. After this the runtime is
    /// inert and must not be rendered again. Idempotent.
    public func teardown() {
        renderLoop.teardownHostState()
        backend.teardown()
    }
}
