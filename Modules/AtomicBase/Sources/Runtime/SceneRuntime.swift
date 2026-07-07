import Foundation
import Metal

/// The services a ``SceneRuntimeBuilder`` can use while constructing a scene: the active
/// ``Renderer`` and the ``AssetRegistry`` to load meshes, materials, and textures from.
@MainActor
public struct SceneRuntimeContext {
    /// The renderer that will draw scenes built in this context.
    public let renderer: any Renderer
    /// The registry used to resolve and load assets referenced by the scene.
    public let resources: AssetRegistry

    /// The Metal device backing the renderer, for callers that need to create GPU resources.
    public var device: MTLDevice {
        renderer.device
    }

    /// A texture loader bound to the renderer's device.
    public var textureLoader: TextureLoader {
        TextureLoader(device: device)
    }
}

/// Builds the initial ``Scene`` for a ``SceneRuntime``, given access to the renderer and assets.
public typealias SceneRuntimeBuilder = @MainActor (SceneRuntimeContext) throws -> Scene

/// Owns the pieces needed to drive a scene: the ``RenderLoop``, the ``Renderer``, and the
/// ``AssetRegistry``. This is the engine's main entry point — create one, set a scene, and host it
/// with a ``SceneView``.
@MainActor
public final class SceneRuntime {
    /// Drives per-frame updates and rendering of the current scene.
    public let renderLoop: RenderLoop
    /// The renderer the loop submits frames to.
    public let renderer: any Renderer
    /// The registry used to load assets into scenes.
    public let resources: AssetRegistry
    /// Background-safe registry for URL-backed scene build products.
    public let sceneBuildProducts: SceneBuildProductLoaderRegistry

    /// Creates a runtime.
    /// - Parameters:
    ///   - renderer: The renderer to use; a default ``MetalRenderer`` is created when `nil`.
    ///   - resources: The asset registry for loading meshes/materials/textures.
    ///   - sceneBuildProducts: The registry for background-safe scene build product loaders. By
    ///     default this contains the engine's self-contained `.ascene` / `.hscene` loader.
    ///   - sceneBuilder: Optional builder invoked immediately to produce the initial scene.
    /// - Throws: Rethrows failures from creating the default renderer or running the builder.
    public init(
        renderer: (any Renderer)? = nil,
        resources: AssetRegistry = AssetRegistry(),
        sceneBuildProducts: SceneBuildProductLoaderRegistry = .engineDefaults(),
        sceneBuilder: SceneRuntimeBuilder? = nil
    ) throws {
        let renderer = try renderer ?? MetalRenderer()
        self.renderer = renderer
        self.resources = resources
        self.sceneBuildProducts = sceneBuildProducts
        self.renderLoop = RenderLoop(renderer: renderer)

        if let sceneBuilder {
            try rebuildScene(using: sceneBuilder)
        }
    }

    /// Creates a runtime with a default renderer and an empty asset registry.
    public convenience init(sceneBuilder: SceneRuntimeBuilder? = nil) throws {
        try self.init(renderer: nil, resources: AssetRegistry(), sceneBuilder: sceneBuilder)
    }

    /// The context passed to scene builders, bundling the renderer and asset registry.
    public var context: SceneRuntimeContext {
        SceneRuntimeContext(renderer: renderer, resources: resources)
    }

    /// Makes `scene` the scene the loop updates and renders.
    ///
    /// - Performance: This clears the renderer's GPU resource cache, so meshes and textures are
    ///   re-uploaded on the next frame. Swap scenes when needed, not every frame.
    public func setScene(_ scene: Scene) {
        renderLoop.setScene(scene)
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
        renderLoop.teardown()
    }
}
