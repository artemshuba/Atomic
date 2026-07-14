/// Source-compatible Apple-platform construction conveniences. Keeping concrete backend selection in
/// `Sources/Metal` prevents the neutral `SceneRuntime` implementation from naming `MetalRenderer`.
public extension SceneRuntime {
    /// Creates a runtime using an injected compatibility renderer or Atomic's default Metal backend.
    /// Backend selection happens exactly once during this initializer.
    convenience init(
        renderer: (any Renderer)? = nil,
        resources: AssetRegistry = AssetRegistry(),
        sceneBuildProducts: SceneBuildProductLoaderRegistry = .engineDefaults(),
        sceneBuilder: SceneRuntimeBuilder? = nil
    ) throws {
        let backend = if let renderer {
            MetalRenderBackendFactory.adapting(renderer)
        } else {
            try MetalRenderBackendFactory().makeBackend(configuration: RenderConfiguration())
        }
        try self.init(
            backend: backend,
            resources: resources,
            sceneBuildProducts: sceneBuildProducts,
            sceneBuilder: sceneBuilder
        )
    }

    /// Creates a runtime with the default Metal backend and an empty asset registry.
    convenience init(sceneBuilder: SceneRuntimeBuilder? = nil) throws {
        try self.init(renderer: nil, resources: AssetRegistry(), sceneBuilder: sceneBuilder)
    }
}
