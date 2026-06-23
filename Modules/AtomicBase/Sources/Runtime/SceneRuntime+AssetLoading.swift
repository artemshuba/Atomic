import Foundation

public typealias LoadedSceneConfigurator = @MainActor (_ scene: Scene, _ asset: SceneAsset) throws -> Void

public extension SceneRuntime {
    func loadAsset(_ request: AssetLoadRequest) async throws -> LoadedAsset {
        let loadingContext = AssetLoadingContext(renderer: renderer, registry: resources)
        return try await resources.load(request, context: loadingContext)
    }

    func loadAsset(
        at url: URL,
        requestedKind: LoadedAsset.Kind? = nil,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> LoadedAsset {
        try await loadAsset(
            AssetLoadRequest(
                url: url,
                requestedKind: requestedKind,
                cachePolicy: cachePolicy
            )
        )
    }

    func loadMeshAsset(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> MeshAsset {
        let asset = try await loadAsset(at: url, requestedKind: .mesh, cachePolicy: cachePolicy)
        guard case .mesh(let mesh) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .mesh, actual: asset.kind)
        }
        return mesh
    }

    func loadSceneAsset(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> SceneAsset {
        let asset = try await loadAsset(at: url, requestedKind: .scene, cachePolicy: cachePolicy)
        guard case .scene(let scene) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .scene, actual: asset.kind)
        }
        return scene
    }

    /// Loads a scene as an immutable build product, without creating live ``Scene``/``Node`` state.
    ///
    /// This is the value boundary for future off-main scene building. The current implementation
    /// reuses the existing asset registry path; callers should still commit the returned product on
    /// the main actor with ``Scene/commitSceneBuildProduct(_:parent:)`` or ``makeScene(from:configure:)``.
    func loadSceneBuildProduct(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> SceneBuildProduct {
        let sceneAsset = try await loadSceneAsset(at: url, cachePolicy: cachePolicy)
        return SceneBuildProduct(sceneAsset: sceneAsset, sourceURL: url)
    }

    /// Creates a live scene from a previously loaded build product.
    ///
    /// The product can be produced by a background loader/generator, but the live scene graph is
    /// materialized here on the main actor.
    func makeScene(
        from product: SceneBuildProduct,
        configure: LoadedSceneConfigurator? = nil
    ) throws -> Scene {
        let scene = Scene()
        scene.commitSceneBuildProduct(product)
        try configure?(scene, product.sceneAsset)
        return scene
    }

    func loadScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        configure: LoadedSceneConfigurator? = nil
    ) async throws -> Scene {
        let product = try await loadSceneBuildProduct(at: url, cachePolicy: cachePolicy)
        return try makeScene(from: product, configure: configure)
    }

    @discardableResult
    func loadAndSetScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        configure: LoadedSceneConfigurator? = nil
    ) async throws -> Scene {
        let scene = try await loadScene(at: url, cachePolicy: cachePolicy, configure: configure)
        setScene(scene)
        return scene
    }

    func loadMaterialAsset(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> MaterialAsset {
        let asset = try await loadAsset(at: url, requestedKind: .material, cachePolicy: cachePolicy)
        guard case .material(let material) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .material, actual: asset.kind)
        }
        return material
    }

    func loadTextureReference(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> TextureReference {
        let asset = try await loadAsset(at: url, requestedKind: .texture, cachePolicy: cachePolicy)
        guard case .texture(let reference) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .texture, actual: asset.kind)
        }
        return reference
    }
}
