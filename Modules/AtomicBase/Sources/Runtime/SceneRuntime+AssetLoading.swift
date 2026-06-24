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

    func loadScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        configure: LoadedSceneConfigurator? = nil
    ) async throws -> Scene {
        let sceneAsset = try await loadSceneAsset(at: url, cachePolicy: cachePolicy)
        let scene = Scene()
        // Build incrementally with cooperative yields so a large scene doesn't freeze the main thread
        // (Node/Scene are @MainActor, so the build stays on the main actor; yielding keeps the UI/
        // loading spinner responsive). The asset decode above already ran off the main actor.
        await scene.addSceneAssetYielding(sceneAsset)
        try configure?(scene, sceneAsset)
        return scene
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
