import Foundation

public typealias EngineLoadedSceneConfigurator = @MainActor (_ scene: Scene, _ asset: SceneAsset) throws -> Void

public extension EngineRuntime {
    func loadAsset(_ request: AssetLoadRequest) async throws -> EngineAsset {
        let loadingContext = AssetLoadingContext(renderer: renderer, registry: resources)
        return try await resources.load(request, context: loadingContext)
    }

    func loadAsset(
        at url: URL,
        requestedKind: EngineAsset.Kind? = nil,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> EngineAsset {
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
        configure: EngineLoadedSceneConfigurator? = nil
    ) async throws -> Scene {
        let sceneAsset = try await loadSceneAsset(at: url, cachePolicy: cachePolicy)
        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        try configure?(scene, sceneAsset)
        return scene
    }

    @discardableResult
    func loadAndSetScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        configure: EngineLoadedSceneConfigurator? = nil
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
