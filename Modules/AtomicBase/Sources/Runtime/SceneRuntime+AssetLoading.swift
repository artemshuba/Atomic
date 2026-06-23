import Foundation

public typealias LoadedSceneConfigurator = @MainActor (_ scene: Scene, _ asset: SceneAsset) throws -> Void
public typealias SceneBuildProgressHandler = @MainActor (_ progress: SceneBuildProgress) -> Void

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
        cachePolicy: AssetCachePolicy = .useCached,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> SceneBuildProduct {
        progress?(SceneBuildProgress(phase: .queued, message: "Queued scene load"))
        progress?(SceneBuildProgress(phase: .reading, message: url.lastPathComponent))
        let sceneAsset = try await loadSceneAsset(at: url, cachePolicy: cachePolicy)
        let totalUnits = sceneAsset.nodeCountIncludingDescendants
            + sceneAsset.meshes.count
            + sceneAsset.materialReferenceCount
            + sceneAsset.lights.count
            + sceneAsset.cameras.count
        progress?(SceneBuildProgress(
            phase: .readyToCommit,
            completedUnitCount: totalUnits,
            totalUnitCount: totalUnits,
            message: "Scene build product ready"
        ))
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
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> Scene {
        let product = try await loadSceneBuildProduct(at: url, cachePolicy: cachePolicy, progress: progress)
        progress?(SceneBuildProgress(phase: .committing, message: "Committing scene"))
        return try makeScene(from: product, configure: configure)
    }

    @discardableResult
    func loadAndSetScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> Scene {
        let scene = try await loadScene(at: url, cachePolicy: cachePolicy, configure: configure, progress: progress)
        setScene(scene)
        progress?(SceneBuildProgress(phase: .completed, message: "Scene loaded"))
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

private extension SceneAsset {
    var nodeCountIncludingDescendants: Int {
        nodes.reduce(0) { $0 + $1.countIncludingDescendants }
    }

    var materialReferenceCount: Int {
        meshes.reduce(0) { $0 + ($1.material == nil ? 0 : 1) }
            + nodes.reduce(0) { $0 + $1.materialReferenceCountIncludingDescendants }
    }
}

private extension SceneNodeAsset {
    var countIncludingDescendants: Int {
        1 + children.reduce(0) { $0 + $1.countIncludingDescendants }
    }

    var materialReferenceCountIncludingDescendants: Int {
        (material == nil ? 0 : 1)
            + children.reduce(0) { $0 + $1.materialReferenceCountIncludingDescendants }
    }
}
