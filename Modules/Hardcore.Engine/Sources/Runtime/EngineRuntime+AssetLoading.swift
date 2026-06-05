import Foundation

public extension EngineRuntime {
    func loadAsset(_ request: AssetLoadRequest) async throws -> EngineAsset {
        let loadingContext = AssetLoadingContext(renderer: renderer, registry: resources)
        return try await resources.load(request, context: loadingContext)
    }

    func loadAsset(at url: URL, requestedKind: EngineAsset.Kind? = nil) async throws -> EngineAsset {
        try await loadAsset(AssetLoadRequest(url: url, requestedKind: requestedKind))
    }

    func loadMeshAsset(at url: URL) async throws -> MeshAsset {
        let asset = try await loadAsset(at: url, requestedKind: .mesh)
        guard case .mesh(let mesh) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .mesh, actual: asset.kind)
        }
        return mesh
    }

    func loadSceneAsset(at url: URL) async throws -> SceneAsset {
        let asset = try await loadAsset(at: url, requestedKind: .scene)
        guard case .scene(let scene) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .scene, actual: asset.kind)
        }
        return scene
    }

    func loadMaterialAsset(at url: URL) async throws -> MaterialAsset {
        let asset = try await loadAsset(at: url, requestedKind: .material)
        guard case .material(let material) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .material, actual: asset.kind)
        }
        return material
    }

    func loadTextureReference(at url: URL) async throws -> TextureReference {
        let asset = try await loadAsset(at: url, requestedKind: .texture)
        guard case .texture(let reference) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .texture, actual: asset.kind)
        }
        return reference
    }
}
