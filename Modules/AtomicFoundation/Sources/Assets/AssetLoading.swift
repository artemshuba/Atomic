import Foundation
import Metal

public struct AssetLoadRequest: Sendable {
    public var url: URL
    public var requestedKind: LoadedAsset.Kind?
    public var cachePolicy: AssetCachePolicy

    public init(
        url: URL,
        requestedKind: LoadedAsset.Kind? = nil,
        cachePolicy: AssetCachePolicy = .useCached
    ) {
        self.url = url
        self.requestedKind = requestedKind
        self.cachePolicy = cachePolicy
    }

    public var fileExtension: String {
        url.pathExtension.lowercased()
    }
}

public enum AssetCachePolicy: Sendable, Equatable {
    case useCached
    case reloadIgnoringCache
}

public enum LoadedAsset {
    public enum Kind: Sendable, Hashable {
        case mesh
        case scene
        case texture
        case material
    }

    case mesh(MeshAsset)
    case scene(SceneAsset)
    case texture(TextureReference)
    case material(MaterialAsset)

    public var kind: Kind {
        switch self {
        case .mesh: return .mesh
        case .scene: return .scene
        case .texture: return .texture
        case .material: return .material
        }
    }
}

public struct AssetLoadingContext {
    public let renderer: any Renderer
    public let registry: AssetRegistry
    public let device: MTLDevice

    @MainActor
    public init(renderer: any Renderer, registry: AssetRegistry) {
        self.renderer = renderer
        self.registry = registry
        self.device = renderer.device
    }
}

@MainActor
public protocol AssetLoader: AnyObject {
    var supportedFileExtensions: Set<String> { get }
    func canLoad(_ request: AssetLoadRequest) -> Bool
    func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset
}

public extension AssetLoader {
    func canLoad(_ request: AssetLoadRequest) -> Bool {
        supportedFileExtensions.contains(request.fileExtension)
    }
}

public enum AssetRegistryError: Error, Equatable {
    case noLoader(URL)
    case loadedUnexpectedKind(expected: LoadedAsset.Kind, actual: LoadedAsset.Kind)
}

@MainActor
public final class AssetRegistry {
    private var loaders: [any AssetLoader] = []
    private var cachedAssets: [AssetCacheKey: LoadedAsset] = [:]

    public init(loaders: [any AssetLoader] = []) {
        self.loaders = loaders
    }

    public func register(_ loader: any AssetLoader) {
        loaders.removeAll { $0 === loader }
        loaders.append(loader)
    }

    public func unregister(_ loader: any AssetLoader) {
        loaders.removeAll { $0 === loader }
    }

    public var cachedAssetCount: Int {
        cachedAssets.count
    }

    public func clearCache() {
        cachedAssets.removeAll()
    }

    public func loader(for request: AssetLoadRequest) -> (any AssetLoader)? {
        loaders.first { $0.canLoad(request) }
    }

    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        let cacheKey = AssetCacheKey(request: request)
        if request.cachePolicy == .useCached, let cachedAsset = cachedAssets[cacheKey] {
            return cachedAsset
        }

        guard let loader = loader(for: request) else {
            throw AssetRegistryError.noLoader(request.url)
        }

        let asset = try await loader.load(request, context: context)
        if let expected = request.requestedKind, expected != asset.kind {
            throw AssetRegistryError.loadedUnexpectedKind(expected: expected, actual: asset.kind)
        }
        cachedAssets[cacheKey] = asset
        return asset
    }
}

private struct AssetCacheKey: Hashable {
    var url: URL
    var requestedKind: LoadedAsset.Kind?

    init(request: AssetLoadRequest) {
        self.url = request.url.standardizedFileURL
        self.requestedKind = request.requestedKind
    }
}
