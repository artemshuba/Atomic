import Foundation
import Metal

/// A request to load an asset from `url`, optionally asserting its kind and choosing a cache policy.
public struct AssetLoadRequest: Sendable {
    /// Source URL to load.
    public var url: URL
    /// Expected asset kind; the registry throws if the loaded kind differs. `nil` accepts any.
    public var requestedKind: LoadedAsset.Kind?
    /// Cache behavior for this load.
    public var cachePolicy: AssetCachePolicy
    /// Optional security boundary for references resolved *from* the loaded document. When set,
    /// loaders that resolve relative references (currently the `.ascene`/`.hscene` scene loaders)
    /// reject any mesh/material/texture/cubemap reference that resolves outside this directory,
    /// so an untrusted document cannot reach arbitrary filesystem paths. `nil` preserves
    /// unrestricted resolution.
    public var referenceContainmentRootURL: URL?

    /// Creates an asset load request.
    public init(
        url: URL,
        requestedKind: LoadedAsset.Kind? = nil,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil
    ) {
        self.url = url
        self.requestedKind = requestedKind
        self.cachePolicy = cachePolicy
        self.referenceContainmentRootURL = referenceContainmentRootURL
    }

    /// The lowercased file extension, used by loaders to decide if they can handle the request.
    public var fileExtension: String {
        url.pathExtension.lowercased()
    }
}

/// Whether a load may return a cached asset or must re-read from disk.
public enum AssetCachePolicy: Sendable, Equatable {
    /// Return a cached asset if present (the default).
    case useCached
    /// Bypass and refresh the cache (use after the source file changed on disk).
    case reloadIgnoringCache
}

/// A loaded asset of one of the supported kinds.
public enum LoadedAsset {
    /// The category of a loaded (or requested) asset.
    public enum Kind: Sendable, Hashable {
        case mesh
        case scene
        case texture
        case material
    }

    /// Loaded mesh asset.
    case mesh(MeshAsset)
    /// Loaded scene asset.
    case scene(SceneAsset)
    /// Loaded texture reference.
    case texture(TextureReference)
    /// Loaded material asset.
    case material(MaterialAsset)

    /// Kind of this loaded asset.
    public var kind: Kind {
        switch self {
        case .mesh: return .mesh
        case .scene: return .scene
        case .texture: return .texture
        case .material: return .material
        }
    }
}

/// Services handed to an ``AssetLoader``: the renderer (and its device) plus the registry, so a
/// loader can resolve nested references (e.g. a scene loading its meshes and materials).
public struct AssetLoadingContext {
    /// Renderer requesting the load.
    public let renderer: any Renderer
    /// Registry coordinating this load.
    public let registry: AssetRegistry
    /// Metal device exposed by the renderer for texture/mesh resource creation.
    public let device: MTLDevice

    /// Creates an asset loading context for a renderer and registry.
    @MainActor
    public init(renderer: any Renderer, registry: AssetRegistry) {
        self.renderer = renderer
        self.registry = registry
        self.device = renderer.device
    }
}

/// Loads one or more file formats into a ``LoadedAsset``. Register implementations with an
/// ``AssetRegistry``.
@MainActor
public protocol AssetLoader: AnyObject {
    /// Lowercased file extensions this loader handles.
    var supportedFileExtensions: Set<String> { get }
    /// Whether this loader can handle `request`. Defaults to an extension match.
    func canLoad(_ request: AssetLoadRequest) -> Bool
    /// Loads and returns the asset.
    func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset
}

public extension AssetLoader {
    func canLoad(_ request: AssetLoadRequest) -> Bool {
        supportedFileExtensions.contains(request.fileExtension)
    }
}

/// Errors produced by ``AssetRegistry``.
public enum AssetRegistryError: Error, Equatable {
    case noLoader(URL)
    case loadedUnexpectedKind(expected: LoadedAsset.Kind, actual: LoadedAsset.Kind)
}

/// A registry of ``AssetLoader``s with an in-memory cache. Routes each ``AssetLoadRequest`` to the
/// first loader that can handle it and caches results keyed by URL + requested kind.
@MainActor
public final class AssetRegistry {
    private var loaders: [any AssetLoader] = []
    private var cachedAssets: [AssetCacheKey: LoadedAsset] = [:]

    /// Creates a registry with optional initial loaders.
    public init(loaders: [any AssetLoader] = []) {
        self.loaders = loaders
    }

    /// Registers a loader, replacing an identical loader instance if already present.
    public func register(_ loader: any AssetLoader) {
        loaders.removeAll { $0 === loader }
        loaders.append(loader)
    }

    /// Unregisters a loader instance.
    public func unregister(_ loader: any AssetLoader) {
        loaders.removeAll { $0 === loader }
    }

    /// Number of cached loaded assets.
    public var cachedAssetCount: Int {
        cachedAssets.count
    }

    /// Clears all cached loaded assets.
    public func clearCache() {
        cachedAssets.removeAll()
    }

    /// Returns the first registered loader that can handle `request`.
    public func loader(for request: AssetLoadRequest) -> (any AssetLoader)? {
        loaders.first { $0.canLoad(request) }
    }

    /// Resolves `request` from cache or a matching loader, validating the kind and caching the
    /// result. Throws ``AssetRegistryError`` if no loader matches or the kind is unexpected.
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
