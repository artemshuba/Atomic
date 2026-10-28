import Foundation

/// A request to load an asset from `url`, optionally asserting its kind and choosing a cache policy.
public struct AssetLoadRequest: Sendable {
    /// Source URL to load.
    public var url: URL
    /// Expected asset kind; the registry throws if the loaded kind differs. `nil` accepts any.
    public var requestedKind: LoadedAsset.Kind?
    /// Cache behavior for this load.
    public var cachePolicy: AssetCachePolicy
    /// Load-time filesystem boundary for dependencies resolved from the host-selected document.
    /// Native scene/material and MaterialX references follow symlinks before checking ancestry and
    /// return canonical paths. Nil inherits a parent load's root; without a parent it is unrestricted.
    /// Nested explicit roots may narrow, never widen, the parent. Cache entries include this policy.
    /// ModelIO rejects contained requests because it cannot guard its opaque dependency reads.
    /// - Important: The host must keep the asset tree stable and reload/clear caches after filesystem
    ///   changes. This is not an OS sandbox or revocation of previously returned assets. Custom loaders
    ///   must enforce their own dependency I/O policy using the effective root passed in the request.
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

/// Narrow services handed to an ``AssetLoader``.
///
/// Loaded assets are value-first engine data. GPU upload belongs to the selected render backend, so
/// loaders receive no renderer or native device. The registry remains available for resolving
/// nested references such as a scene's meshes and materials.
public struct AssetLoadingContext {
    /// Registry coordinating this load.
    public let registry: AssetRegistry

    /// Creates a value-first loading context.
    @MainActor
    public init(registry: AssetRegistry) {
        self.registry = registry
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
/// first loader that can handle it and caches results by standardized source URL, requested kind and
/// canonical effective containment root. A nested cache lookup cannot bypass its parent policy.
@MainActor
public final class AssetRegistry {
    private var loaders: [any AssetLoader] = []
    private var cachedAssets: [AssetCacheKey: LoadedAsset] = [:]
    private var pendingPublications: [AssetCacheKey: UUID] = [:]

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

    /// Clears all cached loaded assets and invalidates pending cache publications.
    /// Existing callers may still receive their values; a late result cannot refill this cache.
    public func clearCache() {
        cachedAssets.removeAll()
        pendingPublications.removeAll()
    }

    /// Returns the first registered loader that can handle `request`.
    public func loader(for request: AssetLoadRequest) -> (any AssetLoader)? {
        loaders.first { $0.canLoad(request) }
    }

    /// Resolves `request` from cache or a matching loader, validating the kind and caching the
    /// result. Throws ``AssetRegistryError`` if no loader matches or the kind is unexpected.
    /// Resolves/inherits containment before cache lookup; loader and path-policy failures propagate.
    /// Cancellation throws without caching, including after a noncooperative loader returns. Among
    /// overlapping uncached/reload requests for one key, only the newest may publish into the cache.
    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        try Task.checkCancellation()
        var effective = request
        effective.referenceContainmentRootURL = try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL)
        return try await SceneAssetReferenceContainment.$rootURL.withValue(effective.referenceContainmentRootURL) {
            try await loadWithEffectivePolicy(effective, context: context)
        }
    }

    private func loadWithEffectivePolicy(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        try Task.checkCancellation()
        let cacheKey = AssetCacheKey(request: request)
        if request.cachePolicy == .useCached, let cachedAsset = cachedAssets[cacheKey] {
            return cachedAsset
        }

        guard let loader = loader(for: request) else {
            throw AssetRegistryError.noLoader(request.url)
        }

        let publication = UUID()
        pendingPublications[cacheKey] = publication
        defer {
            if pendingPublications[cacheKey] == publication { pendingPublications[cacheKey] = nil }
        }
        let asset = try await loader.load(request, context: context)
        try Task.checkCancellation()
        if let expected = request.requestedKind, expected != asset.kind {
            throw AssetRegistryError.loadedUnexpectedKind(expected: expected, actual: asset.kind)
        }
        if pendingPublications[cacheKey] == publication {
            cachedAssets[cacheKey] = asset
        }
        return asset
    }
}

private struct AssetCacheKey: Hashable {
    var url: URL
    var requestedKind: LoadedAsset.Kind?
    var containmentRoot: URL?

    init(request: AssetLoadRequest) {
        self.url = request.url.standardizedFileURL
        self.requestedKind = request.requestedKind
        self.containmentRoot = request.referenceContainmentRootURL
    }
}
