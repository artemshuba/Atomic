import Foundation

/// A request to load an immutable scene-build product from a URL.
public struct SceneBuildProductLoadRequest: Sendable, Hashable {
    /// URL of the scene/model document to load.
    public var url: URL
    /// Cache behavior for registry-backed loads.
    public var cachePolicy: AssetCachePolicy
    /// Load-time filesystem boundary for dependencies resolved from the document. Nil inherits the
    /// active parent root, otherwise remains unrestricted. Native scene products enforce canonical
    /// symlink-aware paths; ModelIO rejects this policy. The host owns filesystem stability and cache
    /// invalidation. See ``AssetLoadRequest/referenceContainmentRootURL`` for the exact boundary.
    public var referenceContainmentRootURL: URL?

    /// Creates a load request for one URL-backed scene-build product.
    public init(
        url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil
    ) {
        self.url = url
        self.cachePolicy = cachePolicy
        self.referenceContainmentRootURL = referenceContainmentRootURL
    }

    /// The lowercased file extension, used by loaders to decide whether they can handle the request.
    public var fileExtension: String {
        url.pathExtension.lowercased()
    }
}

/// Loads URL-backed scene data directly into a ``SceneBuildProduct`` without touching live scene
/// graph state.
///
/// This is the background-safe counterpart to ``AssetLoader`` for scene construction. Implementations
/// must be thread-safe and must produce value data only. Use the existing main-actor ``AssetLoader``
/// path for legacy registry-backed loading until a format has an explicit value-first loader.
public protocol SceneBuildProductLoader: Sendable {
    /// Lowercased file extensions this loader handles.
    var supportedFileExtensions: Set<String> { get }
    /// Whether this loader can handle `request`. Defaults to an extension match.
    func canLoad(_ request: SceneBuildProductLoadRequest) -> Bool
    /// Loads one immutable scene product, reporting progress through `reporter`.
    func loadSceneBuildProduct(
        _ request: SceneBuildProductLoadRequest,
        reporter: SceneBuildProgressReporter
    ) async throws -> SceneBuildProduct
}

public extension SceneBuildProductLoader {
    /// Default loader match policy: accepts a request when its extension is supported.
    func canLoad(_ request: SceneBuildProductLoadRequest) -> Bool {
        supportedFileExtensions.contains(request.fileExtension)
    }
}

/// Errors thrown by ``SceneBuildProductLoaderRegistry``.
public enum SceneBuildProductLoaderRegistryError: Error, Equatable, Sendable {
    /// No registered loader accepted the requested URL.
    case noLoader(URL)
}

/// Actor-isolated registry for background-safe scene-build product loaders.
///
/// The registry can be used from ``SceneBuildWorker`` operations because it is independent from the
/// main-actor ``AssetRegistry`` and stores only value products. Cache identity includes standardized
/// source URL and canonical effective containment root, inherited before each lookup.
public actor SceneBuildProductLoaderRegistry {
    private var loaders: [any SceneBuildProductLoader]
    private var cachedProducts: [SceneBuildProductCacheKey: SceneBuildProduct] = [:]
    private var pendingPublications: [SceneBuildProductCacheKey: UUID] = [:]

    /// Creates a registry with an optional ordered loader list.
    public init(loaders: [any SceneBuildProductLoader] = []) {
        self.loaders = loaders
    }

    /// Number of loaders currently registered.
    public var loaderCount: Int {
        loaders.count
    }

    /// Number of cached scene-build products currently retained by the registry.
    public var cachedProductCount: Int {
        cachedProducts.count
    }

    /// Appends a loader to the registry's lookup order.
    public func register(_ loader: any SceneBuildProductLoader) {
        loaders.append(loader)
    }

    /// Removes all cached products and invalidates pending cache publications, preserving loaders.
    /// Existing callers may still receive their values; a late result cannot refill this cache.
    public func clearCache() {
        cachedProducts.removeAll()
        pendingPublications.removeAll()
    }

    /// Returns the first registered loader that can handle `request`.
    public func loader(for request: SceneBuildProductLoadRequest) -> (any SceneBuildProductLoader)? {
        loaders.first { $0.canLoad(request) }
    }

    /// Loads one product through the matching loader, returning a cached product only for the same
    /// effective containment policy. Path-policy and loader failures propagate without caching.
    /// Cancellation throws without caching, including after a noncooperative loader returns. Among
    /// overlapping uncached/reload requests for one key, only the newest may publish into the cache.
    public func load(
        _ request: SceneBuildProductLoadRequest,
        reporter: SceneBuildProgressReporter
    ) async throws -> SceneBuildProduct {
        try Task.checkCancellation()
        var effective = request
        effective.referenceContainmentRootURL = try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL)
        return try await SceneAssetReferenceContainment.$rootURL.withValue(effective.referenceContainmentRootURL) {
            try await loadWithEffectivePolicy(effective, reporter: reporter)
        }
    }

    private func loadWithEffectivePolicy(_ request: SceneBuildProductLoadRequest,
                                         reporter: SceneBuildProgressReporter) async throws -> SceneBuildProduct {
        try Task.checkCancellation()
        let cacheKey = SceneBuildProductCacheKey(request: request)
        if request.cachePolicy == .useCached, let cachedProduct = cachedProducts[cacheKey] {
            reporter.report(SceneBuildProgress(
                phase: .readyToCommit,
                message: "Scene build product cache hit"
            ))
            return cachedProduct
        }

        guard let loader = loader(for: request) else {
            throw SceneBuildProductLoaderRegistryError.noLoader(request.url)
        }

        let publication = UUID()
        pendingPublications[cacheKey] = publication
        defer {
            if pendingPublications[cacheKey] == publication { pendingPublications[cacheKey] = nil }
        }
        var product = try await loader.loadSceneBuildProduct(request, reporter: reporter)
        try Task.checkCancellation()
        if product.sourceURL == nil {
            product.sourceURL = request.url
        }
        if pendingPublications[cacheKey] == publication {
            cachedProducts[cacheKey] = product
        }
        return product
    }
}

public extension SceneBuildProductLoaderRegistry {
    /// Creates a registry with the engine-provided background-safe scene loaders.
    static func engineDefaults() -> SceneBuildProductLoaderRegistry {
        SceneBuildProductLoaderRegistry(loaders: [
            AtomicSceneBuildProductLoader(),
            ModelIOSceneBuildProductLoader()
        ])
    }
}

private struct SceneBuildProductCacheKey: Hashable {
    var url: URL
    var containmentRoot: URL?

    init(request: SceneBuildProductLoadRequest) {
        self.url = request.url.standardizedFileURL
        self.containmentRoot = request.referenceContainmentRootURL
    }
}
