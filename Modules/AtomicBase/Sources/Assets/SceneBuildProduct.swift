import Foundation

/// Coarse-grained phases reported while a scene is decoded, imported, generated, validated, and
/// committed. The phases are intentionally renderer/editor neutral so host apps can present a
/// progress UI without knowing which loader produced the data.
public enum SceneBuildPhase: String, Sendable, Equatable, CaseIterable {
    /// Build has been scheduled but work has not started.
    case queued
    /// Source bytes or file metadata are being read.
    case reading
    /// Source data is being decoded into intermediate values.
    case decoding
    /// External model/material/texture assets are being imported.
    case importingAssets
    /// Procedural or derived geometry is being generated.
    case generatingGeometry
    /// The value product is being validated before commit.
    case validating
    /// The immutable product is ready for live scene graph materialization.
    case readyToCommit
    /// The product is being committed to live main-actor scene graph objects.
    case committing
    /// Build and commit work completed.
    case completed
}

/// Value-type progress emitted by off-main scene builders.
///
/// Use this for UI progress and diagnostics only. The build product itself remains separate so a
/// worker can report many progress updates and then hand one immutable scene payload to the main
/// actor for commit.
public struct SceneBuildProgress: Sendable, Equatable {
    /// The coarse operation phase currently being performed.
    public var phase: SceneBuildPhase
    /// Number of completed work units in the current phase.
    public var completedUnitCount: Int
    /// Total work units for determinate progress, or `nil` for indeterminate progress.
    public var totalUnitCount: Int?
    /// Optional human-readable status text suitable for progress UI.
    public var message: String?

    /// Creates one progress update, clamping negative unit counts to zero.
    public init(
        phase: SceneBuildPhase,
        completedUnitCount: Int = 0,
        totalUnitCount: Int? = nil,
        message: String? = nil
    ) {
        self.phase = phase
        self.completedUnitCount = max(0, completedUnitCount)
        self.totalUnitCount = totalUnitCount.map { max(0, $0) }
        self.message = message
    }

    /// Fraction in `0...1` when a total is known; otherwise `nil` for indeterminate progress.
    public var fractionCompleted: Double? {
        guard let totalUnitCount, totalUnitCount > 0 else { return nil }
        return min(1, Double(completedUnitCount) / Double(totalUnitCount))
    }
}

/// Main-actor callback used while committing a background-built scene product.
public typealias SceneBuildProgressHandler = @MainActor (_ progress: SceneBuildProgress) -> Void

/// Main-actor materialization policy for a ``SceneBuildProduct``.
///
/// Loading/importing should produce immutable value data off-main first. The final live
/// ``Scene``/``Node`` commit still runs on the main actor, but responsive commits yield between
/// batches so host UI can keep repainting while a large scene is installed.
public struct SceneBuildCommitOptions: Sendable, Equatable {
    /// Maximum live objects per batch. Responsive assembly also yields after approximately 4 ms,
    /// checked between objects. `Int.max` disables both count- and time-based intermediate yields.
    public var batchSize: Int

    /// Creates commit options, clamping `batchSize` to at least one object per batch.
    public init(batchSize: Int = 64) {
        self.batchSize = max(1, batchSize)
    }

    /// One synchronous commit. Useful for tests and tiny generated scenes.
    public static let immediate = SceneBuildCommitOptions(batchSize: Int.max)

    /// Default UI-friendly commit policy for editor/runtime scene loads.
    public static let responsive = SceneBuildCommitOptions()
}

/// Immutable value product produced off the main actor before becoming live ``Scene``/``Node``
/// state.
///
/// Background loaders and generators should produce `SceneBuildProduct` (or a future richer
/// descriptor with the same value-boundary semantics), then commit it on the main actor. Do not pass
/// live ``Scene``, ``Node``, ``Component``, or ``Material`` instances across actor/thread
/// boundaries.
public struct SceneBuildProduct: Sendable {
    /// Immutable scene data ready to be materialized into live scene graph objects.
    public var sceneAsset: SceneAsset
    /// URL the product was loaded from, when it came from a URL-backed loader.
    public var sourceURL: URL?

    /// Creates a value product from a scene asset and optional source URL.
    public init(sceneAsset: SceneAsset, sourceURL: URL? = nil) {
        self.sceneAsset = sceneAsset
        self.sourceURL = sourceURL
    }

    /// Non-fatal issues reported by the underlying scene asset.
    public var issues: [SceneAssetIssue] {
        sceneAsset.issues
    }
}

public extension Scene {
    /// Materializes a background-built scene product into the live main-actor scene graph.
    ///
    /// This is the only phase that should create or mutate live ``Node``/``Component`` objects.
    @discardableResult
    func commitSceneBuildProduct(
        _ product: SceneBuildProduct,
        parent: Node? = nil,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        deduplicateInlineMaterials: Bool = false
    ) -> [Node] {
        addSceneAsset(
            product.sceneAsset,
            parent: parent,
            componentBuilders: componentBuilders,
            deduplicateInlineMaterials: deduplicateInlineMaterials
        )
    }

    /// Materializes a background-built scene product into the live scene graph in batches.
    ///
    /// This is still a `@MainActor` operation because live scene graph objects are main-actor
    /// isolated. The difference from ``commitSceneBuildProduct(_:parent:)`` is that the commit
    /// periodically yields after `options.batchSize` materialized objects and reports `.committing`
    /// progress. Responsive batches also yield after approximately 4 ms, checked between objects;
    /// one expensive object can exceed that target. `.immediate` disables intermediate yielding.
    /// This in-place API completes assembly even if its task is cancelled. For cancellation with
    /// private partial-scene disposal, use ``SceneRuntime/makeScene(from:commitOptions:configure:progress:)``.
    @discardableResult
    func commitSceneBuildProduct(
        _ product: SceneBuildProduct,
        parent: Node? = nil,
        options: SceneBuildCommitOptions,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        deduplicateInlineMaterials: Bool = false,
        progress: SceneBuildProgressHandler? = nil
    ) async -> [Node] {
        await addSceneAsset(
            product.sceneAsset,
            parent: parent,
            commitOptions: options,
            componentBuilders: componentBuilders,
            deduplicateInlineMaterials: deduplicateInlineMaterials,
            progress: progress
        )
    }
}
