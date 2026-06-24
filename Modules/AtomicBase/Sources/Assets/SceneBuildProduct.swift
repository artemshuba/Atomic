import Foundation

/// Coarse-grained phases reported while a scene is decoded, imported, generated, validated, and
/// committed. The phases are intentionally renderer/editor neutral so host apps can present a
/// progress UI without knowing which loader produced the data.
public enum SceneBuildPhase: String, Sendable, Equatable, CaseIterable {
    case queued
    case reading
    case decoding
    case importingAssets
    case generatingGeometry
    case validating
    case readyToCommit
    case committing
    case completed
}

/// Value-type progress emitted by off-main scene builders.
///
/// Use this for UI progress and diagnostics only. The build product itself remains separate so a
/// worker can report many progress updates and then hand one immutable scene payload to the main
/// actor for commit.
public struct SceneBuildProgress: Sendable, Equatable {
    public var phase: SceneBuildPhase
    public var completedUnitCount: Int
    public var totalUnitCount: Int?
    public var message: String?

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

public typealias SceneBuildProgressHandler = @MainActor (_ progress: SceneBuildProgress) -> Void

/// Main-actor materialization policy for a ``SceneBuildProduct``.
///
/// Loading/importing should produce immutable value data off-main first. The final live
/// ``Scene``/``Node`` commit still runs on the main actor, but responsive commits yield between
/// batches so host UI can keep repainting while a large scene is installed.
public struct SceneBuildCommitOptions: Sendable, Equatable {
    /// Number of live objects to materialize before yielding to the main runloop.
    public var batchSize: Int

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
    public var sceneAsset: SceneAsset
    public var sourceURL: URL?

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
    func commitSceneBuildProduct(_ product: SceneBuildProduct, parent: Node? = nil) -> [Node] {
        addSceneAsset(product.sceneAsset, parent: parent)
    }

    /// Materializes a background-built scene product into the live scene graph in batches.
    ///
    /// This is still a `@MainActor` operation because live scene graph objects are main-actor
    /// isolated. The difference from ``commitSceneBuildProduct(_:parent:)`` is that the commit
    /// periodically yields after `options.batchSize` materialized objects and reports `.committing`
    /// progress, so large scene loads do not monopolize the UI runloop until completion.
    @discardableResult
    func commitSceneBuildProduct(
        _ product: SceneBuildProduct,
        parent: Node? = nil,
        options: SceneBuildCommitOptions,
        progress: SceneBuildProgressHandler? = nil
    ) async -> [Node] {
        await addSceneAsset(product.sceneAsset, parent: parent, commitOptions: options, progress: progress)
    }
}
