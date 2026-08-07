import Foundation

/// Reference-containment-aware expansion of `.arecipe` procedural-asset documents.
///
/// A recipe is a scene with parameters and a seed. Slice 1
/// implements the *instance* half: a scene node carrying a `recipe` source expands that document's
/// node tree in place. Parameters, seeds and the seed-resolved node kinds (slot / scatter / choice)
/// arrive in later slices; this file is their home.
///
/// The node grammar is deliberately shared with `.ascene` — recipes decode through the same
/// ``SceneNodeFile`` — so there is exactly one node parser and the two documents cannot drift.

/// Recursion guard for recipe expansion.
///
/// A recipe may reference other recipes, so expansion is a graph walk over files. Without a guard,
/// a document that (directly or transitively) references itself expands forever. The active chain
/// is task-local rather than threaded through the builders because expansion recurses through
/// ``SceneNodeFile/makeNode(path:baseURL:context:proceduralMeshes:proceduralCache:issues:)``,
/// which is shared with ordinary scene loading and must not grow a recipe-specific parameter.
enum AssetRecipeExpansionChain {
    /// Standardized file paths of the recipes currently being expanded, outermost first.
    @TaskLocal static var activePaths: [String] = []

    /// Runs `body` with `url` pushed onto the chain, or returns `nil` when `url` is already being
    /// expanded (a cycle). `@MainActor` because every expansion path is: the builders it wraps
    /// are main-actor isolated, and a nonisolated wrapper would have to send the closure across
    /// isolation for no benefit.
    @MainActor
    static func withRecipe<Result>(
        at url: URL,
        _ body: @MainActor () async throws -> Result
    ) async rethrows -> Result? {
        let path = url.standardizedFileURL.path
        guard !activePaths.contains(path) else { return nil }
        return try await $activePaths.withValue(activePaths + [path]) {
            try await body()
        }
    }

    /// Human-readable description of the chain that would be closed by referencing `path`, for the
    /// issue a detected cycle reports.
    static func cycleDescription(closing path: String) -> String {
        let chain = (activePaths + [path]).joined(separator: " → ")
        return "Recipe reference cycle: \(chain)"
    }
}

/// The `recipe` node source in an `.ascene`/`.arecipe` node: the document to expand in place.
///
/// `seed` and `parameters` are not decoded yet — they belong to the seed/parameter slices. Unknown
/// keys are ignored by `JSONDecoder`, so a document written by a newer editor still loads here with
/// its expansion intact rather than failing.
struct SceneRecipeReferenceFile: Decodable {
    /// Document-relative path of the `.arecipe` to expand.
    let asset: String

    /// Expands the referenced recipe into the placing node's children.
    ///
    /// Never throws: an unreadable, unsupported or cyclic reference records a
    /// ``SceneAssetIssue/Kind/missingRecipeFile`` and expands to nothing, so one bad recipe degrades
    /// a single node instead of blanking the scene — the same contract external mesh references use.
    @MainActor
    func expand(
        path: String,
        ownerName: String?,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector
    ) async -> [SceneNodeAsset] {
        let url: URL
        do {
            url = try SceneAssetReferenceContainment.resolveURL(
                reference: asset,
                baseURL: baseURL,
                path: "\(path).asset"
            )
        } catch {
            record(path: path, ownerName: ownerName, error: String(describing: error), into: issues)
            return []
        }

        // Cheap check first: a self-reference is the common authoring mistake, and reporting it as a
        // cycle is more useful than letting it read a file it is already inside.
        guard AssetRecipeExpansionChain.activePaths.doesNotContain(url) else {
            record(
                path: path,
                ownerName: ownerName,
                error: AssetRecipeExpansionChain.cycleDescription(closing: url.standardizedFileURL.path),
                into: issues
            )
            return []
        }

        // `proceduralCache` cannot cross the escaping closure below, so expansion uses its own cache
        // and merges the entries back: a recipe's built-in primitives still dedupe within the
        // recipe, and the placing scene keeps whatever it had already built.
        var recipeCache = proceduralCache
        var expanded: [SceneNodeAsset] = []
        var failure: String?

        let completed = await AssetRecipeExpansionChain.withRecipe(at: url) { () async -> Bool in
            do {
                let file = try JSONDecoder().decode(AssetRecipeFile.self, from: try Data(contentsOf: url))
                try file.validateVersion(path: path)
                expanded = try await file.makeNodes(
                    path: path,
                    baseURL: url.deletingLastPathComponent(),
                    context: context,
                    proceduralMeshes: proceduralMeshes,
                    proceduralCache: &recipeCache,
                    issues: issues
                )
                return true
            } catch {
                failure = String(describing: error)
                return false
            }
        }

        if completed == nil {
            record(
                path: path,
                ownerName: ownerName,
                error: AssetRecipeExpansionChain.cycleDescription(closing: url.standardizedFileURL.path),
                into: issues
            )
            return []
        }
        if let failure {
            record(path: path, ownerName: ownerName, error: failure, into: issues)
            return []
        }

        proceduralCache = recipeCache
        // Mark the expansion roots so a host re-serializing the scene writes the reference back and
        // keeps whatever the document authored on the placing node, instead of dropping the whole
        // child list (which would silently delete the authored additions).
        return expanded.map { node in
            var node = node
            node.isGeneratedContent = true
            return node
        }
    }

    @MainActor
    private func record(
        path: String,
        ownerName: String?,
        error: String,
        into issues: SceneAssetIssueCollector
    ) {
        issues.record(SceneAssetIssue(
            kind: .missingRecipeFile,
            path: "\(path).asset",
            ownerName: ownerName,
            referencedPath: asset,
            underlyingErrorDescription: error
        ))
    }
}

/// Loads `.arecipe` procedural-asset documents outside of a scene load.
///
/// Scene loading expands a recipe through a node's `recipe` source; this is the entry point for a
/// host that wants the content directly — placing an asset into a live scene, or previewing one.
/// Materialize the returned value tree with ``Scene/addSceneNodes(_:parent:componentBuilders:)``.
public enum AtomicAssetRecipeLoader {
    /// The content of one recipe document.
    public struct Content: Sendable {
        /// The recipe's top-level nodes, ready to materialize.
        public var nodes: [SceneNodeAsset]
        /// Non-fatal problems (unresolvable nested recipes, missing meshes) recorded while expanding.
        public var issues: [SceneAssetIssue]
    }

    /// Loads and expands the recipe at `url`.
    ///
    /// - Parameter referenceContainmentRootURL: When non-nil, every reference the recipe resolves
    ///   (meshes, materials, nested recipes) must stay inside this directory — the same containment
    ///   policy scene loading applies to untrusted documents.
    /// - Throws: ``AtomicSceneAssetLoaderError/unsupportedRecipeVersion(path:version:)`` for a
    ///   document from a newer format, or a decoding/IO error. Problems *inside* a valid recipe are
    ///   reported as issues rather than thrown, matching scene loading.
    /// - Important: Nested recipes are expanded, and a reference cycle is refused (reported as an
    ///   issue) rather than followed.
    @MainActor
    public static func load(
        at url: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry = .builtIn(),
        referenceContainmentRootURL: URL? = nil
    ) async throws -> Content {
        try await SceneAssetReferenceContainment.$rootURL.withValue(referenceContainmentRootURL) {
            let file = try JSONDecoder().decode(AssetRecipeFile.self, from: try Data(contentsOf: url))
            try file.validateVersion(path: url.lastPathComponent)
            let issues = SceneAssetIssueCollector()
            var cache: [ProceduralMeshSource: MeshAsset] = [:]
            let nodes = try await AssetRecipeExpansionChain.withRecipe(at: url) {
                try await file.makeNodes(
                    path: url.lastPathComponent,
                    baseURL: url.deletingLastPathComponent(),
                    context: context,
                    proceduralMeshes: proceduralMeshes,
                    proceduralCache: &cache,
                    issues: issues
                )
            }
            return Content(nodes: nodes ?? [], issues: issues.issues)
        }
    }
}

/// The decoded contents of a `.arecipe` document.
///
/// Its `nodes` use the `.ascene` node grammar verbatim; the recipe adds only its own version. The
/// parameter block is not part of it yet.
struct AssetRecipeFile: Decodable {
    static let currentVersion = 1

    var version: Int?
    var name: String?
    var nodes: [SceneNodeFile]

    private enum CodingKeys: String, CodingKey {
        case version, name, nodes
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decodeIfPresent(Int.self, forKey: .version)
        name = try container.decodeIfPresent(String.self, forKey: .name)
        nodes = try container.decodeIfPresent([SceneNodeFile].self, forKey: .nodes) ?? []
    }

    /// Rejects documents from a newer format than this build understands, rather than silently
    /// expanding a partially-understood recipe.
    func validateVersion(path: String) throws {
        let version = version ?? Self.currentVersion
        guard version <= Self.currentVersion else {
            throw AtomicSceneAssetLoaderError.unsupportedRecipeVersion(path: path, version: version)
        }
    }

    @MainActor
    func makeNodes(
        path: String,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector
    ) async throws -> [SceneNodeAsset] {
        var result: [SceneNodeAsset] = []
        result.reserveCapacity(nodes.count)
        for (index, node) in nodes.enumerated() {
            result.append(try await node.makeNode(
                path: "\(path).nodes[\(index)]",
                baseURL: baseURL,
                context: context,
                proceduralMeshes: proceduralMeshes,
                proceduralCache: &proceduralCache,
                issues: issues
            ))
        }
        return result
    }
}

private extension [String] {
    /// Whether `url` is absent from this chain of standardized recipe paths.
    func doesNotContain(_ url: URL) -> Bool {
        !contains(url.standardizedFileURL.path)
    }
}
