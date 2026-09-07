import Foundation

/// Reference-containment-aware expansion of `.arecipe` procedural-asset documents.
///
/// A recipe is a scene with parameters and a seed. Implemented
/// here: a scene node carrying a `recipe` source expands that document's node tree in place, with
/// the recipe's declared parameters resolved against the placement's overrides. The seed and the
/// seed-resolved node kinds (slot / scatter / choice) arrive in a later slice; this file is their
/// home.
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
/// Unknown keys are ignored by `JSONDecoder`, so a document written by a newer editor still loads
/// here with its expansion intact rather than failing.
struct SceneRecipeReferenceFile: Decodable, Sendable {
    /// Document-relative path of the `.arecipe` to expand.
    let asset: String
    /// Parameter overrides for this placement; declared defaults fill the rest.
    let parameters: [String: Float]
    /// This placement's seed: the one number that makes two placements of the same asset differ.
    let seed: Int

    private enum CodingKeys: String, CodingKey {
        case asset, parameters, seed
    }

    // Written out rather than synthesized: a synthesized `Decodable` ignores property defaults, so
    // `parameters` would become a required key and every existing placement would fail to decode.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        asset = try container.decode(String.self, forKey: .asset)
        parameters = try container.decodeIfPresent([String: Float].self, forKey: .parameters) ?? [:]
        seed = try container.decodeIfPresent(Int.self, forKey: .seed) ?? 0
    }

    /// Expands the referenced recipe into the placing node's children.
    ///
    /// An unreadable, unsupported or cyclic reference records a
    /// ``SceneAssetIssue/Kind/missingRecipeFile`` and expands to nothing, so one bad recipe degrades
    /// a single node instead of blanking the scene — the same contract external mesh references use.
    /// Cancellation propagates without becoming a missing-recipe issue.
    @MainActor
    func expand(
        path: String,
        ownerName: String?,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector
    ) async throws -> [SceneNodeAsset] {
        try Task.checkCancellation()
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

        let completed = try await AssetRecipeExpansionChain.withRecipe(at: url) { () async throws -> Bool in
            do {
                // A `.aasset` package resolves to its payload; a bare `.arecipe` is returned as-is.
                let documentURL = try AtomicAssetPackage.payloadURL(for: .recipe, at: url)
                let file = try await NativeAssetPreparation.shared.run {
                    try NativeSceneJSON.decode(AssetRecipeFile.self, from: Data(contentsOf: documentURL))
                }
                try file.validateVersion(path: path)
                expanded = try await file.makeNodes(
                    path: path,
                    seed: RecipeSeedContext(rootSeed: seed),
                    // References inside the payload resolve against the payload's own directory:
                    // the package root for a package (recipe.ascene sits there, alongside Meshes/), and
                    // the containing folder for a bare recipe. One expression covers both.
                    baseURL: documentURL.deletingLastPathComponent(),
                    context: context,
                    proceduralMeshes: proceduralMeshes,
                    proceduralCache: &recipeCache,
                    issues: issues,
                    bindings: file.bindings(overrides: parameters)
                )
                return true
            } catch is CancellationError {
                throw CancellationError()
            } catch let error as NativeSceneDecodingError {
                throw error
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

public extension ProceduralMeshSource {
    /// The recipe parameter driving a top-level payload field, or `nil` when the field holds a plain
    /// value.
    ///
    /// A host needs this to *show* a bound field honestly: the number it would otherwise display is
    /// the placement's resolved value, not something this node owns, and offering it as an editable
    /// number invites an edit that the next expansion silently overwrites.
    func boundParameter(forField key: String) -> String? {
        guard case .object(let payload) = parameters,
              case .object(let entries)? = payload[key],
              case .string(let parameter)? = entries["param"] else {
            return nil
        }
        return parameter
    }
}

extension ProceduralMeshSource {
    /// This source with every parameter reference in its payload resolved.
    /// Unchanged — and allocation-free — outside a recipe.
    ///
    /// Resolving before the generator runs also keeps this type sound as the mesh cache key: two
    /// placements with different dial values resolve to different sources, so they build their own
    /// meshes instead of sharing the first one.
    func resolvingRecipeReferences(bindings: RecipeParameterBindings) -> ProceduralMeshSource {
        guard !bindings.isEmpty else { return self }
        return ProceduralMeshSource(
            type: type,
            parameters: parameters.resolvingRecipeReferences(bindings: bindings)
        )
    }
}

extension JSONValue {
    /// Replaces every parameter reference in this tree with its resolved number.
    ///
    /// A generator's parameters are free-form JSON that only the generator understands, so the
    /// reference form has to be resolved *before* the payload reaches it — a generator must keep
    /// seeing plain numbers and needs no awareness of recipes at all. Resolving here also keeps
    /// `ProceduralMeshSource` correct as a mesh cache key: two placements with different dial values
    /// produce different resolved sources, so they do not share one cached mesh.
    ///
    /// An object counts as a reference only when it has a string `param` **and** every other key is
    /// one of `scale`/`offset`/`default`. That keeps a generator free to use `param` as an ordinary
    /// field name alongside its own keys.
    func resolvingRecipeReferences(bindings: RecipeParameterBindings) -> JSONValue {
        switch self {
        case .object(let entries):
            if let resolved = Self.reference(in: entries)?.resolve(bindings: bindings) {
                return .number(Double(resolved))
            }
            return .object(entries.mapValues { $0.resolvingRecipeReferences(bindings: bindings) })
        case .array(let values):
            return .array(values.map { $0.resolvingRecipeReferences(bindings: bindings) })
        case .string, .number, .bool, .null:
            return self
        }
    }

    private static let referenceKeys: Set<String> = ["param", "scale", "offset", "default"]

    private static func reference(in entries: [String: JSONValue]) -> RecipeValueComponent? {
        guard case .string(let parameter)? = entries["param"],
              entries.keys.allSatisfy({ referenceKeys.contains($0) }) else {
            return nil
        }
        func number(_ key: String, default fallback: Float) -> Float {
            guard case .number(let value)? = entries[key] else { return fallback }
            return Float(value)
        }
        return .reference(
            parameter: parameter,
            scale: number("scale", default: 1),
            offset: number("offset", default: 0),
            fallback: number("default", default: 0)
        )
    }
}

/// One dial a procedural asset exposes: what a placement may override, and what a generated panel
/// shows.
///
/// Deliberately the same named/ranged/grouped shape as the renderer's `RenderSettingMetadata`, so a
/// host renders recipe dials and shader-material dials with one control surface rather than two.
public struct AssetRecipeParameter: Decodable, Equatable, Sendable {
    /// Stable key that value references and placement overrides address.
    public var key: String
    /// Human-readable label; falls back to ``key``.
    public var title: String
    /// Value used when a placement does not override it.
    public var defaultValue: Float
    /// Inclusive lower bound, if the author declared one.
    public var minimum: Float?
    /// Inclusive upper bound, if the author declared one.
    public var maximum: Float?
    /// Optional grouping for the generated panel.
    public var group: String?
    /// Optional one-line explanation.
    public var help: String?

    private enum CodingKeys: String, CodingKey {
        case key, title, group, help
        case defaultValue = "default"
        case minimum = "min"
        case maximum = "max"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        key = try container.decode(String.self, forKey: .key)
        title = try container.decodeIfPresent(String.self, forKey: .title) ?? key
        defaultValue = try container.decodeIfPresent(Float.self, forKey: .defaultValue) ?? 0
        minimum = try container.decodeIfPresent(Float.self, forKey: .minimum)
        maximum = try container.decodeIfPresent(Float.self, forKey: .maximum)
        group = try container.decodeIfPresent(String.self, forKey: .group)
        help = try container.decodeIfPresent(String.self, forKey: .help)
    }

    /// Creates a parameter declaration.
    public init(
        key: String,
        title: String? = nil,
        defaultValue: Float,
        minimum: Float? = nil,
        maximum: Float? = nil,
        group: String? = nil,
        help: String? = nil
    ) {
        self.key = key
        self.title = title ?? key
        self.defaultValue = defaultValue
        self.minimum = minimum
        self.maximum = maximum
        self.group = group
        self.help = help
    }

    /// Clamps `value` into the declared range. A range declared backwards is ignored rather than
    /// trapping — a malformed document should not crash a load.
    public func clamped(_ value: Float) -> Float {
        guard let minimum, let maximum, minimum <= maximum else {
            if let minimum { return max(minimum, value) }
            if let maximum { return min(maximum, value) }
            return value
        }
        return min(max(value, minimum), maximum)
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
        /// The dials this asset exposes, for a generated tuning panel.
        public var parameters: [AssetRecipeParameter]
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
    ///   issue) rather than followed. I/O and decoding share the serial native preparation queue;
    ///   traversal yields cooperatively. Cancellation throws without returning partial content.
    ///   A nil root inherits the parent policy; an explicit root may only narrow it.
    ///   ``NativeSceneDecodingLimits`` applies across nested recipes: depth-limit errors abort the
    ///   whole load rather than becoming missing-reference issues or returning truncated content.
    @MainActor
    public static func load(
        at url: URL,
        context: AssetLoadingContext,
        parameters: [String: Float] = [:],
        seed: Int = 0,
        proceduralMeshes: ProceduralMeshGeneratorRegistry = .builtIn(),
        referenceContainmentRootURL: URL? = nil
    ) async throws -> Content {
        try Task.checkCancellation()
        return try await SceneAssetReferenceContainment.$rootURL.withValue(
            try SceneAssetReferenceContainment.effectiveRoot(referenceContainmentRootURL)
        ) {
            let documentURL = try AtomicAssetPackage.payloadURL(for: .recipe, at: url)
            let file = try await NativeAssetPreparation.shared.run {
                try NativeSceneJSON.decode(AssetRecipeFile.self, from: Data(contentsOf: documentURL))
            }
            try file.validateVersion(path: url.lastPathComponent)
            let issues = SceneAssetIssueCollector()
            var cache: [ProceduralMeshSource: MeshAsset] = [:]
            let nodes = try await AssetRecipeExpansionChain.withRecipe(at: url) {
                try await file.makeNodes(
                    path: url.lastPathComponent,
                    seed: RecipeSeedContext(rootSeed: seed),
                    baseURL: documentURL.deletingLastPathComponent(),
                    context: context,
                    proceduralMeshes: proceduralMeshes,
                    proceduralCache: &cache,
                    issues: issues,
                    bindings: file.bindings(overrides: parameters)
                )
            }
            return Content(nodes: nodes ?? [], parameters: file.parameters, issues: issues.issues)
        }
    }
}

/// The decoded contents of a `.arecipe` document.
///
/// Its `nodes` use the `.ascene` node grammar verbatim; the recipe adds only its own version. The
/// parameter block is not part of it yet.
struct AssetRecipeFile: Decodable, Sendable {
    static let currentVersion = 1

    var version: Int?
    var name: String?
    var parameters: [AssetRecipeParameter]
    var nodes: [SceneNodeFile]

    private enum CodingKeys: String, CodingKey {
        case version, name, parameters, nodes
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decodeIfPresent(Int.self, forKey: .version)
        name = try container.decodeIfPresent(String.self, forKey: .name)
        parameters = try container.decodeIfPresent([AssetRecipeParameter].self, forKey: .parameters) ?? []
        nodes = try container.decodeIfPresent([SceneNodeFile].self, forKey: .nodes) ?? []
    }

    /// Declared defaults, overridden by whatever the placement supplied and clamped to each
    /// parameter's declared range.
    ///
    /// Clamping rather than rejecting: an out-of-range override is a tuning mistake, and silently
    /// producing geometry from a value the author declared impossible is worse than pinning it to
    /// the edge the author allowed. Overrides naming a parameter the recipe does not declare are
    /// ignored — a recipe's parameter list is its contract.
    func bindings(overrides: [String: Float]) -> RecipeParameterBindings {
        var values: [String: Float] = [:]
        for parameter in parameters {
            let requested = overrides[parameter.key] ?? parameter.defaultValue
            values[parameter.key] = parameter.clamped(requested)
        }
        return RecipeParameterBindings(values: values)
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
        seed: RecipeSeedContext = RecipeSeedContext(rootSeed: 0),
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector,
        bindings: RecipeParameterBindings = .empty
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
                issues: issues,
                bindings: bindings,
                seed: seed.child(node.seedComponent(index: index))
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
