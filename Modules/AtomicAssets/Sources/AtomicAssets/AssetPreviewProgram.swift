import Foundation

/// A numeric authoring control. Defaults/ranges are validated before the generator is called.
public struct AssetParameter: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let defaultValue: Float
    public let minimum: Float
    public let maximum: Float
    public let step: Float
    public init(_ id: String, title: String, default value: Float, range: ClosedRange<Float>, step: Float = 0.01) {
        self.id = id; self.title = title; defaultValue = value
        minimum = range.lowerBound; maximum = range.upperBound; self.step = step
    }
}

/// Concrete, source-compatible recipe output. Swift logic and parameter declarations stay in the
/// asset package; this value represents one evaluated instance, not the entire procedural family.
public struct AssetRecipe: Codable, Sendable, Equatable {
    public var version: Int = 1
    public var nodes: [AssetNode]
    public init<A: Asset>(_ asset: A) { nodes = asset.assetNodes() }
    /// Reports deferred layout errors before a consumer can publish the generated tree.
    public func validate() throws {
        func visit(_ node: AssetNode) throws {
            if let error = node.authoringError { throw AssetPreviewError.invalid(error) }
            for child in node.children ?? [] { try visit(child) }
        }
        for node in nodes { try visit(node) }
    }

    public func encoded() throws -> Data {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        return try encoder.encode(self)
    }
}

/// A reusable entry point used by both the game and the preview executable.
public struct AssetDefinition {
    public let id: String
    public let title: String
    public let parameters: [AssetParameter]
    private let generate: ([String: Float], Int) throws -> AssetRecipe
    public init<A: Asset>(_ id: String, title: String, parameters: [AssetParameter] = [],
                          @AssetBuilder content: @escaping ([String: Float], Int) -> A) {
        self.id = id; self.title = title; self.parameters = parameters
        generate = { values, seed in AssetRecipe(content(values, seed)) }
    }

    /// Exposes editable properties of a value-type asset. Defaults come from `asset`; key paths
    /// apply validated controls to a fresh copy on each evaluation. The seed is an optional Int
    /// property. Use a struct: reference-type assets would share their mutable state across runs.
    public init<A: Asset>(_ id: String, title: String, asset: A,
                          seed: WritableKeyPath<A, Int>? = nil, controls: [AssetControl<A>] = []) {
        self.init(id, title: title, asset: asset, seed: seed, controls: controls) { $0 }
    }

    /// Binds controls before composing the final output, for example `{ $0.grounded() }`.
    public init<A: Asset, Output: Asset>(_ id: String, title: String, asset: A,
                          seed: WritableKeyPath<A, Int>? = nil, controls: [AssetControl<A>] = [],
                          @AssetBuilder content: @escaping (A) -> Output) {
        self.id = id; self.title = title
        parameters = controls.map { $0.parameter(asset) }
        generate = { values, seedValue in
            var instance = asset
            for control in controls {
                let parameter = control.parameter(asset)
                guard let value = values[parameter.id] else {
                    throw AssetPreviewError.invalid("Missing control: \(parameter.id)")
                }
                try control.apply(&instance, value)
            }
            if let seed { instance[keyPath: seed] = seedValue }
            return AssetRecipe(content(instance))
        }
    }

    /// Evaluates a fresh concrete recipe. Unknown/non-finite overrides fail; declared ranges clamp.
    /// Call off the UI thread for expensive author-authored bodies. No renderer is required.
    public func recipe(parameters overrides: [String: Float] = [:], seed: Int = 0) throws -> AssetRecipe {
        guard Set(parameters.map(\.id)).count == parameters.count else {
            throw AssetPreviewError.invalid("Duplicate parameter IDs")
        }
        let declared = Set(parameters.map(\.id))
        guard overrides.keys.allSatisfy({ declared.contains($0) }), overrides.values.allSatisfy(\.isFinite) else {
            throw AssetPreviewError.invalid("Unknown or non-finite parameter")
        }
        var values: [String: Float] = [:]
        for p in parameters {
            guard p.minimum.isFinite, p.maximum.isFinite, p.defaultValue.isFinite, p.step.isFinite,
                  p.minimum < p.maximum, p.defaultValue >= p.minimum, p.defaultValue <= p.maximum,
                  p.step > 0, !p.id.isEmpty else {
                throw AssetPreviewError.invalid("Invalid parameter: \(p.id)")
            }
            values[p.id] = min(p.maximum, max(p.minimum, overrides[p.id] ?? p.defaultValue))
        }
        let recipe = try generate(values, seed)
        try recipe.validate()
        return recipe
    }
}

/// Versioned input to an explicitly launched asset preview executable.
public struct AssetPreviewRequest: Codable, Sendable {
    public var version: Int = 1
    public var asset: String
    public var parameters: [String: Float]
    public var seed: Int
    public init(asset: String, parameters: [String: Float] = [:], seed: Int = 0) {
        self.asset = asset; self.parameters = parameters; self.seed = seed
    }
}

/// Metadata an editor displays for each exported asset.
public struct AssetCatalogEntry: Codable, Sendable {
    public let id: String
    public let title: String
    public let parameters: [AssetParameter]
}

/// Output contains the exact request to let consumers reject mismatched results.
public struct AssetPreviewResponse: Codable, Sendable {
    public var version: Int = 1
    public let request: AssetPreviewRequest
    public let catalog: [AssetCatalogEntry]
    public let recipe: AssetRecipe
}

public enum AssetPreviewError: Error, CustomStringConvertible {
    case invalid(String)
    public var description: String { switch self { case .invalid(let message): return message } }
}

/// File-based entry point for a standalone SwiftPM executable. Ordinary print output stays on stdout;
/// the result is written atomically to the explicitly supplied output path only after success.
public enum AssetPreviewProgram {
    /// Preview requests may carry controls removed by a source edit. Ignore those stale controls
    /// while echoing the original request; direct `AssetDefinition.recipe` calls remain strict.
    public static func response(assets: [AssetDefinition], request: AssetPreviewRequest) throws -> AssetPreviewResponse {
        guard request.version == 1, !assets.isEmpty, Set(assets.map(\.id)).count == assets.count,
              let asset = assets.first(where: { $0.id == request.asset }) else {
            throw AssetPreviewError.invalid("Unsupported request or unknown asset: \(request.asset)")
        }
        let declared = Set(asset.parameters.map(\.id))
        let parameters = request.parameters.filter { declared.contains($0.key) }
        return AssetPreviewResponse(request: request, catalog: assets.map {
            AssetCatalogEntry(id: $0.id, title: $0.title, parameters: $0.parameters)
        }, recipe: try asset.recipe(parameters: parameters, seed: request.seed))
    }

    /// Accepts exactly `--request <json> --output <json>`. Errors propagate to the executable's main.
    public static func run(assets: [AssetDefinition], arguments: [String] = Array(CommandLine.arguments.dropFirst())) throws {
        guard arguments.count == 4, arguments[0] == "--request", arguments[2] == "--output" else {
            throw AssetPreviewError.invalid("Usage: AssetPreview --request input.json --output output.json")
        }
        let input = try Data(contentsOf: URL(fileURLWithPath: arguments[1]))
        let request = try JSONDecoder().decode(AssetPreviewRequest.self, from: input)
        let response = try response(assets: assets, request: request)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(response).write(to: URL(fileURLWithPath: arguments[3]), options: .atomic)
    }
}
