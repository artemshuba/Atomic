import Foundation

/// Errors from procedural texture generation.
public enum ProceduralTextureGeneratorError: Error, Equatable, Sendable {
    /// No generator is registered for the requested ``ProceduralTextureSource/type``.
    case unsupportedType(String)
}

/// Generates a ``TextureAsset`` for a named procedural type from its parameters.
/// Register implementations with a ``ProceduralTextureGeneratorRegistry``.
@MainActor
public protocol ProceduralTextureGenerator: AnyObject {
    /// The `type` string this generator handles.
    var type: String { get }
    /// Builds a texture asset from the procedural source parameters.
    func makeTextureAsset(from source: ProceduralTextureSource) throws -> TextureAsset
}

/// A request for a procedural texture: a `type` tag plus free-form ``parameters`` decoded on demand.
/// Decodes from either `{ "type": ..., "data": {...} }` or a flat object with sibling keys.
public struct ProceduralTextureSource: Decodable, Hashable, Sendable {
    /// Generator type key.
    public var type: String
    /// Generator-specific parameters; decode into a concrete type via ``decodeParameters(as:using:)``.
    public var parameters: JSONValue

    private enum CodingKeys: String, CodingKey {
        case type
        case data
    }

    /// Creates a procedural texture source.
    public init(type: String, parameters: JSONValue = .object([:])) {
        self.type = type
        self.parameters = parameters
    }

    /// Decodes a procedural texture source.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        type = try container.decode(String.self, forKey: .type)

        if let data = try container.decodeIfPresent(JSONValue.self, forKey: .data) {
            parameters = data
            return
        }

        guard case .object(let object) = try JSONValue(from: decoder) else {
            parameters = .object([:])
            return
        }

        var parametersObject = object
        parametersObject.removeValue(forKey: CodingKeys.type.stringValue)
        parameters = .object(parametersObject)
    }

    /// Decodes ``parameters`` into a concrete `Decodable` type the generator understands.
    public func decodeParameters<T: Decodable>(
        as type: T.Type,
        using decoder: JSONDecoder = JSONDecoder()
    ) throws -> T {
        let data = try JSONEncoder().encode(parameters)
        return try decoder.decode(T.self, from: data)
    }
}

/// A registry of ``ProceduralTextureGenerator``s keyed by type.
@MainActor
public final class ProceduralTextureGeneratorRegistry {
    private var generators: [String: any ProceduralTextureGenerator] = [:]

    /// Creates a registry with optional initial generators.
    public init(generators: [any ProceduralTextureGenerator] = []) {
        for generator in generators {
            register(generator)
        }
    }

    /// Registers or replaces a generator for its type.
    public func register(_ generator: any ProceduralTextureGenerator) {
        generators[generator.type] = generator
    }

    /// Unregisters the generator for `type`.
    public func unregister(type: String) {
        generators.removeValue(forKey: type)
    }

    /// Returns the generator registered for `type`, if any.
    public func generator(for type: String) -> (any ProceduralTextureGenerator)? {
        generators[type]
    }

    /// Builds a texture for `source` using the registered generator for its type.
    /// - Throws: ``ProceduralTextureGeneratorError/unsupportedType(_:)`` if none is registered.
    public func makeTextureAsset(from source: ProceduralTextureSource) throws -> TextureAsset {
        guard let generator = generator(for: source.type) else {
            throw ProceduralTextureGeneratorError.unsupportedType(source.type)
        }
        return try generator.makeTextureAsset(from: source)
    }
}
