import Foundation

/// Errors from procedural mesh generation.
public enum ProceduralMeshGeneratorError: Error, Equatable, Sendable {
    /// No generator is registered for the requested ``ProceduralMeshSource/type``.
    case unsupportedType(String)
}

/// Generates a ``MeshAsset`` for a named procedural type (e.g. `"cube"`) from its parameters.
/// Register implementations with a ``ProceduralMeshGeneratorRegistry``.
@MainActor
public protocol ProceduralMeshGenerator: AnyObject {
    /// The `type` string this generator handles.
    var type: String { get }
    /// Self-description for editors: the payload's fields, their defaults and ranges.
    ///
    /// `nil` — the default — means the generator is reachable by a document that names its type but
    /// is not offered in a palette and cannot be edited field by field. That is the right answer for
    /// a host generator whose payload only its own code understands.
    var partSchema: ProceduralPartSchema? { get }
    /// Builds a mesh asset from the procedural source parameters.
    func makeMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset
}

public extension ProceduralMeshGenerator {
    /// Generators that do not describe themselves are usable but not listable.
    var partSchema: ProceduralPartSchema? { nil }
}

/// A request for a procedural mesh: a `type` tag plus free-form ``parameters`` (decoded on demand).
/// Decodes from either `{ "type": …, "data": {…} }` or a flat object with sibling keys.
public struct ProceduralMeshSource: Decodable, Hashable, Sendable {
    /// Generator type key.
    public var type: String
    /// Generator-specific parameters; decode into a concrete type via ``decodeParameters(as:using:)``.
    public var parameters: JSONValue

    private enum CodingKeys: String, CodingKey {
        case type
        case data
    }

    /// Creates a procedural mesh source.
    public init(type: String, parameters: JSONValue = .object([:])) {
        self.type = type
        self.parameters = parameters
    }

    /// Decodes a procedural mesh source.
    /// Decodes a JSON value.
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

/// A minimal `Codable` JSON value tree, used to carry generator-specific parameters without a fixed
/// schema.
public enum JSONValue: Codable, Hashable, Sendable {
    case object([String: JSONValue])
    case array([JSONValue])
    case string(String)
    case number(Double)
    case bool(Bool)
    case null

    /// Decodes a JSON value.
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()

        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else {
            self = .object(try container.decode([String: JSONValue].self))
        }
    }

    /// Encodes this JSON value.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()

        switch self {
        case .object(let value):
            try container.encode(value)
        case .array(let value):
            try container.encode(value)
        case .string(let value):
            try container.encode(value)
        case .number(let value):
            try container.encode(value)
        case .bool(let value):
            try container.encode(value)
        case .null:
            try container.encodeNil()
        }
    }
}

/// A registry of ``ProceduralMeshGenerator``s keyed by type, used by the scene loader to build
/// procedural meshes referenced in scene files.
@MainActor
public final class ProceduralMeshGeneratorRegistry {
    private var generators: [String: any ProceduralMeshGenerator] = [:]

    /// Creates a registry with optional initial generators.
    public init(generators: [any ProceduralMeshGenerator] = []) {
        for generator in generators {
            register(generator)
        }
    }

    /// A registry preloaded with the built-in parametric parts
    /// plus the legacy `cube`/`quad` primitive types.
    ///
    /// The legacy types stay registered and unchanged so scenes written before the part palette keep
    /// loading byte-identically; they carry no ``ProceduralPartSchema``, so they do not appear in a
    /// palette — ``ProceduralPartLibrary`` supersedes them (`box` is the general `cube`).
    public static func builtIn() -> ProceduralMeshGeneratorRegistry {
        let registry = ProceduralMeshGeneratorRegistry(generators: [
            BuiltInPrimitiveMeshGenerator(type: "cube"),
            BuiltInPrimitiveMeshGenerator(type: "quad")
        ])
        for generator in ProceduralPartLibrary.makeGenerators() {
            registry.register(generator)
        }
        return registry
    }

    /// Registers or replaces a generator for its type.
    public func register(_ generator: any ProceduralMeshGenerator) {
        generators[generator.type] = generator
    }

    /// Unregisters the generator for `type`.
    public func unregister(type: String) {
        generators.removeValue(forKey: type)
    }

    /// Returns the generator registered for `type`, if any.
    public func generator(for type: String) -> (any ProceduralMeshGenerator)? {
        generators[type]
    }

    /// Schemas of every registered part, ordered by category then title — the single source an Add
    /// menu enumerates.
    ///
    /// Generators without a schema are omitted: they are reachable by name from a document but have
    /// nothing an editor could put on screen.
    public var partSchemas: [ProceduralPartSchema] {
        generators.values
            .compactMap(\.partSchema)
            .sorted { lhs, rhs in
                lhs.category == rhs.category ? lhs.title < rhs.title : lhs.category < rhs.category
            }
    }

    /// The schema for `type`, when the registered generator describes itself.
    public func partSchema(for type: String) -> ProceduralPartSchema? {
        generators[type]?.partSchema
    }

    /// Builds a mesh for `source` using the registered generator for its type.
    /// - Throws: ``ProceduralMeshGeneratorError/unsupportedType(_:)`` if none is registered.
    public func makeMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset {
        guard let generator = generator(for: source.type) else {
            throw ProceduralMeshGeneratorError.unsupportedType(source.type)
        }
        return try generator.makeMeshAsset(from: source)
    }
}

private final class BuiltInPrimitiveMeshGenerator: ProceduralMeshGenerator {
    let type: String

    init(type: String) {
        self.type = type
    }

    func makeMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset {
        let parameters = try source.decodeParameters(as: PrimitiveParameters.self)

        switch source.type {
        case "cube":
            return MeshAsset(mesh: Primitives.cube(size: parameters.size ?? 1))
        case "quad":
            return MeshAsset(mesh: Primitives.quad(size: parameters.size ?? 1))
        case "plane":
            return MeshAsset(
                mesh: Primitives.plane(
                    width: parameters.width ?? parameters.size ?? 1,
                    depth: parameters.depth ?? parameters.size ?? 1,
                    segmentsX: parameters.segmentsX ?? 1,
                    segmentsZ: parameters.segmentsZ ?? 1
                )
            )
        default:
            throw ProceduralMeshGeneratorError.unsupportedType(source.type)
        }
    }
}

private struct PrimitiveParameters: Decodable {
    var size: Float?
    var width: Float?
    var depth: Float?
    var segmentsX: Int?
    var segmentsZ: Int?
}
