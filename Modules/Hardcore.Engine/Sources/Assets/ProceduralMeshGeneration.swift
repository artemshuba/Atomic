import Foundation

public enum ProceduralMeshGeneratorError: Error, Equatable, Sendable {
    case unsupportedType(String)
}

@MainActor
public protocol ProceduralMeshGenerator: AnyObject {
    var type: String { get }
    func makeMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset
}

public struct ProceduralMeshSource: Decodable, Hashable, Sendable {
    public var type: String
    public var parameters: JSONValue

    private enum CodingKeys: String, CodingKey {
        case type
        case data
    }

    public init(type: String, parameters: JSONValue = .object([:])) {
        self.type = type
        self.parameters = parameters
    }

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

    public func decodeParameters<T: Decodable>(
        as type: T.Type,
        using decoder: JSONDecoder = JSONDecoder()
    ) throws -> T {
        let data = try JSONEncoder().encode(parameters)
        return try decoder.decode(T.self, from: data)
    }
}

public enum JSONValue: Codable, Hashable, Sendable {
    case object([String: JSONValue])
    case array([JSONValue])
    case string(String)
    case number(Double)
    case bool(Bool)
    case null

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

@MainActor
public final class ProceduralMeshGeneratorRegistry {
    private var generators: [String: any ProceduralMeshGenerator] = [:]

    public init(generators: [any ProceduralMeshGenerator] = []) {
        for generator in generators {
            register(generator)
        }
    }

    public static func builtIn() -> ProceduralMeshGeneratorRegistry {
        ProceduralMeshGeneratorRegistry(generators: [
            BuiltInPrimitiveMeshGenerator(type: "cube"),
            BuiltInPrimitiveMeshGenerator(type: "quad"),
            BuiltInPrimitiveMeshGenerator(type: "plane")
        ])
    }

    public func register(_ generator: any ProceduralMeshGenerator) {
        generators[generator.type] = generator
    }

    public func unregister(type: String) {
        generators.removeValue(forKey: type)
    }

    public func generator(for type: String) -> (any ProceduralMeshGenerator)? {
        generators[type]
    }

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
