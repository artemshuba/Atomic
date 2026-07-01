import Foundation

/// Errors thrown while parsing an `.amesh` document.
public enum AtomicMeshAssetLoaderError: Error, Equatable, Sendable {
    case invalidVectorLength(field: String, expected: Int, actual: Int)
    case indexOutOfBounds(index: UInt32, vertexCount: Int)
}

/// Loads `.amesh` (and legacy `.hmesh`) geometry documents into a ``MeshAsset``.
public final class AtomicMeshAssetLoader: AssetLoader {
    /// File extensions handled by this loader, without leading dots.
    public let supportedFileExtensions: Set<String>

    // `hmesh` is the pre-rename extension; the format is identical, so load it too for
    // backward compatibility with projects authored before the .amesh rename.
    /// Creates an Atomic mesh asset loader.
    public init(supportedFileExtensions: Set<String> = ["amesh", "hmesh"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    /// Loads an Atomic mesh document.
    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        let data = try Data(contentsOf: request.url)
        let file = try JSONDecoder().decode(MeshAssetFile.self, from: data)
        let vertices = try file.vertices.map { try $0.makeVertex() }
        let indices = file.indices ?? []

        try validate(indices: indices, vertexCount: vertices.count)

        // A persisted id keeps mesh identity stable across sessions so saved
        // scenes can reference the same generated mesh file instead of writing
        // a new one per open/save cycle. Files without an id get a fresh one.
        let id = file.id.flatMap(UUID.init(uuidString:)) ?? UUID()
        return .mesh(MeshAsset(id: id, vertices: vertices, indices: indices))
    }

    private func validate(indices: [UInt32], vertexCount: Int) throws {
        for index in indices where Int(index) >= vertexCount {
            throw AtomicMeshAssetLoaderError.indexOutOfBounds(index: index, vertexCount: vertexCount)
        }
    }
}

private struct MeshAssetFile: Decodable {
    var id: String?
    var vertices: [MeshAssetVertex]
    var indices: [UInt32]?
}

private struct MeshAssetVertex: Decodable {
    var position: Vector3Value
    var color: Vector3Value?
    var normal: Vector3Value?
    var uv: Vector2Value?
    var uv1: Vector2Value?

    func makeVertex() throws -> Vertex {
        try Vertex(
            position: position.makeVector(field: "position"),
            color: color?.makeVector(field: "color") ?? Vector3(1, 1, 1),
            normal: normal?.makeVector(field: "normal") ?? Vector3(0, 1, 0),
            uv: uv?.makeVector(field: "uv") ?? .zero,
            uv1: uv1?.makeVector(field: "uv1") ?? .zero
        )
    }
}

private struct Vector3Value: Decodable {
    var values: [Float]

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        values = try container.decode([Float].self)
    }

    func makeVector(field: String) throws -> Vector3 {
        guard values.count == 3 else {
            throw AtomicMeshAssetLoaderError.invalidVectorLength(
                field: field,
                expected: 3,
                actual: values.count
            )
        }

        return Vector3(values[0], values[1], values[2])
    }
}

private struct Vector2Value: Decodable {
    var values: [Float]

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        values = try container.decode([Float].self)
    }

    func makeVector(field: String) throws -> Vector2 {
        guard values.count == 2 else {
            throw AtomicMeshAssetLoaderError.invalidVectorLength(
                field: field,
                expected: 2,
                actual: values.count
            )
        }

        return Vector2(values[0], values[1])
    }
}
