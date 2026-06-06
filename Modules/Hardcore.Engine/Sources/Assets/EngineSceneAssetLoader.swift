import Foundation

public enum EngineSceneAssetLoaderError: Error, Equatable, Sendable {
    case invalidVectorLength(field: String, expected: Int, actual: Int)
    case invalidMeshSource(name: String?)
    case unsupportedLightType(String)
    case unsupportedMaterialType(String)
    case unsupportedPrimitiveType(String)
    case loadedUnexpectedAssetKind(URL)
}

public final class EngineSceneAssetLoader: AssetLoader {
    public let supportedFileExtensions: Set<String>

    public init(supportedFileExtensions: Set<String> = ["hscene"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> EngineAsset {
        let data = try Data(contentsOf: request.url)
        let file = try JSONDecoder().decode(EngineSceneAssetFile.self, from: data)
        let baseURL = request.url.deletingLastPathComponent()

        let cameras = try file.cameras.map { try $0.makeCamera() }
        let lights = try file.lights.map { try $0.makeLight() }
        var meshes: [SceneMeshAsset] = []
        var primitiveCache: [EngineScenePrimitiveFile: MeshAsset] = [:]
        meshes.reserveCapacity(file.meshes.count)
        for entry in file.meshes {
            let mesh = try await entry.makeMesh(
                baseURL: baseURL,
                context: context,
                primitiveCache: &primitiveCache
            )
            meshes.append(mesh)
        }

        return .scene(SceneAsset(cameras: cameras, lights: lights, meshes: meshes))
    }
}

private struct EngineSceneAssetFile: Decodable {
    var cameras: [EngineSceneCameraFile]
    var lights: [EngineSceneLightFile]
    var meshes: [EngineSceneMeshFile]

    private enum CodingKeys: String, CodingKey {
        case cameras
        case lights
        case meshes
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        cameras = try container.decodeIfPresent([EngineSceneCameraFile].self, forKey: .cameras) ?? []
        lights = try container.decodeIfPresent([EngineSceneLightFile].self, forKey: .lights) ?? []
        meshes = try container.decodeIfPresent([EngineSceneMeshFile].self, forKey: .meshes) ?? []
    }
}

private struct EngineSceneCameraFile: Decodable {
    var name: String?
    var position: Vector3Value
    var rotation: Vector3Value?
    var lookAt: Vector3Value?
    var fov: Float?
    var near: Float?
    var far: Float?
    var active: Bool?

    func makeCamera() throws -> SceneCameraAsset {
        try SceneCameraAsset(
            name: name ?? "Camera",
            position: position.makeVector(field: "camera.position"),
            rotation: rotation?.makeVector(field: "camera.rotation") ?? .zero,
            lookAt: lookAt?.makeVector(field: "camera.lookAt"),
            fov: fov ?? 65,
            near: near ?? 0.1,
            far: far ?? 1000,
            isActive: active ?? false
        )
    }
}

private struct EngineSceneLightFile: Decodable {
    var name: String?
    var type: String?
    var color: Vector3Value?
    var intensity: Float?
    var range: Float?
    var position: Vector3Value?
    var rotation: Vector3Value?

    func makeLight() throws -> SceneLightAsset {
        try SceneLightAsset(
            name: name ?? "Light",
            type: makeLightType(),
            color: color?.makeVector(field: "light.color") ?? Vector3(1, 1, 1),
            intensity: intensity ?? 1,
            range: range ?? 10,
            position: position?.makeVector(field: "light.position") ?? .zero,
            rotation: rotation?.makeVector(field: "light.rotation") ?? .zero
        )
    }

    private func makeLightType() throws -> LightType {
        switch type ?? "point" {
        case "ambient":
            return .ambient
        case "directional":
            return .directional
        case "point":
            return .point
        case let value:
            throw EngineSceneAssetLoaderError.unsupportedLightType(value)
        }
    }
}

private struct EngineSceneMeshFile: Decodable {
    var name: String?
    var mesh: String?
    var primitive: EngineScenePrimitiveFile?
    var material: EngineSceneMaterialFile?
    var position: Vector3Value?
    var rotation: Vector3Value?
    var scale: Vector3Value?

    @MainActor
    func makeMesh(
        baseURL: URL,
        context: AssetLoadingContext,
        primitiveCache: inout [EngineScenePrimitiveFile: MeshAsset]
    ) async throws -> SceneMeshAsset {
        let meshAsset = try await makeMeshAsset(
            baseURL: baseURL,
            context: context,
            primitiveCache: &primitiveCache
        )

        return try SceneMeshAsset(
            name: name ?? defaultName,
            mesh: meshAsset,
            material: material?.makeMaterial(baseURL: baseURL),
            position: position?.makeVector(field: "mesh.position") ?? .zero,
            rotation: rotation?.makeVector(field: "mesh.rotation") ?? .zero,
            scale: scale?.makeVector(field: "mesh.scale") ?? Vector3(1, 1, 1)
        )
    }

    private var defaultName: String {
        if let mesh {
            return URL(fileURLWithPath: mesh).deletingPathExtension().lastPathComponent
        }
        return primitive?.type ?? "Primitive"
    }

    @MainActor
    private func makeMeshAsset(
        baseURL: URL,
        context: AssetLoadingContext,
        primitiveCache: inout [EngineScenePrimitiveFile: MeshAsset]
    ) async throws -> MeshAsset {
        switch (mesh, primitive) {
        case (.some(let mesh), .none):
            let meshURL = baseURL
                .appendingPathComponent(mesh)
                .standardizedFileURL
            let asset = try await context.registry.load(
                AssetLoadRequest(url: meshURL, requestedKind: .mesh),
                context: context
            )

            guard case .mesh(let meshAsset) = asset else {
                throw EngineSceneAssetLoaderError.loadedUnexpectedAssetKind(meshURL)
            }

            return meshAsset
        case (.none, .some(let primitive)):
            if let cached = primitiveCache[primitive] {
                return cached
            }
            let meshAsset = try primitive.makeMeshAsset()
            primitiveCache[primitive] = meshAsset
            return meshAsset
        case (.some, .some), (.none, .none):
            throw EngineSceneAssetLoaderError.invalidMeshSource(name: name)
        }
    }
}

private struct EngineScenePrimitiveFile: Decodable, Hashable {
    var type: String
    var size: Float?
    var width: Float?
    var depth: Float?
    var segmentsX: Int?
    var segmentsZ: Int?

    func makeMeshAsset() throws -> MeshAsset {
        switch type {
        case "cube":
            return MeshAsset(mesh: Primitives.cube(size: size ?? 1))
        case "quad":
            return MeshAsset(mesh: Primitives.quad(size: size ?? 1))
        case "plane":
            return MeshAsset(
                mesh: Primitives.plane(
                    width: width ?? size ?? 1,
                    depth: depth ?? size ?? 1,
                    segmentsX: segmentsX ?? 1,
                    segmentsZ: segmentsZ ?? 1
                )
            )
        case let value:
            throw EngineSceneAssetLoaderError.unsupportedPrimitiveType(value)
        }
    }
}

private struct EngineSceneMaterialFile: Decodable {
    var type: String?
    var color: Vector3Value?
    var isEmissive: Bool?
    var lightingEnabled: Bool?
    var usesVertexColor: Bool?
    var diffuseTexture: String?
    var specularTexture: String?
    var normalTexture: String?

    func makeMaterial(baseURL: URL) throws -> MaterialAsset {
        switch type ?? "basic" {
        case "basic":
            return try .basic(
                BasicMaterialDescriptor(
                    color: color?.makeVector(field: "material.color") ?? Vector3(1, 1, 1),
                    isEmissive: isEmissive ?? false,
                    lightingEnabled: lightingEnabled ?? true,
                    usesVertexColor: usesVertexColor ?? false
                )
            )
        case "textured":
            return try .textured(
                TextureMaterialDescriptor(
                    color: color?.makeVector(field: "material.color") ?? Vector3(1, 1, 1),
                    diffuseTexture: makeTextureReference(diffuseTexture, baseURL: baseURL),
                    specularTexture: makeTextureReference(specularTexture, baseURL: baseURL),
                    normalTexture: makeTextureReference(normalTexture, baseURL: baseURL),
                    lightingEnabled: lightingEnabled ?? true
                )
            )
        case let value:
            throw EngineSceneAssetLoaderError.unsupportedMaterialType(value)
        }
    }

    private func makeTextureReference(_ path: String?, baseURL: URL) -> TextureReference? {
        guard let path else { return nil }
        return TextureReference(url: baseURL.appendingPathComponent(path).standardizedFileURL)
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
            throw EngineSceneAssetLoaderError.invalidVectorLength(
                field: field,
                expected: 3,
                actual: values.count
            )
        }

        return Vector3(values[0], values[1], values[2])
    }
}
