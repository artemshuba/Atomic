import Foundation

public enum AtomicMaterialAssetDocumentError: Error, Equatable, Sendable {
    case unsupportedVersion(Int)
    case unsupportedType(String)
    case invalidColorComponentCount(Int)
}

public struct AtomicMaterialAssetDocument: Codable, Equatable, Sendable {
    public static let currentVersion = 1

    public var version: Int
    public var type: String
    public var color: [Float]
    public var colorEncoding: ColorEncoding
    public var roughness: Float
    public var metallic: Float
    public var specularStrength: Float
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var cullMode: MaterialCullMode

    public init(
        version: Int = currentVersion,
        type: String = "basic",
        color: [Float] = [0.8, 0.8, 0.8],
        colorEncoding: ColorEncoding = .sRGB,
        roughness: Float = 0.5,
        metallic: Float = 0,
        specularStrength: Float = 0.5,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        cullMode: MaterialCullMode = .back
    ) {
        self.version = version
        self.type = type
        self.color = color
        self.colorEncoding = colorEncoding
        self.roughness = roughness
        self.metallic = metallic
        self.specularStrength = specularStrength
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }

    public init(material: any Material) {
        switch material {
        case let basic as BasicMaterial:
            self.init(
                color: [
                    basic.surface.baseColor.x,
                    basic.surface.baseColor.y,
                    basic.surface.baseColor.z
                ],
                colorEncoding: basic.surface.colorEncoding,
                roughness: basic.surface.roughness,
                metallic: basic.surface.metallic,
                specularStrength: basic.surface.specularStrength,
                isEmissive: basic.isEmissive,
                lightingEnabled: basic.lightingEnabled,
                usesVertexColor: basic.usesVertexColor,
                cullMode: basic.cullMode
            )
        case let textured as TextureMaterial:
            self.init(
                color: [
                    textured.surface.baseColor.x,
                    textured.surface.baseColor.y,
                    textured.surface.baseColor.z
                ],
                colorEncoding: textured.surface.colorEncoding,
                roughness: textured.surface.roughness,
                metallic: textured.surface.metallic,
                specularStrength: textured.surface.specularStrength,
                lightingEnabled: textured.lightingEnabled,
                cullMode: textured.cullMode
            )
        default:
            self.init()
        }
    }

    public func makeMaterialAsset() throws -> MaterialAsset {
        guard version == Self.currentVersion else {
            throw AtomicMaterialAssetDocumentError.unsupportedVersion(version)
        }
        guard type == "basic" else {
            throw AtomicMaterialAssetDocumentError.unsupportedType(type)
        }
        guard color.count == 3 else {
            throw AtomicMaterialAssetDocumentError.invalidColorComponentCount(color.count)
        }

        return .basic(BasicMaterialDescriptor(
            color: Vector3(color[0], color[1], color[2]),
            colorEncoding: colorEncoding,
            isEmissive: isEmissive,
            lightingEnabled: lightingEnabled,
            usesVertexColor: usesVertexColor,
            specularStrength: specularStrength,
            roughness: roughness,
            metallic: metallic,
            cullMode: cullMode
        ))
    }

    public func makeMaterial() throws -> any Material {
        try makeMaterialAsset().makeMaterial()
    }
}

public enum AtomicMaterialAssetLoaderError: Error, Equatable, Sendable {
    case decodingFailed(URL)
    case invalidDocument(URL, AtomicMaterialAssetDocumentError)
}

public final class AtomicMaterialAssetLoader: AssetLoader {
    public let supportedFileExtensions: Set<String>

    public init(supportedFileExtensions: Set<String> = ["amaterial"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        do {
            let data = try Data(contentsOf: request.url)
            let document = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
            return try .material(document.makeMaterialAsset())
        } catch let error as AtomicMaterialAssetDocumentError {
            throw AtomicMaterialAssetLoaderError.invalidDocument(request.url, error)
        } catch {
            throw AtomicMaterialAssetLoaderError.decodingFailed(request.url)
        }
    }
}
