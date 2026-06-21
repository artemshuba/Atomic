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
    public var emissionColor: [Float]?
    public var emissionStrength: Float?
    public var clearcoat: Float?
    public var clearcoatRoughness: Float?
    public var sheen: Float?
    public var sheenTint: [Float]?
    public var sheenRoughness: Float?
    public var anisotropy: Float?
    public var anisotropyRotation: Float?
    public var transmission: Float?
    public var ior: Float?
    public var thickness: Float?
    public var attenuationColor: [Float]?
    public var attenuationDistance: Float?
    public var subsurface: Float?
    public var subsurfaceColor: [Float]?
    public var subsurfaceRadius: Float?
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var cullMode: MaterialCullMode
    /// Texture references, stored as paths relative to this `.amaterial` file's directory
    /// (the same convention scenes use). Present only for `type == "textured"`.
    public var diffuseTexture: String?
    public var specularTexture: String?
    public var normalTexture: String?
    public var roughnessTexture: String?
    public var metallicTexture: String?
    public var ambientOcclusionTexture: String?
    public var occlusionRoughnessMetallicTexture: String?
    public var emissionTexture: String?
    public var displacementTexture: String?
    public var uvTransform: TextureUVTransform?
    public var textureFactors: TextureFactors?

    public struct TextureUVTransform: Codable, Equatable, Sendable {
        public var offset: [Float]?
        public var scale: [Float]?

        public init(offset: [Float]? = nil, scale: [Float]? = nil) {
            self.offset = offset
            self.scale = scale
        }
    }

    public struct TextureFactors: Codable, Equatable, Sendable {
        public var roughness: Float?
        public var metallic: Float?
        public var ambientOcclusionStrength: Float?
        public var displacementScale: Float?

        public init(
            roughness: Float? = nil,
            metallic: Float? = nil,
            ambientOcclusionStrength: Float? = nil,
            displacementScale: Float? = nil
        ) {
            self.roughness = roughness
            self.metallic = metallic
            self.ambientOcclusionStrength = ambientOcclusionStrength
            self.displacementScale = displacementScale
        }
    }

    public init(
        version: Int = currentVersion,
        type: String = "basic",
        color: [Float] = [0.8, 0.8, 0.8],
        colorEncoding: ColorEncoding = .sRGB,
        roughness: Float = 0.5,
        metallic: Float = 0,
        specularStrength: Float = 0.5,
        emissionColor: [Float]? = nil,
        emissionStrength: Float? = nil,
        clearcoat: Float? = nil,
        clearcoatRoughness: Float? = nil,
        sheen: Float? = nil,
        sheenTint: [Float]? = nil,
        sheenRoughness: Float? = nil,
        anisotropy: Float? = nil,
        anisotropyRotation: Float? = nil,
        transmission: Float? = nil,
        ior: Float? = nil,
        thickness: Float? = nil,
        attenuationColor: [Float]? = nil,
        attenuationDistance: Float? = nil,
        subsurface: Float? = nil,
        subsurfaceColor: [Float]? = nil,
        subsurfaceRadius: Float? = nil,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        cullMode: MaterialCullMode = .back,
        diffuseTexture: String? = nil,
        specularTexture: String? = nil,
        normalTexture: String? = nil,
        roughnessTexture: String? = nil,
        metallicTexture: String? = nil,
        ambientOcclusionTexture: String? = nil,
        occlusionRoughnessMetallicTexture: String? = nil,
        emissionTexture: String? = nil,
        displacementTexture: String? = nil,
        uvTransform: TextureUVTransform? = nil,
        textureFactors: TextureFactors? = nil
    ) {
        self.version = version
        self.type = type
        self.color = color
        self.colorEncoding = colorEncoding
        self.roughness = roughness
        self.metallic = metallic
        self.specularStrength = specularStrength
        self.emissionColor = emissionColor
        self.emissionStrength = emissionStrength
        self.clearcoat = clearcoat
        self.clearcoatRoughness = clearcoatRoughness
        self.sheen = sheen
        self.sheenTint = sheenTint
        self.sheenRoughness = sheenRoughness
        self.anisotropy = anisotropy
        self.anisotropyRotation = anisotropyRotation
        self.transmission = transmission
        self.ior = ior
        self.thickness = thickness
        self.attenuationColor = attenuationColor
        self.attenuationDistance = attenuationDistance
        self.subsurface = subsurface
        self.subsurfaceColor = subsurfaceColor
        self.subsurfaceRadius = subsurfaceRadius
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
        self.diffuseTexture = diffuseTexture
        self.specularTexture = specularTexture
        self.normalTexture = normalTexture
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.ambientOcclusionTexture = ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = occlusionRoughnessMetallicTexture
        self.emissionTexture = emissionTexture
        self.displacementTexture = displacementTexture
        self.uvTransform = uvTransform
        self.textureFactors = textureFactors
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
                emissionColor: [
                    basic.surface.emissionColor.x,
                    basic.surface.emissionColor.y,
                    basic.surface.emissionColor.z
                ],
                emissionStrength: basic.surface.emissionStrength,
                clearcoat: basic.surface.clearcoat,
                clearcoatRoughness: basic.surface.clearcoatRoughness,
                sheen: basic.surface.sheen,
                sheenTint: [
                    basic.surface.sheenTint.x,
                    basic.surface.sheenTint.y,
                    basic.surface.sheenTint.z
                ],
                sheenRoughness: basic.surface.sheenRoughness,
                anisotropy: basic.surface.anisotropy,
                anisotropyRotation: basic.surface.anisotropyRotation,
                transmission: basic.surface.transmission,
                ior: basic.surface.ior,
                thickness: basic.surface.thickness,
                attenuationColor: [
                    basic.surface.attenuationColor.x,
                    basic.surface.attenuationColor.y,
                    basic.surface.attenuationColor.z
                ],
                attenuationDistance: basic.surface.attenuationDistance.isFinite ? basic.surface.attenuationDistance : nil,
                subsurface: basic.surface.subsurface,
                subsurfaceColor: [
                    basic.surface.subsurfaceColor.x,
                    basic.surface.subsurfaceColor.y,
                    basic.surface.subsurfaceColor.z
                ],
                subsurfaceRadius: basic.surface.subsurfaceRadius,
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
                emissionColor: [
                    textured.surface.emissionColor.x,
                    textured.surface.emissionColor.y,
                    textured.surface.emissionColor.z
                ],
                emissionStrength: textured.surface.emissionStrength,
                clearcoat: textured.surface.clearcoat,
                clearcoatRoughness: textured.surface.clearcoatRoughness,
                sheen: textured.surface.sheen,
                sheenTint: [
                    textured.surface.sheenTint.x,
                    textured.surface.sheenTint.y,
                    textured.surface.sheenTint.z
                ],
                sheenRoughness: textured.surface.sheenRoughness,
                anisotropy: textured.surface.anisotropy,
                anisotropyRotation: textured.surface.anisotropyRotation,
                transmission: textured.surface.transmission,
                ior: textured.surface.ior,
                thickness: textured.surface.thickness,
                attenuationColor: [
                    textured.surface.attenuationColor.x,
                    textured.surface.attenuationColor.y,
                    textured.surface.attenuationColor.z
                ],
                attenuationDistance: textured.surface.attenuationDistance.isFinite ? textured.surface.attenuationDistance : nil,
                subsurface: textured.surface.subsurface,
                subsurfaceColor: [
                    textured.surface.subsurfaceColor.x,
                    textured.surface.subsurfaceColor.y,
                    textured.surface.subsurfaceColor.z
                ],
                subsurfaceRadius: textured.surface.subsurfaceRadius,
                lightingEnabled: textured.lightingEnabled,
                cullMode: textured.cullMode
            )
        default:
            self.init()
        }
    }

    /// - Parameter baseURL: directory the texture paths resolve against (the `.amaterial`
    ///   file's own directory). Required for `type == "textured"`; ignored for basic.
    public func makeMaterialAsset(baseURL: URL? = nil) throws -> MaterialAsset {
        guard version == Self.currentVersion else {
            throw AtomicMaterialAssetDocumentError.unsupportedVersion(version)
        }
        guard color.count == 3 else {
            throw AtomicMaterialAssetDocumentError.invalidColorComponentCount(color.count)
        }

        switch type {
        case "basic":
            return .basic(BasicMaterialDescriptor(
                isEmissive: isEmissive,
                lightingEnabled: lightingEnabled,
                usesVertexColor: usesVertexColor,
                cullMode: cullMode,
                surface: makeSurfaceProperties()
            ))
        case "textured":
            return .textured(TextureMaterialDescriptor(
                diffuseTexture: textureReference(diffuseTexture, baseURL: baseURL, colorEncoding: .sRGB),
                specularTexture: textureReference(specularTexture, baseURL: baseURL, colorEncoding: .linear),
                normalTexture: textureReference(normalTexture, baseURL: baseURL, colorEncoding: .linear),
                roughnessTexture: textureReference(roughnessTexture, baseURL: baseURL, colorEncoding: .linear),
                metallicTexture: textureReference(metallicTexture, baseURL: baseURL, colorEncoding: .linear),
                ambientOcclusionTexture: textureReference(ambientOcclusionTexture, baseURL: baseURL, colorEncoding: .linear),
                occlusionRoughnessMetallicTexture: textureReference(
                    occlusionRoughnessMetallicTexture, baseURL: baseURL, colorEncoding: .linear
                ),
                emissionTexture: textureReference(emissionTexture, baseURL: baseURL, colorEncoding: .linear),
                displacementTexture: textureReference(displacementTexture, baseURL: baseURL, colorEncoding: .linear),
                uvTransform: makeUVTransform(),
                textureFactors: makeTextureFactors(),
                lightingEnabled: lightingEnabled,
                usesVertexColor: usesVertexColor,
                cullMode: cullMode,
                surface: makeSurfaceProperties()
            ))
        default:
            throw AtomicMaterialAssetDocumentError.unsupportedType(type)
        }
    }

    public func makeMaterial(baseURL: URL? = nil) throws -> any Material {
        try makeMaterialAsset(baseURL: baseURL).makeMaterial()
    }

    private func textureReference(_ path: String?, baseURL: URL?, colorEncoding: ColorEncoding) -> TextureReference? {
        guard let path, !path.isEmpty, let baseURL else { return nil }
        return TextureReference(
            url: baseURL.appendingPathComponent(path).standardizedFileURL,
            colorEncoding: colorEncoding
        )
    }

    private func makeUVTransform() -> MaterialUVTransform {
        var transform = MaterialUVTransform()
        if let offset = uvTransform?.offset, offset.count == 2 {
            transform.offset = Vector2(offset[0], offset[1])
        }
        if let scale = uvTransform?.scale, scale.count == 2 {
            transform.scale = Vector2(scale[0], scale[1])
        }
        return transform
    }

    private func makeTextureFactors() -> MaterialTextureFactors {
        MaterialTextureFactors(
            roughness: textureFactors?.roughness ?? 1,
            metallic: textureFactors?.metallic ?? 1,
            ambientOcclusionStrength: textureFactors?.ambientOcclusionStrength ?? 1,
            displacementScale: textureFactors?.displacementScale ?? MaterialTextureFactors().displacementScale
        )
    }

    private func makeSurfaceProperties() -> SurfaceProperties {
        SurfaceProperties(
            baseColor: Vector3(color[0], color[1], color[2]),
            colorEncoding: colorEncoding,
            roughness: roughness,
            metallic: metallic,
            specularStrength: specularStrength,
            emissionColor: vector(emissionColor, default: Vector3(0, 0, 0)),
            emissionStrength: emissionStrength ?? 0,
            clearcoat: clearcoat ?? 0,
            clearcoatRoughness: clearcoatRoughness ?? 0.1,
            sheen: sheen ?? 0,
            sheenTint: vector(sheenTint, default: Vector3(1, 1, 1)),
            sheenRoughness: sheenRoughness ?? 0.5,
            anisotropy: anisotropy ?? 0,
            anisotropyRotation: anisotropyRotation ?? 0,
            transmission: transmission ?? 0,
            ior: ior ?? 1.5,
            thickness: thickness ?? 0,
            attenuationColor: vector(attenuationColor, default: Vector3(1, 1, 1)),
            attenuationDistance: attenuationDistance ?? .infinity,
            subsurface: subsurface ?? 0,
            subsurfaceColor: optionalVector(subsurfaceColor),
            subsurfaceRadius: subsurfaceRadius ?? 0
        )
    }

    private func optionalVector(_ values: [Float]?) -> Vector3? {
        guard let values, values.count == 3 else { return nil }
        return Vector3(values[0], values[1], values[2])
    }

    private func vector(_ values: [Float]?, default fallback: Vector3) -> Vector3 {
        guard let values, values.count == 3 else { return fallback }
        return Vector3(values[0], values[1], values[2])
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
            return try .material(document.makeMaterialAsset(baseURL: request.url.deletingLastPathComponent()))
        } catch let error as AtomicMaterialAssetDocumentError {
            throw AtomicMaterialAssetLoaderError.invalidDocument(request.url, error)
        } catch {
            throw AtomicMaterialAssetLoaderError.decodingFailed(request.url)
        }
    }
}
