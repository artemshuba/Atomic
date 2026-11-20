import Foundation

/// Validation errors raised when decoding an Atomic material asset document.
public enum AtomicMaterialAssetDocumentError: Error, Equatable, Sendable {
    case unsupportedVersion(Int)
    case unsupportedType(String)
    case invalidColorComponentCount(Int)
}

/// Codable representation of the `.amaterial` file format.
///
/// The document stores scalar material parameters and texture paths in a stable,
/// host-editable format. Texture paths are relative to the material file's parent
/// directory and are resolved by ``makeMaterialAsset(baseURL:)``.
public struct AtomicMaterialAssetDocument: Codable, Equatable, Sendable {
    /// Latest `.amaterial` schema version this loader can read and write.
    public static let currentVersion = 1

    /// Schema version of this material document.
    public var version: Int
    /// Material family identifier, currently `"basic"` or `"textured"`.
    public var type: String
    /// Base color RGB components in the color space described by ``colorEncoding``.
    public var color: [Float]
    /// Encoding used by ``color`` before conversion to linear rendering values.
    public var colorEncoding: ColorEncoding
    /// Default roughness value when no roughness texture is bound.
    public var roughness: Float
    /// Default metallic value when no metallic texture is bound.
    public var metallic: Float
    /// Specular response multiplier.
    public var specularStrength: Float
    /// Optional emissive RGB color in linear rendering space.
    public var emissionColor: [Float]?
    /// Optional emissive intensity multiplier.
    public var emissionStrength: Float?
    /// Optional clearcoat layer strength.
    public var clearcoat: Float?
    /// Optional clearcoat roughness.
    public var clearcoatRoughness: Float?
    /// Optional sheen layer strength.
    public var sheen: Float?
    /// Optional sheen tint RGB value.
    public var sheenTint: [Float]?
    /// Optional sheen roughness.
    public var sheenRoughness: Float?
    /// Optional anisotropic specular strength.
    public var anisotropy: Float?
    /// Optional anisotropy orientation in material tangent space.
    public var anisotropyRotation: Float?
    /// Optional transmission amount for glass-like materials.
    public var transmission: Float?
    /// Optional index of refraction.
    public var ior: Float?
    /// Optional volume thickness used by transmission approximations.
    public var thickness: Float?
    /// Optional RGB attenuation color for transmissive materials.
    public var attenuationColor: [Float]?
    /// Optional attenuation distance; omitted values map to infinity.
    public var attenuationDistance: Float?
    /// Optional subsurface scattering strength.
    public var subsurface: Float?
    /// Optional subsurface scatter color.
    public var subsurfaceColor: [Float]?
    /// Optional subsurface scatter radius.
    public var subsurfaceRadius: Float?
    /// Optional alpha-cutout threshold in `0...1`; omitted or `0` means the material does not
    /// alpha-test (see ``SurfaceProperties/opacityThreshold``).
    public var opacityThreshold: Float?
    /// Optional blend mode (`"opaque"`, `"alphaBlend"`); omitted means opaque (see
    /// ``SurfaceProperties/blendMode``). Opaque materials save without it.
    public var blendMode: SurfaceBlendMode?
    /// Whether the material should contribute emissive light/color.
    public var isEmissive: Bool
    /// Whether renderer lighting should affect this material.
    public var lightingEnabled: Bool
    /// Whether mesh vertex colors modulate the material base color.
    public var usesVertexColor: Bool
    /// Face-culling mode used while rendering this material.
    public var cullMode: MaterialCullMode
    /// Texture references, stored as paths relative to this `.amaterial` file's directory
    /// (the same convention scenes use). Present only for `type == "textured"`.
    public var diffuseTexture: String?
    /// Optional specular texture path relative to the material document.
    public var specularTexture: String?
    /// Optional tangent-space normal texture path relative to the material document.
    public var normalTexture: String?
    /// Optional roughness texture path relative to the material document.
    public var roughnessTexture: String?
    /// Optional metallic texture path relative to the material document.
    public var metallicTexture: String?
    /// Optional ambient occlusion texture path relative to the material document.
    public var ambientOcclusionTexture: String?
    /// Optional packed occlusion/roughness/metallic texture path.
    public var occlusionRoughnessMetallicTexture: String?
    /// Optional emissive texture path relative to the material document.
    public var emissionTexture: String?
    /// Optional lightmap texture path (sampled by the second UV) relative to the material document.
    public var lightmapTexture: String?
    /// Optional displacement/height texture path relative to the material document.
    public var displacementTexture: String?
    /// Optional dedicated alpha-cutout mask path relative to the material document. Omitted means the
    /// cutout reads the base-colour texture's alpha (see ``TextureMaterial/opacityTexture``).
    public var opacityTexture: String?
    /// Optional subsurface mask path relative to the material document, read from its red channel
    /// (see ``TextureMaterial/subsurfaceTexture``). Omitted means the material scatters uniformly.
    public var subsurfaceTexture: String?
    /// Optional UV transform applied to all texture maps.
    public var uvTransform: TextureUVTransform?
    /// Optional per-map scalar factors.
    public var textureFactors: TextureFactors?
    /// Optional node-graph authoring document for graph-authored materials, stored as an **opaque** JSON
    /// object the editor's Material Graph reads and writes (a serialized `GraphDocument`).
    ///
    /// - Important: `AtomicBase` deliberately does **not** parse or depend on the graph vocabulary — the
    ///   graph layer (`AtomicGraph`) must stay independent of the engine. The scalar/texture fields above
    ///   remain the authoritative **material product** the engine loads and renders; the graph document is
    ///   editor authoring metadata, round-tripped verbatim. Present only for materials authored in the
    ///   Material Graph.
    public var graphDocument: GraphAuthoringDocument?

    /// Optional code-material document: hand-written surface-shader Metal with a parameter schema.
    /// Carried **opaque** like ``graphDocument`` and decoded by
    /// `AtomicMaterialLibrary`; a document holds at most one of the two. The scalar/texture fields stay
    /// the material product drawn wherever the code is not compiled.
    public var codeDocument: GraphAuthoringDocument?

    /// Opaque wrapper around a serialized node-graph authoring document. Decodes and re-encodes the graph
    /// JSON object verbatim (via `JSONValue`) so `AtomicBase` can carry it in `.amaterial` files without
    /// knowing the graph schema. The editor decodes `json` into its `GraphDocument`.
    public struct GraphAuthoringDocument: Codable, Equatable, Sendable {
        /// The serialized graph document as an opaque JSON value tree.
        public var json: JSONValue

        /// Wraps an opaque graph-document JSON value.
        public init(json: JSONValue) {
            self.json = json
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            json = try container.decode(JSONValue.self)
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.singleValueContainer()
            try container.encode(json)
        }
    }

    /// Serializable UV transform used by `.amaterial` texture references.
    public struct TextureUVTransform: Codable, Equatable, Sendable {
        /// Optional UV offset as `[u, v]`.
        public var offset: [Float]?
        /// Optional UV scale as `[u, v]`.
        public var scale: [Float]?

        /// Creates a serializable UV transform.
        public init(offset: [Float]? = nil, scale: [Float]? = nil) {
            self.offset = offset
            self.scale = scale
        }
    }

    /// Serializable texture scalar factors used by `.amaterial`.
    public struct TextureFactors: Codable, Equatable, Sendable {
        /// Multiplier applied to roughness texture samples.
        public var roughness: Float?
        /// Multiplier applied to metallic texture samples.
        public var metallic: Float?
        /// Multiplier applied to ambient occlusion texture samples.
        public var ambientOcclusionStrength: Float?
        /// Scale applied to displacement/height texture samples.
        public var displacementScale: Float?

        /// Creates serializable texture scalar factors.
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

    /// Creates an Atomic material document.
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
        opacityThreshold: Float? = nil,
        blendMode: SurfaceBlendMode? = nil,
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
        lightmapTexture: String? = nil,
        displacementTexture: String? = nil,
        opacityTexture: String? = nil,
        subsurfaceTexture: String? = nil,
        uvTransform: TextureUVTransform? = nil,
        textureFactors: TextureFactors? = nil,
        graphDocument: GraphAuthoringDocument? = nil,
        codeDocument: GraphAuthoringDocument? = nil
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
        self.opacityThreshold = opacityThreshold
        self.blendMode = blendMode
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
        self.lightmapTexture = lightmapTexture
        self.displacementTexture = displacementTexture
        self.opacityTexture = opacityTexture
        self.subsurfaceTexture = subsurfaceTexture
        self.uvTransform = uvTransform
        self.textureFactors = textureFactors
        self.graphDocument = graphDocument
        self.codeDocument = codeDocument
    }

    /// Creates a document from a runtime material, preserving supported Atomic material families.
    ///
    /// - Parameter targetDirectoryURL: The directory the resulting `.amaterial` will live in. When
    ///   supplied, a ``TextureMaterial``'s **file-backed** texture references are serialized as paths
    ///   relative to that directory (the same convention scenes and ``makeMaterialAsset(baseURL:)`` use),
    ///   so a promote / product snapshot round-trips its texture set. Pass `nil` (the legacy default) to
    ///   capture surface scalars only — textures are dropped because there is no directory to relativize
    ///   against.
    /// - Important: **Generated (in-memory) textures cannot round-trip.** A ``TextureReference`` backed by
    ///   `.generated` pixels has no file on disk, so it is serialized as `nil` rather than an
    ///   unresolvable path — a host that needs it preserved must first write it to a file next to the
    ///   document and rebind the reference. File-backed references always survive when `targetDirectoryURL`
    ///   is supplied.
    public init(material: any Material, targetDirectoryURL: URL? = nil) {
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
                opacityThreshold: basic.surface.opacityThreshold,
                blendMode: basic.surface.blendMode == .opaque ? nil : basic.surface.blendMode,
                isEmissive: basic.isEmissive,
                lightingEnabled: basic.lightingEnabled,
                usesVertexColor: basic.usesVertexColor,
                cullMode: basic.cullMode
            )
        case let textured as TextureMaterial:
            self.init(
                type: "textured",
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
                opacityThreshold: textured.surface.opacityThreshold,
                blendMode: textured.surface.blendMode == .opaque ? nil : textured.surface.blendMode,
                lightingEnabled: textured.lightingEnabled,
                usesVertexColor: textured.usesVertexColor,
                cullMode: textured.cullMode,
                diffuseTexture: Self.relativeTexturePath(textured.diffuseTexture, from: targetDirectoryURL),
                specularTexture: Self.relativeTexturePath(textured.specularTexture, from: targetDirectoryURL),
                normalTexture: Self.relativeTexturePath(textured.normalTexture, from: targetDirectoryURL),
                roughnessTexture: Self.relativeTexturePath(textured.roughnessTexture, from: targetDirectoryURL),
                metallicTexture: Self.relativeTexturePath(textured.metallicTexture, from: targetDirectoryURL),
                ambientOcclusionTexture: Self.relativeTexturePath(textured.ambientOcclusionTexture, from: targetDirectoryURL),
                occlusionRoughnessMetallicTexture: Self.relativeTexturePath(
                    textured.occlusionRoughnessMetallicTexture, from: targetDirectoryURL
                ),
                emissionTexture: Self.relativeTexturePath(textured.emissionTexture, from: targetDirectoryURL),
                lightmapTexture: Self.relativeTexturePath(textured.lightmapTexture, from: targetDirectoryURL),
                displacementTexture: Self.relativeTexturePath(textured.displacementTexture, from: targetDirectoryURL),
                opacityTexture: Self.relativeTexturePath(textured.opacityTexture, from: targetDirectoryURL),
                subsurfaceTexture: Self.relativeTexturePath(textured.subsurfaceTexture, from: targetDirectoryURL),
                uvTransform: Self.uvTransformDocument(textured.uvTransform),
                textureFactors: Self.textureFactorsDocument(textured.textureFactors)
            )
        default:
            self.init()
        }
    }

    /// Relativizes a **file-backed** texture reference to a path relative to `baseDirectoryURL` (the
    /// target `.amaterial` file's directory). Returns nil for a generated/in-memory texture (no file to
    /// point at) or when no base directory is supplied — such references cannot round-trip and are
    /// dropped rather than written as an unresolvable path.
    private static func relativeTexturePath(_ reference: TextureReference?, from baseDirectoryURL: URL?) -> String? {
        guard let reference, let baseDirectoryURL else { return nil }
        guard case .file(let textureURL) = reference.source else { return nil }
        return relativePath(from: baseDirectoryURL, to: textureURL)
    }

    /// A path for `targetURL` relative to `baseDirectoryURL`, using `..` to ascend to a common ancestor,
    /// so `baseDirectoryURL.appendingPathComponent(result).standardizedFileURL == targetURL`. Nil when the
    /// two share no common path prefix.
    private static func relativePath(from baseDirectoryURL: URL, to targetURL: URL) -> String? {
        let baseComponents = baseDirectoryURL.standardizedFileURL.pathComponents
        let targetComponents = targetURL.standardizedFileURL.pathComponents
        var common = 0
        while common < baseComponents.count,
              common < targetComponents.count,
              baseComponents[common] == targetComponents[common] {
            common += 1
        }
        guard common > 0 else { return nil }
        let ascend = Array(repeating: "..", count: baseComponents.count - common)
        let descend = targetComponents.dropFirst(common)
        return (ascend + descend).joined(separator: "/")
    }

    /// Serializes a UV transform only when it differs from the identity, so a promoted material with no
    /// tiling stays free of a redundant `uvTransform` block.
    private static func uvTransformDocument(_ transform: MaterialUVTransform) -> TextureUVTransform? {
        guard transform != MaterialUVTransform() else { return nil }
        return TextureUVTransform(
            offset: [transform.offset.x, transform.offset.y],
            scale: [transform.scale.x, transform.scale.y]
        )
    }

    /// Serializes per-map scalar factors only when they differ from the defaults.
    private static func textureFactorsDocument(_ factors: MaterialTextureFactors) -> TextureFactors? {
        guard factors != MaterialTextureFactors() else { return nil }
        return TextureFactors(
            roughness: factors.roughness,
            metallic: factors.metallic,
            ambientOcclusionStrength: factors.ambientOcclusionStrength,
            displacementScale: factors.displacementScale
        )
    }

    /// Converts the document to a material descriptor. Texture references inherit the current
    /// registry load's containment policy, including every optional map, and violations throw a
    /// path-aware ``AtomicSceneAssetLoaderError``. Outside a scoped load this remains unrestricted.
    /// - Parameter baseURL: the material document's directory for relative texture paths; absolute
    ///   paths stand alone. Required for `type == "textured"`; ignored for basic.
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
            return try .textured(TextureMaterialDescriptor(
                diffuseTexture: textureReference(diffuseTexture, field: "diffuseTexture", baseURL: baseURL, colorEncoding: .sRGB),
                specularTexture: textureReference(specularTexture, field: "specularTexture", baseURL: baseURL, colorEncoding: .linear),
                normalTexture: textureReference(normalTexture, field: "normalTexture", baseURL: baseURL, colorEncoding: .linear),
                roughnessTexture: textureReference(roughnessTexture, field: "roughnessTexture", baseURL: baseURL, colorEncoding: .linear),
                metallicTexture: textureReference(metallicTexture, field: "metallicTexture", baseURL: baseURL, colorEncoding: .linear),
                ambientOcclusionTexture: textureReference(ambientOcclusionTexture, field: "ambientOcclusionTexture", baseURL: baseURL, colorEncoding: .linear),
                occlusionRoughnessMetallicTexture: textureReference(
                    occlusionRoughnessMetallicTexture, field: "occlusionRoughnessMetallicTexture",
                    baseURL: baseURL, colorEncoding: .linear),
                emissionTexture: textureReference(emissionTexture, field: "emissionTexture", baseURL: baseURL, colorEncoding: .linear),
                lightmapTexture: textureReference(lightmapTexture, field: "lightmapTexture", baseURL: baseURL, colorEncoding: .linear),
                displacementTexture: textureReference(displacementTexture, field: "displacementTexture", baseURL: baseURL, colorEncoding: .linear),
                opacityTexture: textureReference(opacityTexture, field: "opacityTexture", baseURL: baseURL, colorEncoding: .linear),
                subsurfaceTexture: textureReference(
                    subsurfaceTexture, field: "subsurfaceTexture", baseURL: baseURL, colorEncoding: .linear),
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

    /// Creates a runtime material from this document.
    public func makeMaterial(baseURL: URL? = nil) throws -> any Material {
        try makeMaterialAsset(baseURL: baseURL).makeMaterial()
    }

    private func textureReference(_ path: String?, field: String, baseURL: URL?, colorEncoding: ColorEncoding) throws -> TextureReference? {
        guard let path, !path.isEmpty, let baseURL else { return nil }
        return TextureReference(
            url: try SceneAssetReferenceContainment.resolveURL(reference: path, baseURL: baseURL, path: "material.\(field)"),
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
            subsurfaceRadius: subsurfaceRadius ?? 0,
            opacityThreshold: opacityThreshold ?? 0,
            blendMode: blendMode ?? .opaque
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

/// Errors produced by ``AtomicMaterialAssetLoader``.
public enum AtomicMaterialAssetLoaderError: Error, Equatable, Sendable {
    case decodingFailed(URL)
    case invalidDocument(URL, AtomicMaterialAssetDocumentError)
}

/// Asset loader for Atomic `.amaterial` JSON documents.
public final class AtomicMaterialAssetLoader: AssetLoader {
    /// File extensions handled by this loader, without leading dots.
    public let supportedFileExtensions: Set<String>

    /// Creates a material document loader.
    public init(supportedFileExtensions: Set<String> = ["amaterial"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    /// Loads a material asset and applies the effective request/parent containment root to every
    /// texture map. Path violations propagate with their field and reference instead of decode errors.
    /// I/O, decoding and value construction use the shared serial native preparation queue, with
    /// cancellation checks before and after the synchronous operation.
    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        try await SceneAssetReferenceContainment.$rootURL.withValue(try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL)) {
            try await .material(NativeAssetPreparation.shared.run {
                try Self.loadWithEffectivePolicy(request)
            })
        }
    }

    private nonisolated static func loadWithEffectivePolicy(_ request: AssetLoadRequest) throws -> MaterialAsset {
        let document: AtomicMaterialAssetDocument
        do {
            let data = try Data(contentsOf: request.url)
            document = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        } catch {
            throw AtomicMaterialAssetLoaderError.decodingFailed(request.url)
        }
        do {
            return try document.makeMaterialAsset(baseURL: request.url.deletingLastPathComponent())
        } catch let error as AtomicMaterialAssetDocumentError {
            throw AtomicMaterialAssetLoaderError.invalidDocument(request.url, error)
        }
        // Dependency resolution errors (including filesystem errors with a path) propagate intact.
    }
}
