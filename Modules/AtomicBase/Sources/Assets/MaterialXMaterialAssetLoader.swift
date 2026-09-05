import Foundation

/// Errors thrown while parsing a MaterialX (`.mtlx`) document.
public enum MaterialXMaterialAssetLoaderError: Error, Equatable, Sendable {
    /// The XML could not be parsed.
    case parsingFailed(URL)
    /// No `standard_surface`/image network this loader understands was found.
    case noSupportedMaterial(URL)
}

/// Loads a MaterialX (`.mtlx`) document into a textured ``MaterialAsset``. Parses `standard_surface`
/// inputs and tiled-image nodes (base color, normal, roughness, metallic, emission, clearcoat, sheen,
/// anisotropy, transmission, subsurface, AO, ORM,
/// displacement), resolving texture paths relative to the document; it reads the common subset,
/// not the full spec.
public final class MaterialXMaterialAssetLoader: AssetLoader {
    /// File extensions handled by this loader, without leading dots.
    public let supportedFileExtensions: Set<String>

    /// Creates a MaterialX material asset loader.
    nonisolated public init(supportedFileExtensions: Set<String> = ["mtlx"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    /// Parses a MaterialX document into Atomic's material asset contract without going through an
    /// ``AssetRegistry``. This value-only entry point is safe off the main actor; parser state is
    /// local to the call. Texture paths resolve relative to the `.mtlx` file's directory.
    /// Inherits a parent load's containment root when called from a scoped scene/material load.
    nonisolated public func loadMaterialAsset(at url: URL) throws -> MaterialAsset {
        try loadMaterialAsset(at: url, referenceContainmentRootURL: nil)
    }

    /// Parses a MaterialX document with an explicit dependency boundary. A nil root inherits the
    /// current parent; an explicit root may only narrow it. Texture paths are canonicalized and
    /// escaping references throw ``AtomicSceneAssetLoaderError/referenceOutsideContainmentRoot(path:reference:)``.
    /// The host must keep the filesystem tree stable while loading and using file-backed assets.
    nonisolated public func loadMaterialAsset(at url: URL, referenceContainmentRootURL: URL?) throws -> MaterialAsset {
        try SceneAssetReferenceContainment.$rootURL.withValue(try SceneAssetReferenceContainment.effectiveRoot(referenceContainmentRootURL)) {
            try loadWithEffectivePolicy(at: url)
        }
    }

    nonisolated private func loadWithEffectivePolicy(at url: URL) throws -> MaterialAsset {
        let parser = MaterialXDocumentParser()
        guard let document = parser.parse(url: url) else {
            throw MaterialXMaterialAssetLoaderError.parsingFailed(url)
        }

        guard let material = try document.makeMaterialAsset(baseURL: url.deletingLastPathComponent()) else {
            throw MaterialXMaterialAssetLoaderError.noSupportedMaterial(url)
        }

        return material
    }

    /// Loads a MaterialX material document.
    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        try .material(loadMaterialAsset(at: request.url, referenceContainmentRootURL: request.referenceContainmentRootURL))
    }
}

private struct MaterialXDocument {
    var images: [String: MaterialXImageNode] = [:]
    var outputs: [String: String] = [:]
    var normalMaps: [String: String] = [:]
    var surfaceInputs: [String: [MaterialXSurfaceInput]] = [:]

    func makeMaterialAsset(baseURL: URL) throws -> MaterialAsset? {
        let baseColor = try textureReference(
            surfaceInputNames: ["base_color"],
            fallbackTokens: ["basecolor", "base_color", "albedo", "diffuse"],
            baseURL: baseURL,
            colorEncoding: .sRGB
        )
        let normal = try textureReference(
            surfaceInputNames: ["normal"],
            fallbackTokens: ["normal", "normalmap"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let roughness = try textureReference(
            surfaceInputNames: ["specular_roughness", "roughness"],
            fallbackTokens: ["roughness"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let metallic = try textureReference(
            surfaceInputNames: ["metalness", "metallic"],
            fallbackTokens: ["metalness", "metallic"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let ambientOcclusion = try textureReference(
            surfaceInputNames: ["ambient_occlusion", "occlusion"],
            fallbackTokens: ["ambientocclusion", "ambient_occlusion", "occlusion", "ao"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let occlusionRoughnessMetallic = try textureReference(
            surfaceInputNames: ["occlusion_roughness_metallic", "orm", "metallic_roughness"],
            fallbackTokens: ["occlusionroughnessmetallic", "ambientocclusionroughnessmetallic", "orm", "metallicroughness"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let displacement = try textureReference(
            surfaceInputNames: ["displacement", "height"],
            fallbackTokens: ["displacement", "height", "heightmap"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let emission = try textureReference(
            surfaceInputNames: ["emission_color", "emissive_color", "emission"],
            fallbackTokens: ["emission", "emissive", "emissioncolor", "emissivecolor"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let emissionColor = vectorSurfaceInput(["emission_color", "emissive_color"]) ?? Vector3(0, 0, 0)
        let emissionStrength = scalarSurfaceInput(["emission", "emission_strength"]) ?? 0
        let clearcoat = scalarSurfaceInput(["coat", "clearcoat"]) ?? 0
        let clearcoatRoughness = scalarSurfaceInput(["coat_roughness", "clearcoat_roughness"]) ?? 0.1
        let sheen = scalarSurfaceInput(["sheen"]) ?? 0
        let sheenTint = vectorSurfaceInput(["sheen_color", "sheen_tint"]) ?? Vector3(1, 1, 1)
        let sheenRoughness = scalarSurfaceInput(["sheen_roughness"]) ?? 0.5
        let anisotropy = scalarSurfaceInput(["anisotropy"]) ?? 0
        let anisotropyRotation = scalarSurfaceInput(["anisotropy_rotation"]) ?? 0
        let transmission = scalarSurfaceInput(["transmission"]) ?? 0
        let ior = scalarSurfaceInput(["ior"]) ?? 1.5
        let thickness = scalarSurfaceInput(["thickness"]) ?? 0
        let attenuationColor = vectorSurfaceInput(["attenuation_color", "transmission_color"]) ?? Vector3(1, 1, 1)
        let attenuationDistance = scalarSurfaceInput(["attenuation_distance", "transmission_depth"]) ?? .infinity
        let subsurface = scalarSurfaceInput(["subsurface"]) ?? 0
        let subsurfaceColor = vectorSurfaceInput(["subsurface_color"])
        let subsurfaceRadius = scalarSurfaceInput(["subsurface_radius", "subsurface_scale"]) ?? 0
        let uvTransform = materialUVTransform(
            surfaceInputNames: ["base_color"],
            fallbackTokens: ["basecolor", "base_color", "albedo", "diffuse"]
        )

        guard baseColor != nil ||
            normal != nil ||
            roughness != nil ||
            metallic != nil ||
            ambientOcclusion != nil ||
            occlusionRoughnessMetallic != nil ||
            displacement != nil ||
            emission != nil ||
            emissionStrength > 0 ||
            clearcoat > 0 ||
            sheen > 0 ||
            anisotropy > 0 ||
            transmission > 0 ||
            subsurface > 0 else {
            return nil
        }

        return .textured(TextureMaterialDescriptor(
            color: Vector3(1, 1, 1),
            colorEncoding: .sRGB,
            diffuseTexture: baseColor,
            normalTexture: normal,
            roughnessTexture: roughness,
            metallicTexture: metallic,
            ambientOcclusionTexture: ambientOcclusion,
            occlusionRoughnessMetallicTexture: occlusionRoughnessMetallic,
            emissionTexture: emission,
            displacementTexture: displacement,
            uvTransform: uvTransform,
            lightingEnabled: true,
            specularStrength: scalarSurfaceInput(["specular"]) ?? 0.5,
            roughness: scalarSurfaceInput(["specular_roughness", "roughness"]),
            metallic: scalarSurfaceInput(["metalness", "metallic"]) ?? 0,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: sheenRoughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            thickness: thickness,
            attenuationColor: attenuationColor,
            attenuationDistance: attenuationDistance,
            subsurface: subsurface,
            subsurfaceColor: subsurfaceColor,
            subsurfaceRadius: subsurfaceRadius
        ))
    }

    private func textureReference(
        surfaceInputNames: [String],
        fallbackTokens: [String],
        baseURL: URL,
        colorEncoding: ColorEncoding
    ) throws -> TextureReference? {
        for inputName in surfaceInputNames {
            for input in surfaceInputs[inputName] ?? [] {
                if let image = imageNode(for: input) {
                    return TextureReference(
                        url: try SceneAssetReferenceContainment.resolveURL(reference: image.file, baseURL: baseURL, path: "material.image"),
                        colorEncoding: colorEncoding
                    )
                }
            }
        }

        if let image = imageMatching(tokens: fallbackTokens) {
            return TextureReference(
                url: try SceneAssetReferenceContainment.resolveURL(reference: image.file, baseURL: baseURL, path: "material.image"),
                colorEncoding: colorEncoding
            )
        }

        return nil
    }

    private func materialUVTransform(
        surfaceInputNames: [String],
        fallbackTokens: [String]
    ) -> MaterialUVTransform {
        for inputName in surfaceInputNames {
            for input in surfaceInputs[inputName] ?? [] {
                if let image = imageNode(for: input) {
                    return image.uvTransform
                }
            }
        }

        if let image = imageMatching(tokens: fallbackTokens) {
            return image.uvTransform
        }

        return MaterialUVTransform()
    }

    private func imageNode(for input: MaterialXSurfaceInput) -> MaterialXImageNode? {
        if let output = input.output,
           let nodeName = outputs[output],
           let image = imageNode(named: nodeName) {
            return image
        }

        if let nodeName = input.nodeName {
            return imageNode(named: nodeName)
        }

        return nil
    }

    private func imageNode(named nodeName: String) -> MaterialXImageNode? {
        if let image = images[nodeName], !image.file.isEmpty {
            return image
        }

        if let normalInputNode = normalMaps[nodeName], let image = images[normalInputNode], !image.file.isEmpty {
            return image
        }

        return nil
    }

    private func imageMatching(tokens: [String]) -> MaterialXImageNode? {
        images.values.first { image in
            guard !image.file.isEmpty else { return false }
            let haystack = "\(image.name) \(image.file)"
                .lowercased()
                .replacingOccurrences(of: "-", with: "")
                .replacingOccurrences(of: "_", with: "")
            return tokens.contains { token in
                haystack.contains(token.lowercased().replacingOccurrences(of: "_", with: ""))
            }
        }
    }

    private func scalarSurfaceInput(_ names: [String]) -> Float? {
        for name in names {
            for input in surfaceInputs[name] ?? [] where input.output == nil && input.nodeName == nil {
                if let value = input.value, let scalar = Float(value.trimmingCharacters(in: .whitespacesAndNewlines)) {
                    return scalar
                }
            }
        }
        return nil
    }

    private func vectorSurfaceInput(_ names: [String]) -> Vector3? {
        for name in names {
            for input in surfaceInputs[name] ?? [] where input.output == nil && input.nodeName == nil {
                if let value = input.value, let vector = Self.parseVector3(value) {
                    return vector
                }
            }
        }
        return nil
    }

    private static func parseVector3(_ value: String) -> Vector3? {
        let components = value
            .split { character in
                character == "," || character == " " || character == "\t" || character == "\n"
            }
            .compactMap { Float($0.trimmingCharacters(in: .whitespacesAndNewlines)) }

        guard components.count >= 3 else { return nil }
        return Vector3(components[0], components[1], components[2])
    }
}

private struct MaterialXImageNode {
    var name: String
    var file: String
    var uvTransform: MaterialUVTransform = MaterialUVTransform()
}

private struct MaterialXSurfaceInput {
    var value: String?
    var output: String?
    var nodeName: String?
}

private final class MaterialXDocumentParser: NSObject, XMLParserDelegate {
    private enum CurrentNode {
        case tiledImage(String)
        case normalMap(String)
    }

    private var document = MaterialXDocument()
    private var currentNode: CurrentNode?
    private var isInsideStandardSurface = false

    func parse(url: URL) -> MaterialXDocument? {
        guard let parser = XMLParser(contentsOf: url) else {
            return nil
        }

        document = MaterialXDocument()
        currentNode = nil
        isInsideStandardSurface = false
        parser.delegate = self

        return parser.parse() ? document : nil
    }

    func parser(
        _ parser: XMLParser,
        didStartElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?,
        attributes attributeDict: [String: String] = [:]
    ) {
        switch elementName {
        case "tiledimage", "image":
            if let name = attributeDict["name"] {
                currentNode = .tiledImage(name)
            }
        case "normalmap":
            if let name = attributeDict["name"] {
                currentNode = .normalMap(name)
            }
        case "standard_surface", "standard_surface_surfaceshader":
            isInsideStandardSurface = true
        case "output":
            if let name = attributeDict["name"], let nodeName = attributeDict["nodename"] {
                document.outputs[name] = nodeName
            }
        case "input":
            readInput(attributeDict)
        default:
            break
        }
    }

    func parser(
        _ parser: XMLParser,
        didEndElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?
    ) {
        switch elementName {
        case "tiledimage", "image", "normalmap":
            currentNode = nil
        case "standard_surface", "standard_surface_surfaceshader":
            isInsideStandardSurface = false
        default:
            break
        }
    }

    private func readInput(_ attributes: [String: String]) {
        let inputName = attributes["name"]

        switch currentNode {
        case .tiledImage(let nodeName):
            guard let inputName else { return }
            updateImageNode(named: nodeName) { image in
                switch inputName {
                case "file":
                    if let file = attributes["value"], !file.isEmpty {
                        image.file = file
                    }
                case "uvtiling", "uvscale", "scale":
                    if let value = attributes["value"], let scale = Self.parseVector2(value) {
                        image.uvTransform.scale = scale
                    }
                case "uvoffset", "uv_offset", "offset":
                    if let value = attributes["value"], let offset = Self.parseVector2(value) {
                        image.uvTransform.offset = offset
                    }
                default:
                    break
                }
            }
        case .normalMap(let nodeName):
            guard inputName == "in", let imageNode = attributes["nodename"] else { return }
            document.normalMaps[nodeName] = imageNode
        case nil:
            break
        }

        guard isInsideStandardSurface, let inputName else { return }
        let input = MaterialXSurfaceInput(
            value: attributes["value"],
            output: attributes["output"],
            nodeName: attributes["nodename"]
        )
        document.surfaceInputs[inputName, default: []].append(input)
    }

    private func updateImageNode(named nodeName: String, update: (inout MaterialXImageNode) -> Void) {
        var image = document.images[nodeName] ?? MaterialXImageNode(name: nodeName, file: "")
        update(&image)
        document.images[nodeName] = image
    }

    private static func parseVector2(_ value: String) -> Vector2? {
        let components = value
            .split { character in
                character == "," || character == " " || character == "\t" || character == "\n"
            }
            .compactMap { Float($0.trimmingCharacters(in: .whitespacesAndNewlines)) }

        guard components.count >= 2 else { return nil }
        return Vector2(components[0], components[1])
    }
}
