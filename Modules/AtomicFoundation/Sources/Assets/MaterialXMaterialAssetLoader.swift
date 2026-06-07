import Foundation

public enum MaterialXMaterialAssetLoaderError: Error, Equatable, Sendable {
    case parsingFailed(URL)
    case noSupportedMaterial(URL)
}

public final class MaterialXMaterialAssetLoader: AssetLoader {
    public let supportedFileExtensions: Set<String>

    public init(supportedFileExtensions: Set<String> = ["mtlx"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> EngineAsset {
        let parser = MaterialXDocumentParser()
        guard let document = parser.parse(url: request.url) else {
            throw MaterialXMaterialAssetLoaderError.parsingFailed(request.url)
        }

        guard let material = document.makeMaterialAsset(baseURL: request.url.deletingLastPathComponent()) else {
            throw MaterialXMaterialAssetLoaderError.noSupportedMaterial(request.url)
        }

        return .material(material)
    }
}

private struct MaterialXDocument {
    var images: [String: MaterialXImageNode] = [:]
    var outputs: [String: String] = [:]
    var normalMaps: [String: String] = [:]
    var surfaceInputs: [String: [MaterialXSurfaceInput]] = [:]

    func makeMaterialAsset(baseURL: URL) -> MaterialAsset? {
        let baseColor = textureReference(
            surfaceInputNames: ["base_color"],
            fallbackTokens: ["basecolor", "base_color", "albedo", "diffuse"],
            baseURL: baseURL,
            colorEncoding: .sRGB
        )
        let normal = textureReference(
            surfaceInputNames: ["normal"],
            fallbackTokens: ["normal", "normalmap"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let roughness = textureReference(
            surfaceInputNames: ["specular_roughness", "roughness"],
            fallbackTokens: ["roughness"],
            baseURL: baseURL,
            colorEncoding: .linear
        )
        let metallic = textureReference(
            surfaceInputNames: ["metalness", "metallic"],
            fallbackTokens: ["metalness", "metallic"],
            baseURL: baseURL,
            colorEncoding: .linear
        )

        guard baseColor != nil || normal != nil || roughness != nil || metallic != nil else {
            return nil
        }

        return .textured(TextureMaterialDescriptor(
            color: Vector3(1, 1, 1),
            colorEncoding: .sRGB,
            diffuseTexture: baseColor,
            normalTexture: normal,
            roughnessTexture: roughness,
            metallicTexture: metallic,
            lightingEnabled: true,
            specularStrength: scalarSurfaceInput(["specular"]) ?? 0.5,
            roughness: scalarSurfaceInput(["specular_roughness", "roughness"]),
            metallic: scalarSurfaceInput(["metalness", "metallic"]) ?? 0
        ))
    }

    private func textureReference(
        surfaceInputNames: [String],
        fallbackTokens: [String],
        baseURL: URL,
        colorEncoding: ColorEncoding
    ) -> TextureReference? {
        for inputName in surfaceInputNames {
            for input in surfaceInputs[inputName] ?? [] {
                if let image = imageNode(for: input) {
                    return TextureReference(
                        url: baseURL.appendingPathComponent(image.file).standardizedFileURL,
                        colorEncoding: colorEncoding
                    )
                }
            }
        }

        if let image = imageMatching(tokens: fallbackTokens) {
            return TextureReference(
                url: baseURL.appendingPathComponent(image.file).standardizedFileURL,
                colorEncoding: colorEncoding
            )
        }

        return nil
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
        if let image = images[nodeName] {
            return image
        }

        if let normalInputNode = normalMaps[nodeName], let image = images[normalInputNode] {
            return image
        }

        return nil
    }

    private func imageMatching(tokens: [String]) -> MaterialXImageNode? {
        images.values.first { image in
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
}

private struct MaterialXImageNode {
    var name: String
    var file: String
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
            guard inputName == "file", let file = attributes["value"], !file.isEmpty else { return }
            document.images[nodeName] = MaterialXImageNode(name: nodeName, file: file)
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
}
