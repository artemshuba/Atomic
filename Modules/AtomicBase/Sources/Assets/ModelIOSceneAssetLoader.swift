import CoreGraphics
import CryptoKit
import Foundation
import ModelIO
import simd

/// Errors thrown while importing ModelIO-backed scene files such as `.usdz` or `.obj`.
public enum ModelIOSceneAssetLoaderError: Error, Equatable, LocalizedError, Sendable {
    /// ModelIO does not expose a pre-read dependency containment boundary. Import only trusted models
    /// without a root, or convert in a separately sandboxed importer before loading native assets.
    case referenceContainmentUnsupported(URL)
    case emptyAsset(URL)
    case noSupportedSceneContent(URL)
    case loadFailed(URL, reason: String)
    case unsupportedFileExtension(URL, extension: String)
    case missingPositionAttribute(path: String, meshName: String)
    case invalidVertexBuffer(path: String, meshName: String, attribute: String)
    case unsupportedVertexAttributeFormat(path: String, meshName: String, attribute: String, format: Int)
    case unsupportedGeometryType(path: String, meshName: String, geometryType: Int)
    case unsupportedIndexBitDepth(path: String, meshName: String, bitDepth: UInt)

    /// Human-readable importer failure reason.
    public var errorDescription: String? {
        switch self {
        case .referenceContainmentUnsupported(let url):
            return "ModelIO cannot enforce reference containment for \(url.path). Convert trusted content to native Atomic assets before a contained load."
        case .emptyAsset(let url):
            return "ModelIO asset contains no top-level objects: \(url.path)"
        case .noSupportedSceneContent(let url):
            return "ModelIO asset contains no supported mesh scene content: \(url.path)"
        case .loadFailed(let url, let reason):
            return "ModelIO failed to load asset at \(url.path): \(reason)"
        case .unsupportedFileExtension(let url, let fileExtension):
            return "ModelIO cannot import '.\(fileExtension)' assets: \(url.path)"
        case .missingPositionAttribute(let path, let meshName):
            return "Mesh '\(meshName)' at \(path) has no position vertex attribute."
        case .invalidVertexBuffer(let path, let meshName, let attribute):
            return "Mesh '\(meshName)' at \(path) has an invalid vertex buffer for '\(attribute)'."
        case .unsupportedVertexAttributeFormat(let path, let meshName, let attribute, let format):
            return "Mesh '\(meshName)' at \(path) uses unsupported '\(attribute)' vertex format \(format)."
        case .unsupportedGeometryType(let path, let meshName, let geometryType):
            return "Mesh '\(meshName)' at \(path) uses unsupported geometry type \(geometryType); only triangle submeshes are supported."
        case .unsupportedIndexBitDepth(let path, let meshName, let bitDepth):
            return "Mesh '\(meshName)' at \(path) uses unsupported index bit depth \(bitDepth)."
        }
    }
}

/// Loads ModelIO-backed scene assets into engine-native ``SceneAsset`` data.
///
/// The loader preserves the authored node hierarchy for regular TRS transforms, splits multi-
/// material meshes into child nodes, and maps common PBR material fields into ``MaterialAsset``.
/// Coordinates are imported in the units returned by ModelIO; no implicit unit conversion is
/// applied.
public final class ModelIOSceneAssetLoader: AssetLoader {
    /// Lowercased model file extensions accepted by this loader.
    public let supportedFileExtensions: Set<String>

    /// Creates a ModelIO-backed scene asset loader.
    nonisolated public init(
        supportedFileExtensions: Set<String> = ["usdz", "usd", "usda", "usdc", "obj", "abc", "ply", "stl"]
    ) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    /// Loads a ModelIO-supported model file into immutable scene asset data. Throws
    /// ``ModelIOSceneAssetLoaderError/referenceContainmentUnsupported(_:)`` before import when an
    /// explicit or inherited root is set; ModelIO performs dependency I/O outside this loader.
    /// Import uses the shared serial native preparation queue. Cancellation is cooperative at
    /// boundaries; ModelIO's synchronous importer cannot be interrupted mid-call.
    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        guard try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL) == nil else {
            throw ModelIOSceneAssetLoaderError.referenceContainmentUnsupported(request.url)
        }
        let extensions = supportedFileExtensions
        return try await .scene(NativeAssetPreparation.shared.run {
            try ModelIOSceneAssetLoader(supportedFileExtensions: extensions).loadSceneAsset(at: request.url)
        })
    }

    nonisolated func loadSceneAsset(at url: URL) throws -> SceneAsset {
        try Task.checkCancellation()
        let asset = try makeModelIOAsset(for: url)
        guard asset.count > 0 else {
            throw ModelIOSceneAssetLoaderError.emptyAsset(url)
        }

        return try makeSceneAsset(from: asset, sourceURL: url)
    }

    nonisolated func makeSceneAsset(from asset: MDLAsset, sourceURL: URL) throws -> SceneAsset {
        let rootContext = ModelIOSceneImportContext(sourceURL: sourceURL.standardizedFileURL)
        var nodes: [SceneNodeAsset] = []
        nodes.reserveCapacity(asset.count)

        for index in 0..<asset.count {
            try Task.checkCancellation()
            let object = asset.object(at: index)
            if let node = try makeSceneNode(
                from: object,
                path: "objects[\(index)]",
                fallbackName: "Object \(index)",
                context: rootContext
            ) {
                nodes.append(node)
            }
        }

        guard nodes.contains(where: { $0.containsSceneContent }) else {
            throw ModelIOSceneAssetLoaderError.noSupportedSceneContent(sourceURL)
        }

        return SceneAsset(nodes: nodes)
    }

    /// Converts a bottom-left-origin texture coordinate (ModelIO/USD/OBJ) to Atomic's top-left origin.
    /// Only `v` changes; tiling outside `0...1` is preserved because `1 - v` keeps the fractional period.
    nonisolated static func flippedTextureCoordinate(_ uv: Vector2) -> Vector2 {
        Vector2(uv.x, 1 - uv.y)
    }

    nonisolated private func makeModelIOAsset(for url: URL) throws -> MDLAsset {
        let fileExtension = url.pathExtension.lowercased()
        guard MDLAsset.canImportFileExtension(fileExtension) else {
            throw ModelIOSceneAssetLoaderError.unsupportedFileExtension(url, extension: fileExtension)
        }

        var error: NSError?
        let asset = MDLAsset(
            url: url,
            vertexDescriptor: nil,
            bufferAllocator: nil,
            preserveTopology: false,
            error: &error
        )
        if let error {
            throw ModelIOSceneAssetLoaderError.loadFailed(url, reason: Self.modelIOErrorReason(error))
        }

        return asset
    }

    nonisolated private static func modelIOErrorReason(_ error: NSError) -> String {
        if let mdlReason = error.userInfo["MDLErrorKey"] {
            return String(describing: mdlReason)
        }
        let description = error.localizedDescription
        return description == "(null)" ? "unknown ModelIO error" : description
    }

    nonisolated private func makeSceneNode(
        from object: MDLObject,
        path: String,
        fallbackName: String,
        context: ModelIOSceneImportContext
    ) throws -> SceneNodeAsset? {
        let name = object.name.isEmpty ? fallbackName : object.name
        let transform = ModelIOSceneTransform(object: object)
        var children = try object.children.objects.enumerated().compactMap { index, child in
            try makeSceneNode(
                from: child,
                path: "\(path).children[\(index)]",
                fallbackName: "\(name) Child \(index)",
                context: context
            )
        }

        if let mesh = object as? MDLMesh {
            let meshEntries = try makeMeshEntries(from: mesh, path: path, name: name, context: context)
            switch meshEntries.count {
            case 0:
                break
            case 1:
                let entry = meshEntries[0]
                return SceneNodeAsset(
                    name: name,
                    position: transform.position,
                    rotation: transform.rotation,
                    scale: transform.scale,
                    mesh: entry.mesh,
                    material: entry.material,
                    children: children
                )
            default:
                children.insert(
                    contentsOf: meshEntries.enumerated().map { index, entry in
                        SceneNodeAsset(
                            name: entry.name.isEmpty ? "\(name) Submesh \(index)" : entry.name,
                            mesh: entry.mesh,
                            material: entry.material
                        )
                    },
                    at: 0
                )
            }
        }

        if children.isEmpty && object.children.count == 0 && !(object is MDLMesh) {
            return nil
        }

        return SceneNodeAsset(
            name: name,
            position: transform.position,
            rotation: transform.rotation,
            scale: transform.scale,
            children: children
        )
    }

    nonisolated private func makeMeshEntries(
        from mesh: MDLMesh,
        path: String,
        name: String,
        context: ModelIOSceneImportContext
    ) throws -> [ModelIOMeshEntry] {
        let vertices = try makeVertices(from: mesh, path: path, meshName: name)
        guard !vertices.isEmpty, let submeshes = mesh.submeshes, submeshes.count > 0 else {
            return []
        }

        var entries: [ModelIOMeshEntry] = []
        entries.reserveCapacity(submeshes.count)

        for index in 0..<submeshes.count {
            guard let submesh = submeshes[index] as? MDLSubmesh else {
                continue
            }

            let submeshPath = "\(path).submeshes[\(index)]"
            guard submesh.geometryType == .triangles else {
                throw ModelIOSceneAssetLoaderError.unsupportedGeometryType(
                    path: submeshPath,
                    meshName: name,
                    geometryType: Int(submesh.geometryType.rawValue)
                )
            }

            let indices = try makeIndices(from: submesh, path: submeshPath, meshName: name)
            let geometry = submeshes.count > 1
                ? compactVertices(vertices, referencedBy: indices)
                : (vertices: vertices, indices: indices)
            let meshID = context.meshID(path: submeshPath)
            let submeshName = submesh.name.isEmpty ? "\(name) Submesh \(index)" : submesh.name
            entries.append(ModelIOMeshEntry(
                name: submeshName,
                mesh: MeshAsset(id: meshID, vertices: geometry.vertices, indices: geometry.indices),
                material: makeMaterialAsset(from: submesh.material, baseURL: context.sourceURL.deletingLastPathComponent())
            ))
        }

        return entries
    }

    /// Restricts a shared ModelIO vertex buffer to the vertices one submesh references and remaps
    /// its indices, preserving triangle order and first-use vertex order.
    ///
    /// ModelIO keeps one vertex buffer per `MDLMesh` and one index buffer per material submesh.
    /// Handing the whole buffer to every split `MeshAsset` multiplied mesh memory by the submesh
    /// count: a 25-material, 787k-vertex model imported as 19.7M vertices (~1 GB of `.amesh`
    /// payload) before this compaction. Indices outside the buffer pass through unchanged so the
    /// existing downstream validation still reports them.
    nonisolated private func compactVertices(
        _ vertices: [Vertex],
        referencedBy indices: [UInt32]
    ) -> (vertices: [Vertex], indices: [UInt32]) {
        var remap = [UInt32](repeating: UInt32.max, count: vertices.count)
        var compacted: [Vertex] = []
        compacted.reserveCapacity(min(indices.count, vertices.count))
        var remappedIndices: [UInt32] = []
        remappedIndices.reserveCapacity(indices.count)

        for index in indices {
            let source = Int(index)
            guard source < vertices.count else {
                remappedIndices.append(index)
                continue
            }
            if remap[source] == UInt32.max {
                remap[source] = UInt32(compacted.count)
                compacted.append(vertices[source])
            }
            remappedIndices.append(remap[source])
        }

        return (compacted, remappedIndices)
    }

    nonisolated private func makeVertices(from mesh: MDLMesh, path: String, meshName: String) throws -> [Vertex] {
        guard let positionReader = try ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: [MDLVertexAttributePosition],
            required: true
        ) else {
            throw ModelIOSceneAssetLoaderError.missingPositionAttribute(path: path, meshName: meshName)
        }

        let normalReader = try ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: [MDLVertexAttributeNormal],
            required: false
        )
        let uvReader = try ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: [MDLVertexAttributeTextureCoordinate],
            required: false
        )
        // Second UV set (baked-lighting layers). Importers express it either as a repeated
        // `MDLVertexAttributeTextureCoordinate` or under a source-format name, so both are accepted.
        let secondaryUVReader = try ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: [MDLVertexAttributeTextureCoordinate],
            occurrenceIndex: 1,
            required: false
        ) ?? ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: ModelIOVertexAttributeReader.secondaryUVAttributeNames,
            required: false
        )

        // Authored tangents, with the bitangent's side from the
        // tangent's fourth component or, failing that, from a bitangent attribute.
        let tangentReader = try ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: [MDLVertexAttributeTangent],
            required: false
        )
        let bitangentReader = try ModelIOVertexAttributeReader(
            mesh: mesh,
            meshName: meshName,
            path: path,
            acceptedNames: [MDLVertexAttributeBitangent],
            required: false
        )

        var vertices: [Vertex] = []
        vertices.reserveCapacity(mesh.vertexCount)

        for vertexIndex in 0..<mesh.vertexCount {
            let position = try positionReader.vector3(at: vertexIndex)
            let normal = try normalReader?.vector3(at: vertexIndex).normalized() ?? Vector3(0, 1, 0)
            // ModelIO formats (USD `st`, OBJ `vt`, Alembic) place texture-coordinate (0, 0) at the
            // bottom-left of the image, while Atomic samples textures as loaded by Metal, with row 0
            // (the top of the image) at v = 0. Flip v on import so authored textures appear upright
            // instead of vertically mirrored (an asymmetric atlas would otherwise sample its wrong half).
            let uv = Self.flippedTextureCoordinate(try uvReader?.vector2(at: vertexIndex) ?? .zero)
            let uv1 = Self.flippedTextureCoordinate(try secondaryUVReader?.vector2(at: vertexIndex) ?? .zero)
            let tangent = try Self.importedTangent(
                at: vertexIndex, normal: normal, tangents: tangentReader, bitangents: bitangentReader)
            vertices.append(
                Vertex(position: position, color: Vector3(1, 1, 1), normal: normal, uv: uv, uv1: uv1, tangent: tangent)
            )
        }

        return vertices
    }

    /// One vertex's tangent in Atomic's UV space. The import flips v (``flippedTextureCoordinate(_:)``),
    /// which turns the bitangent along +v round, so the file's sign is negated.
    nonisolated private static func importedTangent(
        at index: Int,
        normal: Vector3,
        tangents: ModelIOVertexAttributeReader?,
        bitangents: ModelIOVertexAttributeReader?
    ) throws -> VertexTangent {
        guard let tangents else { return .none }

        let (direction, fourth) = try tangents.vector3AndFourth(at: index)
        var sign: Float = 1
        if let fourth, fourth != 0 {
            sign = fourth < 0 ? -1 : 1
        } else if let bitangent = try bitangents?.vector3(at: index) {
            sign = Vector3.dot(Vector3.cross(normal, direction), bitangent) < 0 ? -1 : 1
        }

        return VertexTangent(direction, bitangentSign: -sign)
    }

    nonisolated private func makeIndices(from submesh: MDLSubmesh, path: String, meshName: String) throws -> [UInt32] {
        guard submesh.indexCount > 0 else {
            return []
        }

        let map = submesh.indexBuffer.map()
        let baseAddress = map.bytes
        var indices: [UInt32] = []
        indices.reserveCapacity(submesh.indexCount)

        switch submesh.indexType {
        case .uInt8:
            let pointer = baseAddress.assumingMemoryBound(to: UInt8.self)
            for index in 0..<submesh.indexCount {
                indices.append(UInt32(pointer[index]))
            }
        case .uInt16:
            let pointer = baseAddress.assumingMemoryBound(to: UInt16.self)
            for index in 0..<submesh.indexCount {
                indices.append(UInt32(pointer[index]))
            }
        case .uInt32:
            let pointer = baseAddress.assumingMemoryBound(to: UInt32.self)
            for index in 0..<submesh.indexCount {
                indices.append(pointer[index])
            }
        case .invalid:
            throw ModelIOSceneAssetLoaderError.unsupportedIndexBitDepth(
                path: path,
                meshName: meshName,
                bitDepth: UInt(submesh.indexType.rawValue)
            )
        @unknown default:
            throw ModelIOSceneAssetLoaderError.unsupportedIndexBitDepth(
                path: path,
                meshName: meshName,
                bitDepth: UInt(submesh.indexType.rawValue)
            )
        }

        return indices
    }

    nonisolated private func makeMaterialAsset(from material: MDLMaterial?, baseURL: URL) -> MaterialAsset? {
        guard let material else {
            return nil
        }

        let baseColor = materialColor(material, semantic: .baseColor) ?? Vector3(1, 1, 1)
        let roughness = materialScalar(material, semantics: [.roughness]) ?? 0.5
        let metallic = materialScalar(material, semantics: [.metallic]) ?? 0
        let specular = materialSpecularStrength(material) ?? 0.5
        let clearcoat = materialScalar(material, semantics: [.clearcoat]) ?? 0
        let clearcoatGloss = materialScalar(material, semantics: [.clearcoatGloss])
        let clearcoatRoughness = clearcoatGloss.map { max(0, min(1, 1 - $0)) } ?? 0.1
        let sheen = materialScalar(material, semantics: [.sheen]) ?? 0
        let sheenTint = materialColor(material, semantic: .sheenTint)
            ?? materialScalar(material, semantics: [.sheenTint]).map { mix(Vector3(1, 1, 1), baseColor, max(0, min(1, $0))) }
            ?? Vector3(1, 1, 1)
        let anisotropy = materialScalar(material, semantics: [.anisotropic]) ?? 0
        let anisotropyRotation = (materialScalar(material, semantics: [.anisotropicRotation]) ?? 0) * 2 * Float.pi
        // `.opacity` carries two very different authoring intents and ModelIO flattens both onto one
        // property. A *scalar* opacity is uniform see-through glass and keeps its existing mapping to
        // transmission. A *texture-valued* opacity is an alpha mask (glTF `alphaMode: MASK`, USD
        // `opacityThreshold`), which must cut out rather than blend.
        let opacity = materialScalar(material, semantics: [.opacity])
        let opacityMask = materialTexture(material, semantic: .opacity, baseURL: baseURL, colorEncoding: .linear)
        let transmission = opacity.map { 1 - max(0, min(1, $0)) } ?? 0
        let ior = materialScalar(material, semantics: [.materialIndexOfRefraction]) ?? 1.5
        let subsurface = materialScalar(material, semantics: [.subsurface]) ?? 0
        let importedEmissionColor = materialColor(material, semantic: .emission)
        let emissionColor = importedEmissionColor ?? Vector3(0, 0, 0)
        let emissionStrength: Float = importedEmissionColor == nil ? 0 : 1
        let baseColorTexture = materialTexture(material, semantic: .baseColor, baseURL: baseURL, colorEncoding: .sRGB)
        // ModelIO exposes neither `opacityThreshold`/`alphaCutoff` nor the mesh's `doubleSided` flag
        // (verified against a Blender-authored USD: `propertyNamed("opacityThreshold")` is nil and
        // `MDLObject` is not KVC-compliant for `doubleSided`), so both are inferred from the presence
        // of a mask: the cutoff takes the glTF/USD default of 0.5, and the material becomes two-sided
        // because masked geometry is authored as thin cards — foliage, chains, grilles — which read as
        // half-missing under back-face culling. Set the cull mode explicitly afterwards to override.
        let opacityThreshold: Float = opacityMask != nil ? Self.defaultAlphaCutoff : 0
        let cullMode: MaterialCullMode = opacityMask != nil ? .none : .back
        // When the mask is the base-colour file itself — the ordinary case, since both come from the
        // same PNG's RGB and A — no separate map is bound and the cutout reads base-colour alpha.
        let opacityTexture = opacityMask.flatMap { mask -> TextureReference? in
            mask.url == baseColorTexture?.url ? nil : mask
        }
        let specularTexture = materialTexture(material, semantic: .specular, baseURL: baseURL, colorEncoding: .linear)
        let normalTexture = materialTexture(material, semantic: .tangentSpaceNormal, baseURL: baseURL, colorEncoding: .linear)
        let roughnessTexture = materialTexture(material, semantic: .roughness, baseURL: baseURL, colorEncoding: .linear)
        let metallicTexture = materialTexture(material, semantic: .metallic, baseURL: baseURL, colorEncoding: .linear)
        let ambientOcclusionTexture = materialTexture(material, semantic: .ambientOcclusion, baseURL: baseURL, colorEncoding: .linear)
        let emissionTexture = materialTexture(material, semantic: .emission, baseURL: baseURL, colorEncoding: .linear)
        let displacementTexture = materialTexture(material, semantic: .displacement, baseURL: baseURL, colorEncoding: .linear)

        if baseColorTexture != nil ||
            specularTexture != nil ||
            normalTexture != nil ||
            roughnessTexture != nil ||
            metallicTexture != nil ||
            ambientOcclusionTexture != nil ||
            emissionTexture != nil ||
            displacementTexture != nil ||
            opacityTexture != nil {
            var descriptor = TextureMaterialDescriptor(
                color: baseColor,
                colorEncoding: .sRGB,
                diffuseTexture: baseColorTexture,
                specularTexture: specularTexture,
                normalTexture: normalTexture,
                roughnessTexture: roughnessTexture,
                metallicTexture: metallicTexture,
                ambientOcclusionTexture: ambientOcclusionTexture,
                emissionTexture: emissionTexture,
                displacementTexture: displacementTexture,
                opacityTexture: opacityTexture,
                lightingEnabled: true,
                specularStrength: specular,
                roughness: roughness,
                metallic: metallic,
                emissionColor: emissionColor,
                emissionStrength: emissionStrength,
                clearcoat: clearcoat,
                clearcoatRoughness: clearcoatRoughness,
                sheen: sheen,
                sheenTint: sheenTint,
                sheenRoughness: roughness,
                anisotropy: anisotropy,
                anisotropyRotation: anisotropyRotation,
                transmission: transmission,
                ior: ior,
                subsurface: subsurface,
                opacityThreshold: opacityThreshold,
                cullMode: cullMode
            )
            adoptPackedRoughnessMetallic(in: &descriptor)
            return .textured(descriptor)
        }

        return .basic(BasicMaterialDescriptor(
            color: baseColor,
            colorEncoding: .sRGB,
            lightingEnabled: true,
            specularStrength: specular,
            roughness: roughness,
            metallic: metallic,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: roughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            subsurface: subsurface,
            opacityThreshold: opacityThreshold,
            cullMode: cullMode
        ))
    }

    /// Cutoff assumed for an imported alpha mask. ModelIO does not surface the authored
    /// `opacityThreshold` / `alphaCutoff`, and both glTF and `UsdPreviewSurface` default to `0.5`.
    nonisolated static let defaultAlphaCutoff: Float = 0.5

    nonisolated private func materialScalar(_ material: MDLMaterial, semantics: [MDLMaterialSemantic]) -> Float? {
        for semantic in semantics {
            guard let property = material.property(with: semantic) else {
                continue
            }
            switch property.type {
            case .float:
                return property.floatValue
            case .color:
                return materialColor(property).map { ($0.x + $0.y + $0.z) / 3 }
            default:
                continue
            }
        }

        return nil
    }

    nonisolated private func mix(_ a: Vector3, _ b: Vector3, _ t: Float) -> Vector3 {
        a * (1 - t) + b * t
    }

    nonisolated private func materialColor(_ material: MDLMaterial, semantic: MDLMaterialSemantic) -> Vector3? {
        guard let property = material.property(with: semantic), property.type == .color else {
            return nil
        }

        return materialColor(property)
    }

    nonisolated private func materialColor(_ property: MDLMaterialProperty) -> Vector3? {
        guard let color = property.color else {
            return nil
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)
        let resolvedColor = colorSpace.flatMap { color.converted(to: $0, intent: .defaultIntent, options: nil) } ?? color
        guard let components = resolvedColor.components else {
            return nil
        }

        switch components.count {
        case 0:
            return nil
        case 1:
            return Vector3(Float(components[0]), Float(components[0]), Float(components[0]))
        default:
            return Vector3(Float(components[0]), Float(components[1]), Float(components[2]))
        }
    }

    /// Specular strength as authored, or `nil` when ModelIO only carries its default.
    ///
    /// ModelIO materialises the `.specular` semantic on every USD material as a `.float` `0` when the
    /// stage does not author one (`UsdPreviewSurface` has no scalar specular input at all), so a zero
    /// float is ModelIO's placeholder rather than an authored "no specular"; reading it literally
    /// removed every dielectric reflection from USD imports. Authored values arrive as a positive
    /// float or as a color (OBJ `Ks`, USD `specularColor`) and are honoured.
    nonisolated private func materialSpecularStrength(_ material: MDLMaterial) -> Float? {
        guard let property = material.property(with: .specular) else {
            return nil
        }
        switch property.type {
        case .float:
            return property.floatValue > 0 ? property.floatValue : nil
        case .color:
            return materialColor(property).map { ($0.x + $0.y + $0.z) / 3 }
        default:
            return nil
        }
    }

    /// Routes a metallic-roughness texture shared by both slots through the packed ORM slot.
    ///
    /// USD (and glTF via Blender/ModelIO) packs roughness in G and metallic in B of one image and
    /// selects channels in the shader network; ModelIO drops that selection and reports the same
    /// file for both semantics. The separate `roughnessTexture`/`metallicTexture` slots sample `.r`,
    /// which for such textures is an empty (or occlusion) channel — every surface rendered at the
    /// minimum roughness. The ORM slot reads G/B correctly; occlusion strength is zeroed unless the
    /// material authored its own occlusion, because R is not an authored AO map here.
    nonisolated private func adoptPackedRoughnessMetallic(in descriptor: inout TextureMaterialDescriptor) {
        guard let roughness = descriptor.roughnessTexture,
              let metallic = descriptor.metallicTexture,
              let roughnessURL = roughness.fileURL,
              roughnessURL == metallic.fileURL,
              descriptor.occlusionRoughnessMetallicTexture == nil else {
            return
        }
        descriptor.occlusionRoughnessMetallicTexture = TextureReference.file(roughnessURL, colorEncoding: .linear)
        descriptor.roughnessTexture = nil
        descriptor.metallicTexture = nil
        if descriptor.ambientOcclusionTexture == nil {
            descriptor.textureFactors.ambientOcclusionStrength = 0
        }
    }

    /// Resolves a ModelIO string texture reference. For stages loaded from disk ModelIO has already
    /// resolved `inputs:file` against the layer and reports an absolute path (or a `file:` URL);
    /// appending that to the model's folder produced `<folder>/Users/...` and lost every texture.
    /// Only genuinely relative strings are anchored at the model's directory.
    nonisolated private func resolveTexturePath(_ path: String, baseURL: URL) -> URL {
        if let fileURL = URL(string: path), fileURL.isFileURL {
            return fileURL
        }
        if path.hasPrefix("/") {
            return URL(fileURLWithPath: path)
        }
        return baseURL.appendingPathComponent(path)
    }

    nonisolated private func materialTexture(
        _ material: MDLMaterial,
        semantic: MDLMaterialSemantic,
        baseURL: URL,
        colorEncoding: ColorEncoding
    ) -> TextureReference? {
        guard let property = material.property(with: semantic) else {
            return nil
        }

        let url: URL?
        switch property.type {
        case .URL:
            url = property.urlValue
        case .string:
            url = property.stringValue.map { resolveTexturePath($0, baseURL: baseURL) }
        case .texture:
            url = nil
        default:
            url = nil
        }

        guard let url else {
            return nil
        }

        return TextureReference.file(url.standardizedFileURL, colorEncoding: colorEncoding)
    }
}

/// Background-safe ModelIO scene importer for URL-backed model formats.
///
/// This is the value-first counterpart to ``ModelIOSceneAssetLoader``. It imports ModelIO-supported
/// model files into immutable ``SceneBuildProduct`` data without touching renderer/editor state.
public final class ModelIOSceneBuildProductLoader: SceneBuildProductLoader, @unchecked Sendable {
    /// Lowercased model file extensions accepted by this loader.
    public let supportedFileExtensions: Set<String>

    /// Creates a value-first ModelIO importer.
    public init(
        supportedFileExtensions: Set<String> = ["usdz", "usd", "usda", "usdc", "obj", "abc", "ply", "stl"]
    ) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    /// Imports one URL-backed ModelIO scene into a background-safe scene-build product. Explicit or
    /// inherited containment roots fail before import because opaque ModelIO dependency I/O cannot
    /// enforce this policy; convert trusted content to native assets for contained loading.
    /// Import shares the bounded native preparation queue with legacy loads. Cancellation is checked
    /// around the synchronous importer; it cannot be interrupted mid-call.
    public func loadSceneBuildProduct(
        _ request: SceneBuildProductLoadRequest,
        reporter: SceneBuildProgressReporter
    ) async throws -> SceneBuildProduct {
        guard try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL) == nil else {
            throw ModelIOSceneAssetLoaderError.referenceContainmentUnsupported(request.url)
        }
        reporter.report(SceneBuildProgress(phase: .reading, message: request.url.lastPathComponent))
        reporter.report(SceneBuildProgress(phase: .importingAssets, message: "Importing ModelIO scene"))
        let extensions = supportedFileExtensions
        let sceneAsset = try await NativeAssetPreparation.shared.run {
            try ModelIOSceneAssetLoader(supportedFileExtensions: extensions).loadSceneAsset(at: request.url)
        }
        let totalUnits = sceneAsset.modelIOBuildUnitCount
        reporter.report(SceneBuildProgress(
            phase: .readyToCommit,
            completedUnitCount: totalUnits,
            totalUnitCount: totalUnits,
            message: "ModelIO scene build product ready"
        ))
        return SceneBuildProduct(sceneAsset: sceneAsset, sourceURL: request.url)
    }
}

private extension SceneAsset {
    var modelIOBuildUnitCount: Int {
        nodes.reduce(0) { $0 + $1.modelIOCountIncludingDescendants }
            + meshes.count
            + lights.count
            + cameras.count
    }
}

private extension SceneNodeAsset {
    var modelIOCountIncludingDescendants: Int {
        1 + children.reduce(0) { $0 + $1.modelIOCountIncludingDescendants }
    }
}

private struct ModelIOSceneImportContext {
    var sourceURL: URL

    func meshID(path: String) -> UUID {
        let key = "\(sourceURL.path)|\(path)"
        let digest = SHA256.hash(data: Data(key.utf8))
        var bytes = Array(digest.prefix(16))
        bytes[6] = (bytes[6] & 0x0F) | 0x50
        bytes[8] = (bytes[8] & 0x3F) | 0x80
        return UUID(uuid: (
            bytes[0], bytes[1], bytes[2], bytes[3],
            bytes[4], bytes[5], bytes[6], bytes[7],
            bytes[8], bytes[9], bytes[10], bytes[11],
            bytes[12], bytes[13], bytes[14], bytes[15]
        ))
    }
}

private struct ModelIOMeshEntry {
    var name: String
    var mesh: MeshAsset
    var material: MaterialAsset?
}

private struct ModelIOSceneTransform {
    var position: Vector3
    var rotation: Vector3
    var scale: Vector3

    init(object: MDLObject) {
        if let transform = object.transform as? MDLTransform {
            position = Vector3(transform.translation.x, transform.translation.y, transform.translation.z)
            rotation = Vector3(transform.rotation.x, transform.rotation.y, transform.rotation.z)
            scale = Vector3(transform.scale.x, transform.scale.y, transform.scale.z)
        } else if let transform = object.transform, let localTransform = transform.localTransform?(atTime: 0) {
            self = Self(matrix: localTransform)
        } else {
            position = .zero
            rotation = .zero
            scale = Vector3(1, 1, 1)
        }
    }

    private init(matrix: simd_float4x4) {
        let xAxis = SIMD3<Float>(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z)
        let yAxis = SIMD3<Float>(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z)
        let zAxis = SIMD3<Float>(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z)
        let xScale = simd_length(xAxis)
        let yScale = simd_length(yAxis)
        let zScale = simd_length(zAxis)
        let safeX = xScale > 0 ? xAxis / xScale : SIMD3<Float>(1, 0, 0)
        let safeY = yScale > 0 ? yAxis / yScale : SIMD3<Float>(0, 1, 0)
        let safeZ = zScale > 0 ? zAxis / zScale : SIMD3<Float>(0, 0, 1)

        let pitch = asin(max(-1, min(1, -safeZ.y)))
        let yaw = atan2(safeZ.x, safeZ.z)
        let roll = atan2(safeX.y, safeY.y)

        position = Vector3(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z)
        rotation = Vector3(pitch, yaw, roll)
        scale = Vector3(xScale, yScale, zScale)
    }
}

private struct ModelIOVertexAttributeReader {
    private let map: MDLMeshBufferMap
    private let baseAddress: UnsafeRawPointer
    private let stride: Int
    private let offset: Int
    private let format: MDLVertexFormat
    private let attributeName: String
    private let meshName: String
    private let path: String

    /// Binds one vertex attribute for reading.
    ///
    /// - Parameters:
    ///   - acceptedNames: Attribute names that identify this channel. A second UV set has no single
    ///     canonical ModelIO name — importers emit either a repeated `MDLVertexAttributeTextureCoordinate`
    ///     or a source-format name such as `TEXCOORD_1` — so the caller passes the whole accepted set.
    ///   - occurrenceIndex: Which match to bind, in vertex-descriptor order. `1` picks the *second*
    ///     texture-coordinate attribute, which is how repeated-name descriptors express UV1.
    init?(
        mesh: MDLMesh,
        meshName: String,
        path: String,
        acceptedNames: Set<String>,
        occurrenceIndex: Int = 0,
        required: Bool
    ) throws {
        let attributeName = acceptedNames.sorted().joined(separator: "|")
        let descriptor = mesh.vertexDescriptor
        let matches = descriptor.attributes
            .compactMap { $0 as? MDLVertexAttribute }
            .filter { acceptedNames.contains($0.name) && $0.format != .invalid }
        guard occurrenceIndex < matches.count else {
            if required {
                throw ModelIOSceneAssetLoaderError.missingPositionAttribute(path: path, meshName: meshName)
            }
            return nil
        }
        let attribute = matches[occurrenceIndex]

        guard attribute.bufferIndex < mesh.vertexBuffers.count,
              let layout = descriptor.layouts[attribute.bufferIndex] as? MDLVertexBufferLayout else {
            throw ModelIOSceneAssetLoaderError.invalidVertexBuffer(
                path: path,
                meshName: meshName,
                attribute: attributeName
            )
        }

        guard Self.supportedFormats.contains(attribute.format) else {
            throw ModelIOSceneAssetLoaderError.unsupportedVertexAttributeFormat(
                path: path,
                meshName: meshName,
                attribute: attributeName,
                format: Int(attribute.format.rawValue)
            )
        }

        let buffer = mesh.vertexBuffers[attribute.bufferIndex]
        let stride = layout.stride > 0 ? layout.stride : Self.byteCount(for: attribute.format)
        let endByte = attribute.offset + max(0, mesh.vertexCount - 1) * stride + Self.byteCount(for: attribute.format)
        guard stride > 0, endByte <= buffer.length else {
            throw ModelIOSceneAssetLoaderError.invalidVertexBuffer(
                path: path,
                meshName: meshName,
                attribute: attributeName
            )
        }

        let map = buffer.map()
        self.map = map
        self.baseAddress = UnsafeRawPointer(map.bytes)
        self.stride = stride
        self.offset = attribute.offset
        self.format = attribute.format
        self.attributeName = attributeName
        self.meshName = meshName
        self.path = path
    }

    func vector2(at index: Int) throws -> Vector2 {
        let components = try readFloatComponents(at: index, minimumCount: 2)
        return Vector2(components[0], components[1])
    }

    func vector3(at index: Int) throws -> Vector3 {
        let components = try readFloatComponents(at: index, minimumCount: 3)
        return Vector3(components[0], components[1], components[2])
    }

    /// The first three components, and the fourth when the attribute has one.
    func vector3AndFourth(at index: Int) throws -> (Vector3, Float?) {
        let count = Self.componentCount(for: format)
        let components = try readFloatComponents(at: index, minimumCount: count >= 4 ? 4 : 3)
        return (Vector3(components[0], components[1], components[2]), count >= 4 ? components[3] : nil)
    }

    private func readFloatComponents(at index: Int, minimumCount: Int) throws -> [Float] {
        guard Self.componentCount(for: format) >= minimumCount else {
            throw ModelIOSceneAssetLoaderError.unsupportedVertexAttributeFormat(
                path: path,
                meshName: meshName,
                attribute: attributeName,
                format: Int(format.rawValue)
            )
        }

        let pointer = baseAddress
            .advanced(by: index * stride + offset)
            .assumingMemoryBound(to: Float.self)
        return (0..<minimumCount).map { pointer[$0] }
    }

    /// Names importers use for a second UV set when the vertex descriptor does not simply repeat
    /// `MDLVertexAttributeTextureCoordinate`. Checked only after the repeated-name lookup fails.
    static let secondaryUVAttributeNames: Set<String> = [
        "textureCoordinate1",
        "TEXCOORD_1",
        "st1",
        "uv1",
        "map1"
    ]

    private static let supportedFormats: Set<MDLVertexFormat> = [
        .float,
        .float2,
        .float3,
        .float4
    ]

    private static func componentCount(for format: MDLVertexFormat) -> Int {
        switch format {
        case .float: return 1
        case .float2: return 2
        case .float3: return 3
        case .float4: return 4
        default: return 0
        }
    }

    private static func byteCount(for format: MDLVertexFormat) -> Int {
        componentCount(for: format) * MemoryLayout<Float>.stride
    }
}

private extension SceneNodeAsset {
    var containsSceneContent: Bool {
        mesh != nil || camera != nil || light != nil || children.contains(where: \.containsSceneContent)
    }
}
