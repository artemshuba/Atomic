import XCTest
import Metal
import MetalKit
@testable import AtomicBase

final class AtomicMaterialAssetLoaderTests: XCTestCase {
    @MainActor
    func testLoadsAtomicMaterialAssetDocument() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicMaterialAssetLoaderTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let materialURL = directory.appendingPathComponent("Oak.amaterial")
        let document = AtomicMaterialAssetDocument(
            color: [0.7, 0.5, 0.3],
            roughness: 0.28,
            metallic: 0.12,
            specularStrength: 0.8,
            emissionColor: [0.1, 0.2, 0.3],
            emissionStrength: 2,
            clearcoat: 0.6,
            clearcoatRoughness: 0.18,
            sheen: 0.35,
            sheenTint: [0.9, 0.7, 0.6],
            sheenRoughness: 0.42,
            anisotropy: 0.65,
            anisotropyRotation: 1.2,
            transmission: 0.4,
            ior: 1.33,
            thickness: 0.2,
            attenuationColor: [0.7, 0.9, 1.0],
            attenuationDistance: 4,
            subsurface: 0.25,
            subsurfaceColor: [0.8, 0.45, 0.35],
            subsurfaceRadius: 0.12,
            isEmissive: true,
            lightingEnabled: false,
            usesVertexColor: true,
            cullMode: .none
        )
        let data = try JSONEncoder().encode(document)
        try data.write(to: materialURL)

        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        let asset = try await registry.load(
            AssetLoadRequest(url: materialURL, requestedKind: .material),
            context: context
        )

        guard case .material(.basic(let descriptor)) = asset else {
            return XCTFail("Expected basic material asset")
        }

        XCTAssertEqual(descriptor.color, Vector3(0.7, 0.5, 0.3))
        XCTAssertEqual(descriptor.roughness, 0.28, accuracy: 0.001)
        XCTAssertEqual(descriptor.metallic, 0.12, accuracy: 0.001)
        XCTAssertEqual(descriptor.specularStrength, 0.8, accuracy: 0.001)
        XCTAssertEqual(descriptor.emissionColor, Vector3(0.1, 0.2, 0.3))
        XCTAssertEqual(descriptor.emissionStrength, 2)
        XCTAssertEqual(descriptor.clearcoat, 0.6)
        XCTAssertEqual(descriptor.clearcoatRoughness, 0.18)
        XCTAssertEqual(descriptor.sheen, 0.35)
        XCTAssertEqual(descriptor.sheenTint, Vector3(0.9, 0.7, 0.6))
        XCTAssertEqual(descriptor.sheenRoughness, 0.42)
        XCTAssertEqual(descriptor.anisotropy, 0.65)
        XCTAssertEqual(descriptor.anisotropyRotation, 1.2)
        XCTAssertEqual(descriptor.transmission, 0.4)
        XCTAssertEqual(descriptor.ior, 1.33)
        XCTAssertEqual(descriptor.thickness, 0.2)
        XCTAssertEqual(descriptor.attenuationColor, Vector3(0.7, 0.9, 1.0))
        XCTAssertEqual(descriptor.attenuationDistance, 4)
        XCTAssertEqual(descriptor.subsurface, 0.25)
        XCTAssertEqual(descriptor.subsurfaceColor, Vector3(0.8, 0.45, 0.35))
        XCTAssertEqual(descriptor.subsurfaceRadius, 0.12)
        XCTAssertTrue(descriptor.isEmissive)
        XCTAssertFalse(descriptor.lightingEnabled)
        XCTAssertTrue(descriptor.usesVertexColor)
        XCTAssertEqual(descriptor.cullMode, .none)
    }

    @MainActor
    func testLoadsTexturedMaterialResolvingTexturePathsRelativeToFile() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicMaterialAssetLoaderTests")
            .appendingPathComponent(UUID().uuidString)
        let materialsDirectory = directory.appendingPathComponent("Materials")
        try FileManager.default.createDirectory(at: materialsDirectory, withIntermediateDirectories: true)
        let materialURL = materialsDirectory.appendingPathComponent("Oak.amaterial")
        let document = AtomicMaterialAssetDocument(
            type: "textured",
            color: [0.6, 0.6, 0.6],
            usesVertexColor: true,
            diffuseTexture: "../Textures/Oak_BaseColor.png",
            roughnessTexture: "../Textures/Oak_Roughness.png",
            emissionTexture: "../Textures/Oak_Emission.png",
            displacementTexture: "../Textures/Oak_Displacement.png"
        )
        try JSONEncoder().encode(document).write(to: materialURL)

        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        let asset = try await registry.load(
            AssetLoadRequest(url: materialURL, requestedKind: .material),
            context: context
        )

        guard case .material(.textured(let descriptor)) = asset else {
            return XCTFail("Expected textured material asset")
        }

        let expectedDiffuse = directory
            .appendingPathComponent("Textures/Oak_BaseColor.png")
            .standardizedFileURL
        XCTAssertEqual(descriptor.diffuseTexture?.url, expectedDiffuse)
        XCTAssertEqual(descriptor.diffuseTexture?.colorEncoding, .sRGB)
        XCTAssertEqual(descriptor.roughnessTexture?.url.lastPathComponent, "Oak_Roughness.png")
        XCTAssertEqual(descriptor.roughnessTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.emissionTexture?.url.lastPathComponent, "Oak_Emission.png")
        XCTAssertEqual(descriptor.emissionTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.displacementTexture?.url.lastPathComponent, "Oak_Displacement.png")
        XCTAssertEqual(descriptor.displacementTexture?.colorEncoding, .linear)
        XCTAssertNil(descriptor.normalTexture)
        XCTAssertEqual(descriptor.color, Vector3(0.6, 0.6, 0.6))
        XCTAssertTrue(descriptor.usesVertexColor)
    }

    func testDecodesOldMaterialDocumentsWithMaterialV2Defaults() throws {
        let data = """
        {
          "version": 1,
          "type": "basic",
          "color": [0.2, 0.3, 0.4],
          "colorEncoding": "sRGB",
          "roughness": 0.5,
          "metallic": 0,
          "specularStrength": 0.5,
          "isEmissive": false,
          "lightingEnabled": true,
          "usesVertexColor": false,
          "cullMode": "back"
        }
        """.data(using: .utf8)!

        let document = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        let asset = try document.makeMaterialAsset()
        guard case .basic(let descriptor) = asset else {
            return XCTFail("Expected basic material")
        }

        XCTAssertEqual(descriptor.emissionColor, Vector3(0, 0, 0))
        XCTAssertEqual(descriptor.emissionStrength, 0)
        XCTAssertEqual(descriptor.clearcoat, 0)
        XCTAssertEqual(descriptor.clearcoatRoughness, 0.1)
        XCTAssertEqual(descriptor.sheen, 0)
        XCTAssertEqual(descriptor.sheenTint, Vector3(1, 1, 1))
        XCTAssertEqual(descriptor.sheenRoughness, 0.5)
        XCTAssertEqual(descriptor.anisotropy, 0)
        XCTAssertEqual(descriptor.anisotropyRotation, 0)
        XCTAssertEqual(descriptor.transmission, 0)
        XCTAssertEqual(descriptor.ior, 1.5)
        XCTAssertEqual(descriptor.thickness, 0)
        XCTAssertEqual(descriptor.attenuationColor, Vector3(1, 1, 1))
        XCTAssertEqual(descriptor.attenuationDistance, .infinity)
        XCTAssertEqual(descriptor.subsurface, 0)
        XCTAssertEqual(descriptor.subsurfaceColor, descriptor.color)
        XCTAssertEqual(descriptor.subsurfaceRadius, 0)
    }

    /// The opaque graph-authoring section (material workflow) round-trips
    /// verbatim through the document without `AtomicBase` parsing it, and its absence is the default.
    func testGraphAuthoringDocumentRoundTrips() throws {
        let graphJSON: JSONValue = .object([
            "formatVersion": .number(1),
            "domainID": .string("material"),
            "libraryVersion": .string("1"),
            "nodes": .array([.object(["id": .string("n1")])])
        ])
        var document = AtomicMaterialAssetDocument(color: [0.5, 0.5, 0.5])
        XCTAssertNil(document.graphDocument)   // default: no graph section

        document.graphDocument = AtomicMaterialAssetDocument.GraphAuthoringDocument(json: graphJSON)
        let data = try JSONEncoder().encode(document)
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        XCTAssertEqual(decoded.graphDocument?.json, graphJSON)   // verbatim round-trip

        // A legacy document with no graph section still decodes (backward compat).
        let legacyData = try JSONEncoder().encode(AtomicMaterialAssetDocument(color: [0.2, 0.2, 0.2]))
        let legacy = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: legacyData)
        XCTAssertNil(legacy.graphDocument)
    }

    /// `codeDocument` (a code material) is opaque like `graphDocument`:
    /// AtomicBase round-trips it verbatim and never renders it.
    func testCodeMaterialDocumentRoundTrips() throws {
        let codeJSON: JSONValue = .object([
            "version": .number(1),
            "entryPoint": .string("f_surface"),
            "source": .string("fragment float4 f_surface() { return 0; }"),
            "parameters": .array([])
        ])
        var document = AtomicMaterialAssetDocument(color: [0.5, 0.5, 0.5])
        XCTAssertNil(document.codeDocument)

        document.codeDocument = AtomicMaterialAssetDocument.GraphAuthoringDocument(json: codeJSON)
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: JSONEncoder().encode(document))
        XCTAssertEqual(decoded.codeDocument?.json, codeJSON)
        XCTAssertNil(decoded.graphDocument)

        let legacyData = try JSONEncoder().encode(AtomicMaterialAssetDocument(color: [0.2, 0.2, 0.2]))
        XCTAssertNil(try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: legacyData).codeDocument)
    }
}

private final class AtomicMaterialStubRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func render(scene: Scene) {}
}
