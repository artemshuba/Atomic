import Foundation
import XCTest
@testable import AtomicBase

/// Class-level guards for material serialization, so a future material field can't be silently dropped
/// by one of the mapping layers (the way the lightmap texture was).
final class MaterialSerializationGuardTests: XCTestCase {
    /// Tripwire: adding/removing a field on `AtomicMaterialAssetDocument` fails this. A new *rendered*
    /// field must be wired through ALL of: the document's `init` + Codable, `makeMaterialAsset` (->
    /// MaterialDescriptor -> live material), the editor `EditorSceneSerializer` (HSceneTexturedMaterial
    /// write) + `AtomicSceneAssetLoader` (read), and the round-trip checks below. Then update this count.
    ///
    /// Exempt from the descriptor/scene wiring: `graphDocument` and `codeDocument` are **opaque authoring**
    /// sections (material workflow, material library) that AtomicBase round-trips verbatim and never
    /// renders — they only need `init` + Codable (asserted by
    /// `AtomicMaterialAssetLoaderTests.testGraphAuthoringDocumentRoundTrips` and
    /// `testCodeMaterialDocumentRoundTrips`), not a material-descriptor or `.ascene` mapping.
    func testMaterialDocumentFieldCountTripwire() {
        XCTAssertEqual(
            Mirror(reflecting: AtomicMaterialAssetDocument()).children.count, 46,
            "AtomicMaterialAssetDocument field count changed — see the wiring checklist above")
    }

    /// The document round-trips through JSON (synthesized Codable) without losing fields.
    func testMaterialDocumentJSONRoundTrip() throws {
        let original = AtomicMaterialAssetDocument(
            type: "textured",
            color: [0.2, 0.4, 0.6],
            roughness: 0.3,
            metallic: 0.7,
            diffuseTexture: "albedo.png",
            normalTexture: "normal.png",
            emissionTexture: "emit.png",
            lightmapTexture: "lightmap.png")
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(AtomicMaterialAssetDocument.self, from: data)
        XCTAssertEqual(decoded, original)
    }

    /// The document -> live material mapping carries every texture channel — the exact path that dropped
    /// the lightmap. A new texture channel added to the document but not mapped here fails this.
    func testTexturedDocumentMapsAllTextureChannels() throws {
        let document = AtomicMaterialAssetDocument(
            type: "textured",
            diffuseTexture: "albedo.png",
            specularTexture: "spec.png",
            normalTexture: "normal.png",
            roughnessTexture: "rough.png",
            metallicTexture: "metal.png",
            ambientOcclusionTexture: "ao.png",
            occlusionRoughnessMetallicTexture: "orm.png",
            emissionTexture: "emit.png",
            lightmapTexture: "lightmap.png",
            displacementTexture: "disp.png",
            opacityTexture: "opacity.png",
            subsurfaceTexture: "subsurface.png")
        let material = try document.makeMaterial(
            baseURL: URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true))
        let textured = try XCTUnwrap(material as? TextureMaterial)

        XCTAssertNotNil(textured.diffuseTexture)
        XCTAssertNotNil(textured.specularTexture)
        XCTAssertNotNil(textured.normalTexture)
        XCTAssertNotNil(textured.roughnessTexture)
        XCTAssertNotNil(textured.metallicTexture)
        XCTAssertNotNil(textured.ambientOcclusionTexture)
        XCTAssertNotNil(textured.occlusionRoughnessMetallicTexture)
        XCTAssertNotNil(textured.emissionTexture)
        XCTAssertNotNil(textured.lightmapTexture)
        XCTAssertNotNil(textured.displacementTexture)
        XCTAssertNotNil(textured.opacityTexture)
        XCTAssertNotNil(textured.subsurfaceTexture)
    }
}
