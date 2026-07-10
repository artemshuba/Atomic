import XCTest
@testable import AtomicBase

/// Verifies that `AtomicMaterialAssetDocument(material:targetDirectoryURL:)` preserves a
/// `TextureMaterial`'s file-backed texture references as paths relative to the target `.amaterial`
/// directory, and that they round-trip through `makeMaterialAsset(baseURL:)`. Generated textures and the
/// legacy (nil directory) call intentionally drop textures.
@MainActor
final class MaterialDocumentTexturePathTests: XCTestCase {
    private let materialDirectoryURL = URL(fileURLWithPath: "/tmp/project/Assets/Materials", isDirectory: true)
    private let textureURL = URL(fileURLWithPath: "/tmp/project/Assets/Textures/Color.png")
    private let normalURL = URL(fileURLWithPath: "/tmp/project/Assets/Textures/Normal.png")

    func testFileBackedTexturePathsSurviveAndRoundTrip() throws {
        let material = TextureMaterial(
            diffuse: TextureReference(url: textureURL, colorEncoding: .sRGB),
            normal: TextureReference(url: normalURL, colorEncoding: .linear),
            uvTransform: MaterialUVTransform(offset: .zero, scale: Vector2(0.5, 1)),
            surface: SurfaceProperties(baseColor: Vector3(1, 1, 1), roughness: 0.8)
        )

        let document = AtomicMaterialAssetDocument(material: material, targetDirectoryURL: materialDirectoryURL)

        XCTAssertEqual(document.type, "textured")
        XCTAssertEqual(document.diffuseTexture, "../Textures/Color.png")
        XCTAssertEqual(document.normalTexture, "../Textures/Normal.png")
        XCTAssertEqual(document.uvTransform?.scale, [0.5, 1])

        // Round-trip: resolving against the material directory reproduces the original file URLs.
        guard case .textured(let descriptor) = try document.makeMaterialAsset(baseURL: materialDirectoryURL) else {
            return XCTFail("Expected a textured material asset")
        }
        XCTAssertEqual(descriptor.diffuseTexture?.url.standardizedFileURL, textureURL.standardizedFileURL)
        XCTAssertEqual(descriptor.normalTexture?.url.standardizedFileURL, normalURL.standardizedFileURL)
        XCTAssertEqual(descriptor.diffuseTexture?.colorEncoding, .sRGB)
        XCTAssertEqual(descriptor.normalTexture?.colorEncoding, .linear)
    }

    func testGeneratedTextureIsDroppedNotSerializedAsBadPath() {
        let generated = TextureAsset(width: 1, height: 1, bytes: [0, 0, 0, 255])
        let material = TextureMaterial(
            diffuse: TextureReference(source: .generated(generated), colorEncoding: .sRGB),
            surface: SurfaceProperties(baseColor: Vector3(1, 1, 1), roughness: 0.5)
        )

        let document = AtomicMaterialAssetDocument(material: material, targetDirectoryURL: materialDirectoryURL)

        XCTAssertEqual(document.type, "textured")
        XCTAssertNil(document.diffuseTexture, "A generated texture has no file and must not serialize a path")
    }

    func testNilTargetDirectoryDropsTexturesForBackCompat() {
        let material = TextureMaterial(
            diffuse: TextureReference(url: textureURL, colorEncoding: .sRGB),
            surface: SurfaceProperties(baseColor: Vector3(1, 1, 1), roughness: 0.5)
        )

        let document = AtomicMaterialAssetDocument(material: material)

        XCTAssertNil(document.diffuseTexture)
    }
}
