import XCTest
import AtomicFoundation

final class MaterialTests: XCTestCase {
    func testTextureMaterialUsesTextureReferencesInsteadOfMetalTextures() {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/diffuse.png"))
        let specular = TextureReference.file(URL(fileURLWithPath: "/tmp/specular.png"))
        let normal = TextureReference.file(URL(fileURLWithPath: "/tmp/normal.png"))

        let material = TextureMaterial(
            color: Vector3(0.8, 0.7, 0.6),
            diffuse: diffuse,
            specular: specular,
            normal: normal,
            lightingEnabled: false,
            specularStrength: 0.4,
            shininess: 64
        )

        XCTAssertEqual(material.color.x, 0.8)
        XCTAssertEqual(material.color.y, 0.7)
        XCTAssertEqual(material.color.z, 0.6)
        XCTAssertEqual(material.diffuseTexture, diffuse)
        XCTAssertEqual(material.specularTexture, specular)
        XCTAssertEqual(material.normalTexture, normal)
        XCTAssertFalse(material.lightingEnabled)
        XCTAssertEqual(material.specularStrength, 0.4)
        XCTAssertEqual(material.shininess, 64)
    }

    func testMaterialsDefaultToBackfaceCulling() {
        XCTAssertEqual(BasicMaterial().cullMode, .back)
        XCTAssertEqual(TextureMaterial().cullMode, .back)
    }

    func testBasicMaterialStoresCullMode() {
        let material = BasicMaterial(
            specularStrength: 0.2,
            shininess: 48,
            cullMode: .none
        )

        XCTAssertEqual(material.cullMode, .none)
        XCTAssertEqual(material.specularStrength, 0.2)
        XCTAssertEqual(material.shininess, 48)
    }

    func testMaterialSpecularValuesAreClampedToUsableRanges() {
        let basic = BasicMaterial(specularStrength: -1, shininess: 0)
        let textured = TextureMaterial(specularStrength: -2, shininess: -4)

        XCTAssertEqual(basic.specularStrength, 0)
        XCTAssertEqual(basic.shininess, 1)
        XCTAssertEqual(textured.specularStrength, 0)
        XCTAssertEqual(textured.shininess, 1)
    }
}
