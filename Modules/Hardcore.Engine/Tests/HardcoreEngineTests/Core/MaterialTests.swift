import XCTest
import HardcoreEngine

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
            lightingEnabled: false
        )

        XCTAssertEqual(material.color.x, 0.8)
        XCTAssertEqual(material.color.y, 0.7)
        XCTAssertEqual(material.color.z, 0.6)
        XCTAssertEqual(material.diffuseTexture, diffuse)
        XCTAssertEqual(material.specularTexture, specular)
        XCTAssertEqual(material.normalTexture, normal)
        XCTAssertFalse(material.lightingEnabled)
    }

    func testMaterialsDefaultToBackfaceCulling() {
        XCTAssertEqual(BasicMaterial().cullMode, .back)
        XCTAssertEqual(TextureMaterial().cullMode, .back)
    }

    func testBasicMaterialStoresCullMode() {
        let material = BasicMaterial(cullMode: .none)

        XCTAssertEqual(material.cullMode, .none)
    }
}
