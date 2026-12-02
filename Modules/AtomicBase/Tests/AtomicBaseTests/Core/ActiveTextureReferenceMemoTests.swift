import XCTest
@testable import AtomicBase

/// The collector's texture set is kept while the materials and their revisions stay the same, and
/// gathered again whenever a material, its bake, or the material list changes
/// (`ActiveTextureReferenceMemo`).
@MainActor
final class ActiveTextureReferenceMemoTests: XCTestCase {
    private func texture(_ red: UInt8) -> TextureReference {
        .generated(TextureAsset(width: 1, height: 1, bytes: [red, 0, 0, 255]), colorEncoding: .linear)
    }

    func testTheSetIsKeptUntilAMaterialOrItsBakeChanges() {
        let textured = TextureMaterial(diffuse: texture(10))
        let baked = TextureMaterial(diffuse: texture(20))
        let shader = ShaderMaterial(shaderID: "test.shader", textures: [texture(30)], baked: baked)
        var memo = ActiveTextureReferenceMemo()
        var gathers = 0
        func references(_ materials: [any Material]) -> Set<TextureReference> {
            memo.references(for: materials) {
                gathers += 1
                var set = Set<TextureReference>()
                for material in materials { SceneRenderCollector.collectTextureReferences(from: material, into: &set) }
                return set
            }
        }

        let first = references([textured, shader, BasicMaterial()])
        XCTAssertEqual(first.count, 3)
        XCTAssertEqual(references([textured, shader, BasicMaterial()]), first)
        XCTAssertEqual(gathers, 2, "a new basic material is another material")
        let basic = BasicMaterial()
        _ = references([textured, shader, basic])
        _ = references([textured, shader, basic])
        XCTAssertEqual(gathers, 3, "the same materials: kept")

        let newBake = texture(21)
        baked.diffuseTexture = newBake
        XCTAssertTrue(references([textured, shader, basic]).contains(newBake), "a change inside the bake")
        let normal = texture(11)
        textured.normalTexture = normal
        XCTAssertTrue(references([textured, shader, basic]).contains(normal))
        XCTAssertEqual(gathers, 5)
        _ = references([shader, textured, basic])
        XCTAssertEqual(gathers, 6, "another order")
    }

    func testDynamicTexturesAreGatheredEveryFrame() {
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: [255, 0, 0, 255])
        let dynamic = TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear))
        var memo = ActiveTextureReferenceMemo()
        var gathers = 0
        for _ in 0..<3 {
            _ = memo.references(for: [dynamic]) {
                gathers += 1
                var set = Set<TextureReference>()
                SceneRenderCollector.collectTextureReferences(from: dynamic, into: &set)
                return set
            }
        }
        XCTAssertEqual(gathers, 3)
    }
}
