import Testing
@testable import AtomicBase

/// ``ShaderMaterialInputs`` as a value, and how a material's inputs reach a frame and the texture cache.
@MainActor
struct ShaderMaterialInputsTests {
    @Test func entriesAreSetReplacedAndRemoved() {
        var inputs = ShaderMaterialInputs()
        #expect(inputs.isEmpty)

        inputs[texture: "wear"] = texture(1)
        inputs[value: "depth"] = SIMD4(1, 2, 3, 4)
        #expect(inputs[texture: "wear"] != nil)
        #expect(inputs[value: "depth"] == SIMD4(1, 2, 3, 4))
        #expect(!inputs.isEmpty)

        inputs[texture: "wear"] = nil
        inputs[value: "depth"] = nil
        #expect(inputs == ShaderMaterialInputs())
    }

    @Test func aValueThatIsNotFiniteBecomesZero() {
        var inputs = ShaderMaterialInputs()
        inputs[value: "depth"] = SIMD4(.nan, 1, .infinity, -.infinity)

        #expect(inputs[value: "depth"] == SIMD4(0, 1, 0, 0))
    }

    @Test func everyEditMovesTheMaterialsRevision() {
        let material = ShaderMaterial(shaderID: "test")
        let created = material.captureRevision
        material.inputs[texture: "wear"] = texture(1)
        let textured = material.captureRevision
        material.inputs[value: "depth"] = .one

        #expect(textured != created)
        #expect(material.captureRevision != textured)
    }

    @Test func theTextureCacheKeepsTheInputs() {
        let wear = texture(1)
        let slot = texture(2)
        var references: Set<TextureReference> = []
        SceneRenderCollector.collectTextureReferences(
            from: ShaderMaterial(shaderID: "test", textures: [slot], inputs: inputs(["wear": wear])), into: &references)

        #expect(references == [wear, slot])
    }

    @Test func aGatheredTextureSetFollowsTheInputs() {
        let material = ShaderMaterial(shaderID: "test", inputs: inputs(["wear": texture(1)]))
        var memo = ActiveTextureReferenceMemo()
        func gather() -> Set<TextureReference> {
            memo.references(for: [material]) {
                var references: Set<TextureReference> = []
                SceneRenderCollector.collectTextureReferences(from: material, into: &references)
                return references
            }
        }
        _ = gather()
        let replacement = texture(2)
        material.inputs[texture: "wear"] = replacement

        #expect(gather() == [replacement])
    }

    @Test func aCaptureIsKeptUntilAnInputMovesOn() {
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: [0, 0, 0, 255])
        let material = ShaderMaterial(
            shaderID: "test", inputs: inputs(["wear": .dynamic(asset, colorEncoding: .linear)]))
        let cache = RasterMaterialCaptureCache()
        cache.store(slot: 1, material: material,
                    projection: RasterMaterialProjection(RasterMaterialSnapshot(material: material)))
        #expect(cache.lookup(slot: 1, material: material) != nil)

        asset.replaceSlice([255, 0, 0, 255])
        #expect(cache.lookup(slot: 1, material: material) == nil)
    }

    private func inputs(_ textures: [String: TextureReference]) -> ShaderMaterialInputs {
        textures.reduce(into: ShaderMaterialInputs()) { $0[texture: $1.key] = $1.value }
    }

    private func texture(_ red: UInt8) -> TextureReference {
        .generated(TextureAsset(width: 1, height: 1, bytes: [red, 0, 0, 255]), colorEncoding: .linear)
    }
}
