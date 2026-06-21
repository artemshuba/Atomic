import XCTest
import AtomicBase

final class LoadedAssetModelTests: XCTestCase {
    func testMeshAssetConvertsToRuntimeMesh() {
        let sourceMesh = Primitives.triangle()
        let asset = MeshAsset(mesh: sourceMesh)
        let mesh = asset.makeMesh()

        XCTAssertEqual(mesh.vertices.count, sourceMesh.vertices.count)
        XCTAssertEqual(mesh.indices, sourceMesh.indices)
        XCTAssertEqual(mesh.id, sourceMesh.id)
    }

    func testMeshAssetMakeMeshKeepsStableResourceIdentity() {
        let asset = MeshAsset(mesh: Primitives.triangle())
        let firstMesh = asset.makeMesh()
        let secondMesh = asset.makeMesh()

        XCTAssertEqual(firstMesh.id, secondMesh.id)
    }

    func testBasicMaterialAssetConvertsToRuntimeMaterial() throws {
        let asset = MaterialAsset.basic(
            BasicMaterialDescriptor(
                color: Vector3(0.2, 0.3, 0.4),
                colorEncoding: .linear,
                isEmissive: true,
                lightingEnabled: false,
                usesVertexColor: true,
                specularStrength: 0.3,
                shininess: 48,
                roughness: 0.2,
                metallic: 0.4,
                emissionColor: Vector3(0.1, 0.2, 0.3),
                emissionStrength: 2,
                clearcoat: 0.6,
                clearcoatRoughness: 0.18,
                sheen: 0.35,
                sheenTint: Vector3(0.9, 0.7, 0.6),
                sheenRoughness: 0.42,
                anisotropy: 0.65,
                anisotropyRotation: 1.2,
                transmission: 0.4,
                ior: 1.33,
                thickness: 0.2,
                attenuationColor: Vector3(0.7, 0.9, 1.0),
                attenuationDistance: 4,
                subsurface: 0.25,
                subsurfaceColor: Vector3(0.8, 0.45, 0.35),
                subsurfaceRadius: 0.12,
                cullMode: .none
            )
        )

        let material = try XCTUnwrap(asset.makeMaterial() as? BasicMaterial)

        XCTAssertEqual(material.color.x, 0.2)
        XCTAssertEqual(material.color.y, 0.3)
        XCTAssertEqual(material.color.z, 0.4)
        XCTAssertEqual(material.colorEncoding, .linear)
        XCTAssertTrue(material.isEmissive)
        XCTAssertFalse(material.lightingEnabled)
        XCTAssertTrue(material.usesVertexColor)
        XCTAssertEqual(material.specularStrength, 0.3)
        XCTAssertEqual(material.roughness, 0.2, accuracy: 0.000001)
        XCTAssertEqual(material.metallic, 0.4)
        XCTAssertEqual(material.emissionColor, Vector3(0.1, 0.2, 0.3))
        XCTAssertEqual(material.emissionStrength, 2)
        XCTAssertEqual(material.clearcoat, 0.6)
        XCTAssertEqual(material.clearcoatRoughness, 0.18)
        XCTAssertEqual(material.sheen, 0.35)
        XCTAssertEqual(material.sheenTint, Vector3(0.9, 0.7, 0.6))
        XCTAssertEqual(material.sheenRoughness, 0.42)
        XCTAssertEqual(material.anisotropy, 0.65)
        XCTAssertEqual(material.anisotropyRotation, 1.2)
        XCTAssertEqual(material.transmission, 0.4)
        XCTAssertEqual(material.ior, 1.33)
        XCTAssertEqual(material.thickness, 0.2)
        XCTAssertEqual(material.attenuationColor, Vector3(0.7, 0.9, 1.0))
        XCTAssertEqual(material.attenuationDistance, 4)
        XCTAssertEqual(material.subsurface, 0.25)
        XCTAssertEqual(material.subsurfaceColor, Vector3(0.8, 0.45, 0.35))
        XCTAssertEqual(material.subsurfaceRadius, 0.12)
        XCTAssertEqual(material.shininess, 48, accuracy: 0.0001)
        XCTAssertEqual(material.cullMode, .none)
    }

    func testTextureMaterialAssetConvertsToRuntimeMaterial() throws {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/diffuse.png"))
        let roughness = TextureReference.file(URL(fileURLWithPath: "/tmp/roughness.png"), colorEncoding: .linear)
        let metallic = TextureReference.file(URL(fileURLWithPath: "/tmp/metallic.png"), colorEncoding: .linear)
        let ambientOcclusion = TextureReference.file(URL(fileURLWithPath: "/tmp/ao.png"), colorEncoding: .linear)
        let orm = TextureReference.file(URL(fileURLWithPath: "/tmp/orm.png"), colorEncoding: .linear)
        let emission = TextureReference.file(URL(fileURLWithPath: "/tmp/emission.png"), colorEncoding: .linear)
        let displacement = TextureReference.file(URL(fileURLWithPath: "/tmp/displacement.png"), colorEncoding: .linear)
        let uvTransform = MaterialUVTransform(offset: Vector2(0.25, 0.5), scale: Vector2(2, 3))
        let textureFactors = MaterialTextureFactors(
            roughness: 0.75,
            metallic: 0.5,
            ambientOcclusionStrength: 0.25,
            displacementScale: 0.08
        )
        let asset = MaterialAsset.textured(
            TextureMaterialDescriptor(
                color: Vector3(0.8, 0.7, 0.6),
                colorEncoding: .linear,
                diffuseTexture: diffuse,
                roughnessTexture: roughness,
                metallicTexture: metallic,
                ambientOcclusionTexture: ambientOcclusion,
                occlusionRoughnessMetallicTexture: orm,
                emissionTexture: emission,
                displacementTexture: displacement,
                uvTransform: uvTransform,
                textureFactors: textureFactors,
                lightingEnabled: false,
                usesVertexColor: true,
                specularStrength: 0.5,
                shininess: 64,
                roughness: 0.3,
                metallic: 0.7,
                emissionColor: Vector3(0.3, 0.2, 0.1),
                emissionStrength: 1.5,
                clearcoat: 0.45,
                clearcoatRoughness: 0.22,
                sheen: 0.25,
                sheenTint: Vector3(0.8, 0.7, 0.5),
                sheenRoughness: 0.5,
                anisotropy: 0.4,
                anisotropyRotation: 0.75,
                transmission: 0.35,
                ior: 1.4,
                thickness: 0.15,
                attenuationColor: Vector3(0.75, 0.9, 1.0),
                attenuationDistance: 3,
                subsurface: 0.2,
                subsurfaceColor: Vector3(0.9, 0.6, 0.45),
                subsurfaceRadius: 0.1,
                cullMode: .front
            )
        )

        let material = try XCTUnwrap(asset.makeMaterial() as? TextureMaterial)

        XCTAssertEqual(material.color.x, 0.8)
        XCTAssertEqual(material.color.y, 0.7)
        XCTAssertEqual(material.color.z, 0.6)
        XCTAssertEqual(material.colorEncoding, .linear)
        XCTAssertEqual(material.diffuseTexture, diffuse)
        XCTAssertNil(material.specularTexture)
        XCTAssertNil(material.normalTexture)
        XCTAssertEqual(material.roughnessTexture, roughness)
        XCTAssertEqual(material.metallicTexture, metallic)
        XCTAssertEqual(material.ambientOcclusionTexture, ambientOcclusion)
        XCTAssertEqual(material.occlusionRoughnessMetallicTexture, orm)
        XCTAssertEqual(material.emissionTexture, emission)
        XCTAssertEqual(material.displacementTexture, displacement)
        XCTAssertEqual(material.uvTransform, uvTransform)
        XCTAssertEqual(material.textureFactors, textureFactors)
        XCTAssertFalse(material.lightingEnabled)
        XCTAssertTrue(material.usesVertexColor)
        XCTAssertEqual(material.specularStrength, 0.5)
        XCTAssertEqual(material.roughness, 0.3, accuracy: 0.000001)
        XCTAssertEqual(material.metallic, 0.7)
        XCTAssertEqual(material.emissionColor, Vector3(0.3, 0.2, 0.1))
        XCTAssertEqual(material.emissionStrength, 1.5)
        XCTAssertEqual(material.clearcoat, 0.45)
        XCTAssertEqual(material.clearcoatRoughness, 0.22)
        XCTAssertEqual(material.sheen, 0.25)
        XCTAssertEqual(material.sheenTint, Vector3(0.8, 0.7, 0.5))
        XCTAssertEqual(material.sheenRoughness, 0.5)
        XCTAssertEqual(material.anisotropy, 0.4)
        XCTAssertEqual(material.anisotropyRotation, 0.75)
        XCTAssertEqual(material.transmission, 0.35)
        XCTAssertEqual(material.ior, 1.4)
        XCTAssertEqual(material.thickness, 0.15)
        XCTAssertEqual(material.attenuationColor, Vector3(0.75, 0.9, 1.0))
        XCTAssertEqual(material.attenuationDistance, 3)
        XCTAssertEqual(material.subsurface, 0.2)
        XCTAssertEqual(material.subsurfaceColor, Vector3(0.9, 0.6, 0.45))
        XCTAssertEqual(material.subsurfaceRadius, 0.1)
        XCTAssertEqual(material.shininess, SurfaceProperties.shininess(fromRoughness: 0.3), accuracy: 0.0001)
        XCTAssertEqual(material.cullMode, .front)
    }

    func testSceneAssetStoresNativeMeshEntriesWithoutRuntimeNodes() {
        let mesh = MeshAsset(mesh: Primitives.triangle())
        let material = MaterialAsset.basic(BasicMaterialDescriptor(color: Vector3(1, 0, 0)))
        let entry = SceneMeshAsset(
            name: "Triangle",
            mesh: mesh,
            material: material,
            position: Vector3(1, 2, 3)
        )
        let sceneAsset = SceneAsset(meshes: [entry])

        XCTAssertEqual(sceneAsset.meshes.count, 1)
        XCTAssertEqual(sceneAsset.meshes[0].name, "Triangle")
        XCTAssertEqual(sceneAsset.meshes[0].position.x, 1)
        XCTAssertEqual(sceneAsset.meshes[0].position.y, 2)
        XCTAssertEqual(sceneAsset.meshes[0].position.z, 3)
    }
}
