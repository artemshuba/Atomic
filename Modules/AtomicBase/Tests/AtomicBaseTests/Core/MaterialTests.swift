import XCTest
import AtomicBase

final class MaterialTests: XCTestCase {
    func testTextureMaterialUsesTextureReferencesInsteadOfMetalTextures() {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/diffuse.png"))
        let specular = TextureReference.file(URL(fileURLWithPath: "/tmp/specular.png"))
        let normal = TextureReference.file(URL(fileURLWithPath: "/tmp/normal.png"))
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

        let material = TextureMaterial(
            color: Vector3(0.8, 0.7, 0.6),
            diffuse: diffuse,
            specular: specular,
            normal: normal,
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
            specularStrength: 0.4,
            shininess: 64,
            clearcoat: 0.55,
            clearcoatRoughness: 0.16,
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
            subsurfaceRadius: 0.12
        )

        XCTAssertEqual(material.color.x, 0.8)
        XCTAssertEqual(material.color.y, 0.7)
        XCTAssertEqual(material.color.z, 0.6)
        XCTAssertEqual(material.diffuseTexture, diffuse)
        XCTAssertEqual(material.specularTexture, specular)
        XCTAssertEqual(material.normalTexture, normal)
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
        XCTAssertEqual(material.specularStrength, 0.4)
        XCTAssertEqual(material.clearcoat, 0.55)
        XCTAssertEqual(material.clearcoatRoughness, 0.16)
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
        XCTAssertEqual(material.shininess, 64)
    }

    func testSurfacePropertiesClampToUsableViewportRanges() {
        let surface = SurfaceProperties(
            baseColor: Vector3(1, 1, 1),
            roughness: -1,
            metallic: 2,
            specularStrength: -3
        )

        XCTAssertEqual(surface.roughness, SurfaceProperties.minimumRoughness)
        XCTAssertEqual(surface.metallic, 1)
        XCTAssertEqual(surface.specularStrength, 0)
    }

    func testSurfacePropertiesExposeMaterialV2DefaultsAndClampRanges() {
        var surface = SurfaceProperties(
            emissionStrength: -1,
            clearcoat: 2,
            clearcoatRoughness: -1,
            sheen: 2,
            sheenRoughness: -1,
            anisotropy: 2,
            transmission: 2,
            ior: 0.5,
            thickness: -1,
            attenuationDistance: -1,
            subsurface: 2,
            subsurfaceRadius: -1
        )

        XCTAssertEqual(surface.emissionColor, Vector3(0, 0, 0))
        XCTAssertEqual(surface.emissionStrength, 0)
        XCTAssertEqual(surface.clearcoat, 1)
        XCTAssertEqual(surface.clearcoatRoughness, SurfaceProperties.minimumRoughness)
        XCTAssertEqual(surface.sheen, 1)
        XCTAssertEqual(surface.sheenTint, Vector3(1, 1, 1))
        XCTAssertEqual(surface.sheenRoughness, SurfaceProperties.minimumRoughness)
        XCTAssertEqual(surface.anisotropy, 1)
        XCTAssertEqual(surface.anisotropyRotation, 0)
        XCTAssertEqual(surface.transmission, 1)
        XCTAssertEqual(surface.ior, 1)
        XCTAssertEqual(surface.thickness, 0)
        XCTAssertEqual(surface.attenuationColor, Vector3(1, 1, 1))
        XCTAssertEqual(surface.attenuationDistance, 0)
        XCTAssertEqual(surface.subsurface, 1)
        XCTAssertEqual(surface.subsurfaceColor, surface.baseColor)
        XCTAssertEqual(surface.subsurfaceRadius, 0)

        surface.emissionStrength = 3
        XCTAssertEqual(surface.emissionStrength, 3)
    }

    func testSurfacePropertiesConvertBetweenLegacyShininessAndRoughness() {
        let roughness = SurfaceProperties.roughness(fromShininess: 48)
        let shininess = SurfaceProperties.shininess(fromRoughness: roughness)

        XCTAssertEqual(roughness, 0.2, accuracy: 0.000001)
        XCTAssertEqual(shininess, 48, accuracy: 0.0001)
    }

    func testMaterialsExposeSurfaceVocabularyAndLegacyAliases() {
        let material = BasicMaterial(
            color: Vector3(0.4, 0.5, 0.6),
            specularStrength: 0.25,
            roughness: 0.35,
            metallic: 0.8
        )

        XCTAssertEqual(material.surface.baseColor, Vector3(0.4, 0.5, 0.6))
        XCTAssertEqual(material.roughness, 0.35)
        XCTAssertEqual(material.metallic, 0.8)
        XCTAssertEqual(material.specularStrength, 0.25)
        material.emissionColor = Vector3(0.1, 0.2, 0.3)
        material.emissionStrength = 2
        XCTAssertEqual(material.surface.emissionColor, Vector3(0.1, 0.2, 0.3))
        XCTAssertEqual(material.surface.emissionStrength, 2)
        material.clearcoat = 0.7
        material.clearcoatRoughness = 0.18
        XCTAssertEqual(material.surface.clearcoat, 0.7)
        XCTAssertEqual(material.surface.clearcoatRoughness, 0.18)
        material.sheen = 0.45
        material.sheenTint = Vector3(0.9, 0.8, 0.7)
        material.sheenRoughness = 0.33
        material.anisotropy = 0.8
        material.anisotropyRotation = 1.5
        material.transmission = 0.6
        material.ior = 1.45
        material.thickness = 0.25
        material.attenuationColor = Vector3(0.7, 0.8, 0.9)
        material.attenuationDistance = 5
        material.subsurface = 0.3
        material.subsurfaceColor = Vector3(0.9, 0.5, 0.4)
        material.subsurfaceRadius = 0.2
        XCTAssertEqual(material.surface.sheen, 0.45)
        XCTAssertEqual(material.surface.sheenTint, Vector3(0.9, 0.8, 0.7))
        XCTAssertEqual(material.surface.sheenRoughness, 0.33)
        XCTAssertEqual(material.surface.anisotropy, 0.8)
        XCTAssertEqual(material.surface.anisotropyRotation, 1.5)
        XCTAssertEqual(material.surface.transmission, 0.6)
        XCTAssertEqual(material.surface.ior, 1.45)
        XCTAssertEqual(material.surface.thickness, 0.25)
        XCTAssertEqual(material.surface.attenuationColor, Vector3(0.7, 0.8, 0.9))
        XCTAssertEqual(material.surface.attenuationDistance, 5)
        XCTAssertEqual(material.surface.subsurface, 0.3)
        XCTAssertEqual(material.surface.subsurfaceColor, Vector3(0.9, 0.5, 0.4))
        XCTAssertEqual(material.surface.subsurfaceRadius, 0.2)
        material.shininess = 48
        XCTAssertEqual(material.roughness, 0.2, accuracy: 0.000001)
    }

    func testMaterialsDefaultToSRGBAuthoredColors() {
        XCTAssertEqual(BasicMaterial().colorEncoding, .sRGB)
        XCTAssertEqual(TextureMaterial().colorEncoding, .sRGB)
    }

    func testMaterialsDefaultToDielectricSpecularStrength() {
        XCTAssertEqual(SurfaceProperties().specularStrength, 0.5)
        XCTAssertEqual(BasicMaterial().specularStrength, 0.5)
        XCTAssertEqual(TextureMaterial().specularStrength, 0.5)
    }

    func testShaderMaterialStoresParametersTexturesAndFallbackSurface() {
        let textures = (0..<6).map {
            TextureReference.file(URL(fileURLWithPath: "/tmp/shader-\($0).png"), colorEncoding: .linear)
        }
        let parameters = ShaderMaterialParameters([
            SIMD4<Float>(1, 2, 3, 4),
            SIMD4<Float>(.nan, .infinity, -.infinity, 5)
        ])
        let fallback = SurfaceProperties(
            baseColor: Vector3(0.2, 0.4, 0.6),
            roughness: 0.25,
            metallic: 0.1,
            transmission: 0.35
        )

        let material = ShaderMaterial(
            shaderID: "example.noise",
            parameters: parameters,
            textures: textures,
            fallbackSurface: fallback,
            fallbackIsEmissive: true,
            fallbackLightingEnabled: false,
            fallbackUsesVertexColor: true,
            rasterBlendMode: .alphaBlend,
            cullMode: .none
        )

        XCTAssertEqual(material.shaderID, "example.noise")
        XCTAssertEqual(material.parameters[0], SIMD4<Float>(1, 2, 3, 4))
        XCTAssertEqual(material.parameters[1], SIMD4<Float>(0, 0, 0, 5))
        XCTAssertEqual(material.textures, Array(textures.prefix(ShaderMaterial.maximumTextureCount)))
        XCTAssertEqual(material.fallbackSurface, fallback)
        XCTAssertTrue(material.fallbackIsEmissive)
        XCTAssertFalse(material.fallbackLightingEnabled)
        XCTAssertTrue(material.fallbackUsesVertexColor)
        XCTAssertEqual(material.rasterBlendMode, .alphaBlend)
        XCTAssertEqual(material.cullMode, .none)
        XCTAssertEqual(material.fallbackSurface.transmission, 0.35)
    }

    func testShaderMaterialSnapshotsPreserveRasterDataAndUseFallbackForNonRaster() {
        let texture = TextureReference.file(URL(fileURLWithPath: "/tmp/noise.png"), colorEncoding: .linear)
        let material = ShaderMaterial(
            shaderID: "example.noise",
            parameters: ShaderMaterialParameters([SIMD4<Float>(0.1, 0.2, 0.3, 0.4)]),
            textures: [texture],
            fallbackSurface: SurfaceProperties(baseColor: Vector3(0.8, 0.7, 0.6), roughness: 0.4),
            fallbackLightingEnabled: false,
            rasterBlendMode: .opaque,
            cullMode: .front
        )

        let raster = RasterMaterialSnapshot(material: material)
        guard case .shader(let shaderSnapshot) = raster else {
            return XCTFail("Expected shader raster snapshot")
        }
        XCTAssertEqual(shaderSnapshot.shaderID, "example.noise")
        XCTAssertEqual(shaderSnapshot.parameters[0], SIMD4<Float>(0.1, 0.2, 0.3, 0.4))
        XCTAssertEqual(shaderSnapshot.textures, [texture])
        XCTAssertEqual(shaderSnapshot.fallback.surface.baseColor, Vector3(0.8, 0.7, 0.6))
        XCTAssertEqual(shaderSnapshot.rasterBlendMode, .opaque)
        XCTAssertEqual(raster.rasterTransmission, 0)
        XCTAssertEqual(shaderSnapshot.cullMode, .front)

        let nonRaster = RenderMaterialSnapshot(material: material)
        guard case .basic(let fallbackSnapshot) = nonRaster else {
            return XCTFail("Expected non-raster fallback snapshot")
        }
        XCTAssertEqual(fallbackSnapshot.surface.baseColor, Vector3(0.8, 0.7, 0.6))
        XCTAssertFalse(fallbackSnapshot.lightingEnabled)
        XCTAssertEqual(fallbackSnapshot.cullMode, .front)
    }

    func testShaderMaterialNonRasterFallbackReplacesScalarFallbackOnlyOffRaster() {
        let baked = TextureReference.file(URL(fileURLWithPath: "/tmp/baked-base.png"), colorEncoding: .sRGB)
        let textured = TextureMaterial(diffuse: baked)
        textured.cullMode = .none
        let material = ShaderMaterial(
            shaderID: "example.baked",
            fallbackSurface: SurfaceProperties(baseColor: Vector3(0.2, 0.3, 0.4)),
            nonRasterFallback: textured,
            rasterBlendMode: .opaque,
            cullMode: .none
        )

        // Non-raster paths (path tracer, RT, CPU BVH) see the baked maps, not the scalar surface.
        guard case .texture(let nonRaster) = RenderMaterialSnapshot(material: material) else {
            return XCTFail("Expected the textured stand-in for non-raster paths")
        }
        XCTAssertEqual(nonRaster.diffuseTexture, baked)
        XCTAssertEqual(nonRaster.cullMode, .none)

        // The raster path still runs the shader, and its own fallback stays the scalar surface.
        guard case .shader(let raster) = RasterMaterialSnapshot(material: material) else {
            return XCTFail("Expected shader raster snapshot")
        }
        XCTAssertEqual(raster.shaderID, "example.baked")
        XCTAssertEqual(raster.fallback.surface.baseColor, Vector3(0.2, 0.3, 0.4))

        // Clearing it restores the scalar fallback.
        material.nonRasterFallback = nil
        guard case .basic(let scalar) = RenderMaterialSnapshot(material: material) else {
            return XCTFail("Expected scalar fallback once the stand-in is cleared")
        }
        XCTAssertEqual(scalar.surface.baseColor, Vector3(0.2, 0.3, 0.4))
    }

    func testShaderMaterialBakeDrawsInsteadOfTheShaderEverywhere() {
        let bakedBase = TextureReference.file(URL(fileURLWithPath: "/tmp/bake-base.png"), colorEncoding: .sRGB)
        let pathTracerBase = TextureReference.file(URL(fileURLWithPath: "/tmp/pt-base.png"), colorEncoding: .sRGB)
        let material = ShaderMaterial(shaderID: "example.bakeable", baked: TextureMaterial(diffuse: bakedBase))

        guard case .texture(let raster) = RasterMaterialSnapshot(material: material) else {
            return XCTFail("A baked shader material draws its bake in raster")
        }
        XCTAssertEqual(raster.diffuseTexture, bakedBase)
        guard case .texture(let nonRaster) = RenderMaterialSnapshot(material: material) else {
            return XCTFail("and off raster")
        }
        XCTAssertEqual(nonRaster.diffuseTexture, bakedBase)

        // An explicit path-tracer stand-in still wins off raster.
        material.nonRasterFallback = TextureMaterial(diffuse: pathTracerBase)
        guard case .texture(let explicit) = RenderMaterialSnapshot(material: material) else {
            return XCTFail("Expected the explicit stand-in")
        }
        XCTAssertEqual(explicit.diffuseTexture, pathTracerBase)

        material.baked = nil
        guard case .shader = RasterMaterialSnapshot(material: material) else {
            return XCTFail("Clearing the bake draws the shader again")
        }
    }

    func testShaderMaterialRasterBlendModeClassifiesTransparencyIndependentOfFallback() {
        let transparentFallback = SurfaceProperties(transmission: 0.35)

        let legacy = ShaderMaterial(
            shaderID: "example.legacy",
            fallbackSurface: transparentFallback
        )
        XCTAssertEqual(legacy.rasterBlendMode, .fallbackSurface)
        XCTAssertEqual(RasterMaterialSnapshot(material: legacy).rasterTransmission, 0.35)

        let opaque = ShaderMaterial(
            shaderID: "example.opaque",
            fallbackSurface: transparentFallback,
            rasterBlendMode: .opaque
        )
        XCTAssertEqual(RasterMaterialSnapshot(material: opaque).rasterTransmission, 0)

        let alphaBlend = ShaderMaterial(
            shaderID: "example.alpha",
            fallbackSurface: SurfaceProperties(transmission: 0),
            rasterBlendMode: .alphaBlend
        )
        XCTAssertEqual(RasterMaterialSnapshot(material: alphaBlend).rasterTransmission, 1)
    }

    func testTextureReferenceColorEncodingParticipatesInIdentity() {
        let url = URL(fileURLWithPath: "/tmp/shared.png")
        let srgb = TextureReference.file(url, colorEncoding: .sRGB)
        let linear = TextureReference.file(url, colorEncoding: .linear)

        XCTAssertEqual(srgb.url, linear.url)
        XCTAssertNotEqual(srgb, linear)
        XCTAssertEqual(linear.colorEncoding, .linear)
    }

    func testGeneratedTextureReferenceUsesAssetRevisionIdentity() {
        let id = UUID()
        let first = TextureAsset.rgba8Unorm(
            id: id,
            revision: 0,
            width: 1,
            height: 1,
            bytes: [255, 0, 0, 255]
        )
        let sameRevisionDifferentBytes = TextureAsset.rgba8Unorm(
            id: id,
            revision: 0,
            width: 1,
            height: 1,
            bytes: [0, 255, 0, 255]
        )
        let nextRevision = TextureAsset.rgba8Unorm(
            id: id,
            revision: 1,
            width: 1,
            height: 1,
            bytes: [0, 255, 0, 255]
        )

        let firstReference = TextureReference.generated(first, colorEncoding: .linear)
        let sameRevisionReference = TextureReference.generated(sameRevisionDifferentBytes, colorEncoding: .linear)
        let nextRevisionReference = TextureReference.generated(nextRevision, colorEncoding: .linear)

        XCTAssertEqual(firstReference, sameRevisionReference)
        XCTAssertNotEqual(firstReference, nextRevisionReference)
        XCTAssertNil(firstReference.fileURL)
        XCTAssertEqual(firstReference.textureAsset?.id, id)
        XCTAssertEqual(firstReference.url.scheme, "atomic-generated-texture")
    }

    func testTextureAssetCompactsPaddedRows() {
        let asset = TextureAsset.rgba8Unorm(
            width: 2,
            height: 2,
            bytes: [
                1, 2, 3, 4, 5, 6, 7, 8, 99, 99,
                9, 10, 11, 12, 13, 14, 15, 16, 88, 88
            ],
            bytesPerRow: 10
        )

        XCTAssertTrue(asset.hasValidStorage)
        XCTAssertEqual(asset.makeTightlyPackedBytes(), [
            1, 2, 3, 4, 5, 6, 7, 8,
            9, 10, 11, 12, 13, 14, 15, 16
        ])
    }

    func testMaterialsDefaultToBackfaceCulling() {
        XCTAssertEqual(BasicMaterial().cullMode, .back)
        XCTAssertEqual(TextureMaterial().cullMode, .back)
        XCTAssertEqual(PortalBackdropMaterial().cullMode, .none)
    }

    func testBasicMaterialStoresCullMode() {
        let material = BasicMaterial(
            specularStrength: 0.2,
            shininess: 48,
            cullMode: .none
        )

        XCTAssertEqual(material.cullMode, .none)
        XCTAssertEqual(material.specularStrength, 0.2)
        XCTAssertEqual(material.shininess, 48, accuracy: 0.0001)
    }

    func testMaterialSpecularValuesAreClampedToUsableRanges() {
        let basic = BasicMaterial(specularStrength: -1, shininess: 0)
        let textured = TextureMaterial(specularStrength: -2, shininess: -4)

        XCTAssertEqual(basic.specularStrength, 0)
        XCTAssertEqual(basic.shininess, 1)
        XCTAssertEqual(textured.specularStrength, 0)
        XCTAssertEqual(textured.shininess, 1)
    }

    func testMaterialTextureFactorsClampToUsableRanges() {
        let factors = MaterialTextureFactors(
            roughness: -1,
            metallic: -2,
            ambientOcclusionStrength: 2,
            displacementScale: -3
        )

        XCTAssertEqual(factors.roughness, 0)
        XCTAssertEqual(factors.metallic, 0)
        XCTAssertEqual(factors.ambientOcclusionStrength, 1)
        XCTAssertEqual(factors.displacementScale, 0)
    }

    func testPortalBackdropMaterialSanitizesReusableLayerContract() {
        let first = TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-base.png"))
        let second = TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-clouds.png"))
        let third = TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-extra.png"))

        let material = PortalBackdropMaterial(
            layers: [
                PortalBackdropLayer(texture: first, scrollVelocity: Vector2(0.1, 0.2), opacity: 2),
                PortalBackdropLayer(texture: second, scrollVelocity: Vector2(-0.05, 0), opacity: 0.5),
                PortalBackdropLayer(texture: third)
            ],
            fallbackColor: Vector3(0.1, 0.2, 0.3),
            colorEncoding: .linear
        )

        XCTAssertEqual(material.layers.count, PortalBackdropMaterial.maximumLayerCount)
        XCTAssertEqual(material.layers[0].texture, first)
        XCTAssertEqual(material.layers[0].opacity, 1)
        XCTAssertEqual(material.layers[1].texture, second)
        XCTAssertEqual(material.layers[1].opacity, 0.5)
        XCTAssertEqual(material.projection, .cameraDirection)
        XCTAssertEqual(material.depthBehavior, .portal)
        XCTAssertEqual(material.fallbackColor, Vector3(0.1, 0.2, 0.3))
        XCTAssertEqual(material.colorEncoding, .linear)

        material.layers = [
            PortalBackdropLayer(texture: third, opacity: -1),
            PortalBackdropLayer(texture: first),
            PortalBackdropLayer(texture: second)
        ]

        XCTAssertEqual(material.layers.count, PortalBackdropMaterial.maximumLayerCount)
        XCTAssertEqual(material.layers[0].texture, third)
        XCTAssertEqual(material.layers[0].opacity, 0)
        XCTAssertEqual(material.layers[1].texture, first)
    }
}
