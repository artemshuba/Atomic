import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class AtomicSceneAssetLoaderTests: XCTestCase {
    func testLoadsSceneFileWithReferencedMeshCameraAndLights() async throws {
        let directory = try makeTemporaryDirectory()
        let meshURL = directory.appendingPathComponent("cube.amesh")
        let sceneURL = directory.appendingPathComponent("room.ascene")

        try Data(Self.meshJSON.utf8).write(to: meshURL)
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let registry = AssetRegistry(loaders: [
            AtomicMeshAssetLoader(),
            AtomicSceneAssetLoader()
        ])
        let context = AssetLoadingContext(registry: registry)

        let asset = try await registry.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene),
            context: context
        )

        guard case .scene(let sceneAsset) = asset else {
            return XCTFail("Expected scene asset")
        }

        XCTAssertEqual(sceneAsset.environment.background, .color(Vector3(0.03, 0.05, 0.08), colorEncoding: .linear))
        XCTAssertEqual(sceneAsset.environment.ambientLight, .color(Vector3(0.05, 0.06, 0.07)))
        XCTAssertEqual(sceneAsset.environment.lighting?.color, Vector3(0.9, 0.95, 1.0))
        XCTAssertEqual(sceneAsset.environment.lighting?.colorEncoding, .sRGB)
        XCTAssertEqual(sceneAsset.environment.lighting?.intensity ?? -1, 0.18, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.environment.imageBasedLighting?.diffuseColor, Vector3(0.6, 0.7, 0.8))
        XCTAssertEqual(sceneAsset.environment.imageBasedLighting?.specularColor, Vector3(1.0, 0.9, 0.75))
        XCTAssertEqual(sceneAsset.environment.imageBasedLighting?.colorEncoding, .sRGB)
        XCTAssertEqual(sceneAsset.environment.imageBasedLighting?.diffuseIntensity ?? -1, 0.12, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.environment.imageBasedLighting?.specularIntensity ?? -1, 0.32, accuracy: 0.001)

        XCTAssertEqual(sceneAsset.cameras.count, 1)
        XCTAssertEqual(sceneAsset.cameras[0].name, "Viewer Camera")
        XCTAssertEqual(sceneAsset.cameras[0].position.z, 5, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.cameras[0].lookAt?.y ?? -1, 0.5, accuracy: 0.001)
        XCTAssertTrue(sceneAsset.cameras[0].isActive)

        XCTAssertEqual(sceneAsset.lights.count, 2)
        XCTAssertEqual(sceneAsset.lights[0].type, .directional)
        XCTAssertEqual(sceneAsset.lights[1].type, .ambient)

        XCTAssertEqual(sceneAsset.meshes.count, 1)
        XCTAssertEqual(sceneAsset.meshes[0].name, "Scene Cube")
        XCTAssertEqual(sceneAsset.meshes[0].mesh.vertices.count, 8)
        XCTAssertEqual(sceneAsset.meshes[0].position.x, 1, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.meshes[0].scale.y, 2, accuracy: 0.001)
        let material = try XCTUnwrap(sceneAsset.meshes[0].material)
        guard case .basic(let descriptor) = material else {
            return XCTFail("Expected basic material")
        }
        XCTAssertEqual(descriptor.color.x, 0.25, accuracy: 0.001)
        XCTAssertFalse(descriptor.lightingEnabled)
        XCTAssertEqual(descriptor.cullMode, .none)
        XCTAssertEqual(descriptor.specularStrength, 0.25, accuracy: 0.001)
        XCTAssertEqual(descriptor.roughness, SurfaceProperties.roughness(fromShininess: 48), accuracy: 0.001)
        XCTAssertEqual(descriptor.metallic, 0, accuracy: 0.001)
        XCTAssertEqual(descriptor.clearcoat, 0.6, accuracy: 0.001)
        XCTAssertEqual(descriptor.clearcoatRoughness, 0.18, accuracy: 0.001)
        XCTAssertEqual(descriptor.sheen, 0.35, accuracy: 0.001)
        XCTAssertEqual(descriptor.sheenTint, Vector3(0.9, 0.7, 0.6))
        XCTAssertEqual(descriptor.sheenRoughness, 0.42, accuracy: 0.001)
        XCTAssertEqual(descriptor.anisotropy, 0.65, accuracy: 0.001)
        XCTAssertEqual(descriptor.anisotropyRotation, 1.2, accuracy: 0.001)
        XCTAssertEqual(descriptor.transmission, 0.4, accuracy: 0.001)
        XCTAssertEqual(descriptor.ior, 1.33, accuracy: 0.001)
        XCTAssertEqual(descriptor.thickness, 0.2, accuracy: 0.001)
        XCTAssertEqual(descriptor.attenuationColor, Vector3(0.7, 0.9, 1.0))
        XCTAssertEqual(descriptor.attenuationDistance, 4, accuracy: 0.001)
        XCTAssertEqual(descriptor.subsurface, 0.25, accuracy: 0.001)
        XCTAssertEqual(descriptor.subsurfaceColor, Vector3(0.8, 0.45, 0.35))
        XCTAssertEqual(descriptor.subsurfaceRadius, 0.12, accuracy: 0.001)
        XCTAssertEqual(descriptor.shininess, 48, accuracy: 0.001)
    }

    func testAssemblesLoadedSceneAssetIntoRuntimeScene() async throws {
        let directory = try makeTemporaryDirectory()
        let meshURL = directory.appendingPathComponent("cube.amesh")
        let sceneURL = directory.appendingPathComponent("room.ascene")

        try Data(Self.meshJSON.utf8).write(to: meshURL)
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicMeshAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)
        let scene = Scene()
        let meshNodes = scene.addSceneAsset(sceneAsset)

        XCTAssertEqual(scene.environment.background, .color(Vector3(0.03, 0.05, 0.08), colorEncoding: .linear))
        XCTAssertEqual(scene.environment.ambientLight, .color(Vector3(0.05, 0.06, 0.07)))
        XCTAssertEqual(scene.environment.lighting, sceneAsset.environment.lighting)
        XCTAssertEqual(scene.environment.imageBasedLighting, sceneAsset.environment.imageBasedLighting)
        XCTAssertEqual(meshNodes.count, 1)
        XCTAssertEqual(meshNodes[0].name, "Scene Cube")
        XCTAssertEqual(sceneAsset.cameras.first?.aperture ?? -1, 0.12, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.cameras.first?.focusDistance ?? -1, 7.5, accuracy: 0.001)
        XCTAssertNotNil(scene.activeCamera)
        let camera = try XCTUnwrap(scene.activeCamera?.getComponent(CameraComponent.self))
        XCTAssertEqual(camera.aperture, 0.12, accuracy: 0.001)
        XCTAssertEqual(camera.focusDistance, 7.5, accuracy: 0.001)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(LightComponent.self) != nil }.count, 2)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(CameraComponent.self) != nil }.count, 1)
    }

    func testReusesMeshIdentityForRepeatedFileReference() async throws {
        let directory = try makeTemporaryDirectory()
        let meshURL = directory.appendingPathComponent("cube.amesh")
        let sceneURL = directory.appendingPathComponent("repeated.ascene")

        try Data(Self.meshJSON.utf8).write(to: meshURL)
        try Data(Self.repeatedFileSceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicMeshAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)
        XCTAssertEqual(sceneAsset.meshes.count, 2)
        XCTAssertEqual(sceneAsset.meshes[0].mesh.id, sceneAsset.meshes[1].mesh.id)

        let scene = Scene()
        let meshNodes = scene.addSceneAsset(sceneAsset)
        let firstMesh = try XCTUnwrap(meshNodes[0].getComponent(MeshComponent.self)?.mesh)
        let secondMesh = try XCTUnwrap(meshNodes[1].getComponent(MeshComponent.self)?.mesh)
        XCTAssertEqual(firstMesh.id, secondMesh.id)
    }

    func testLoadsPrimitiveSceneMeshesWithoutExternalMeshFile() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("procedural.ascene")

        try Data(Self.primitiveSceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicSceneAssetLoader()
            ])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)

        XCTAssertEqual(sceneAsset.meshes.count, 2)
        XCTAssertEqual(sceneAsset.meshes[0].mesh.vertices.count, 24)
        XCTAssertEqual(sceneAsset.meshes[0].mesh.indices.count, 36)
        XCTAssertEqual(sceneAsset.meshes[0].mesh.id, sceneAsset.meshes[1].mesh.id)
    }

    func testLoadsAndAssemblesHierarchicalSceneNodes() async throws {
        let sceneAsset = try await loadSceneAsset(Self.hierarchicalSceneJSON)

        XCTAssertEqual(sceneAsset.meshes.count, 0)
        XCTAssertEqual(sceneAsset.nodes.count, 1)
        XCTAssertEqual(sceneAsset.nodes[0].name, "Furniture Group")
        XCTAssertEqual(sceneAsset.nodes[0].position.x, 1, accuracy: 0.001)
        XCTAssertNil(sceneAsset.nodes[0].mesh)
        XCTAssertEqual(sceneAsset.nodes[0].children.count, 2)
        XCTAssertEqual(sceneAsset.nodes[0].children[0].name, "Seat")
        XCTAssertFalse(sceneAsset.nodes[0].children[0].isVisible)
        XCTAssertFalse(sceneAsset.nodes[0].children[0].isSelectable)
        XCTAssertNotNil(sceneAsset.nodes[0].children[0].mesh)
        XCTAssertEqual(sceneAsset.nodes[0].children[0].position.y, 0.5, accuracy: 0.001)
        let seatMaterial = try XCTUnwrap(sceneAsset.nodes[0].children[0].material)
        guard case .basic(let descriptor) = seatMaterial else {
            return XCTFail("Expected basic material")
        }
        XCTAssertEqual(descriptor.specularStrength, 0.5, accuracy: 0.001)

        let scene = Scene()
        let topLevelNodes = scene.addSceneAsset(sceneAsset)
        let group = try XCTUnwrap(topLevelNodes.first)
        let seat = try XCTUnwrap(group.children.first { $0.name == "Seat" })

        XCTAssertEqual(topLevelNodes.count, 1)
        XCTAssertEqual(group.children.count, 2)
        XCTAssertNotNil(seat.getComponent(MeshComponent.self))
        XCTAssertFalse(seat.isVisible)
        XCTAssertFalse(seat.isSelectable)
        XCTAssertEqual(seat.worldPosition.x, 1, accuracy: 0.001)
        XCTAssertEqual(seat.worldPosition.y, 0.5, accuracy: 0.001)
    }

    func testLoadsAndAssemblesCameraAndLightComponentsInsideSceneNodes() async throws {
        let sceneAsset = try await loadSceneAsset(Self.hierarchicalCameraLightSceneJSON)

        XCTAssertEqual(sceneAsset.nodes.count, 1)
        XCTAssertEqual(sceneAsset.nodes[0].children.count, 2)
        XCTAssertEqual(sceneAsset.nodes[0].children[0].name, "Nested Camera")
        XCTAssertNotNil(sceneAsset.nodes[0].children[0].camera)
        XCTAssertTrue(sceneAsset.nodes[0].children[0].camera?.isActive ?? false)
        XCTAssertEqual(sceneAsset.nodes[0].children[0].camera?.aperture ?? -1, 0.2, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.nodes[0].children[0].camera?.focusDistance ?? -1, 5.5, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.nodes[0].children[1].name, "Nested Light")
        XCTAssertEqual(sceneAsset.nodes[0].children[1].light?.type, .point)
        XCTAssertEqual(sceneAsset.nodes[0].children[1].light?.range ?? -1, 7, accuracy: 0.001)

        let scene = Scene()
        let topLevelNodes = scene.addSceneAsset(sceneAsset)
        let group = try XCTUnwrap(topLevelNodes.first)
        let cameraNode = try XCTUnwrap(group.children.first { $0.name == "Nested Camera" })
        let lightNode = try XCTUnwrap(group.children.first { $0.name == "Nested Light" })

        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        XCTAssertEqual(camera.aperture, 0.2, accuracy: 0.001)
        XCTAssertEqual(camera.focusDistance, 5.5, accuracy: 0.001)
        XCTAssertTrue(scene.activeCamera === cameraNode)
        XCTAssertNotNil(lightNode.getComponent(LightComponent.self))
        XCTAssertTrue(cameraNode.parent === group)
        XCTAssertTrue(lightNode.parent === group)
    }

    func testLoadsSpotLightWithShadowAndConeAngles() async throws {
        let sceneAsset = try await loadSceneAsset(Self.spotLightSceneJSON)

        XCTAssertEqual(sceneAsset.lights.count, 1)
        let spot = sceneAsset.lights[0]
        XCTAssertEqual(spot.type, .spot)
        XCTAssertTrue(spot.castsShadows)
        XCTAssertEqual(spot.sourceRadius, 0.35, accuracy: 0.0001)
        // Stored in degrees in the file, surfaced in radians on the asset.
        XCTAssertEqual(spot.innerConeAngle, 20 * .pi / 180, accuracy: 0.0001)
        XCTAssertEqual(spot.outerConeAngle, 30 * .pi / 180, accuracy: 0.0001)

        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        let lightNode = try XCTUnwrap(scene.root.children.first { $0.getComponent(LightComponent.self) != nil })
        let light = try XCTUnwrap(lightNode.getComponent(LightComponent.self))
        XCTAssertEqual(light.type, .spot)
        XCTAssertTrue(light.castsShadows)
        XCTAssertEqual(light.sourceRadius, 0.35, accuracy: 0.0001)
        XCTAssertEqual(light.outerConeAngle, 30 * .pi / 180, accuracy: 0.0001)
    }

    /// A scene mixing falloff curves must survive the format. Absent fields
    /// keep the behavior every archive written before them had, so old scenes decode unchanged.
    func testLoadsPerLightFalloffShadowTechniqueAndAngularRadius() async throws {
        let sceneAsset = try await loadSceneAsset(Self.lightFalloffSceneJSON)

        XCTAssertEqual(sceneAsset.lights.count, 3)
        let linear = sceneAsset.lights[0]
        XCTAssertEqual(linear.distanceFalloff, .linear)
        XCTAssertEqual(linear.shadowTechnique, .rayTraced)
        XCTAssertEqual(linear.angularRadius, 0.02, accuracy: 0.0001)

        let smooth = sceneAsset.lights[1]
        XCTAssertEqual(smooth.distanceFalloff, .smooth)
        XCTAssertEqual(smooth.shadowTechnique, .shadowMap, "an explicit shadowMap is a pin and stays one")

        // Third light omits all three fields entirely: the pre-serialization defaults. An absent
        // technique inherits the scene-wide one (shadow maps by default), which renders exactly as
        // the old fixed `.shadowMap` did and additionally follows a later scene-wide change.
        let legacy = sceneAsset.lights[2]
        XCTAssertEqual(legacy.distanceFalloff, .smooth)
        XCTAssertEqual(legacy.shadowTechnique, .inherit)
        XCTAssertEqual(legacy.angularRadius, 0, accuracy: 0.0001)

        // The values must reach the component the renderer actually reads, not stop at the asset.
        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        let components = scene.root.children.compactMap { $0.getComponent(LightComponent.self) }
        XCTAssertEqual(components.map(\.distanceFalloff), [.linear, .smooth, .smooth])
        XCTAssertEqual(components.map(\.shadowTechnique), [.rayTraced, .shadowMap, .inherit])
        XCTAssertEqual(components[0].angularRadius, 0.02, accuracy: 0.0001)
    }

    /// Node-attached lights take a different decode path than top-level ones; both must carry it.
    func testLoadsNodeLightFalloff() async throws {
        let sceneAsset = try await loadSceneAsset(Self.nodeLightFalloffSceneJSON)

        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        let light = try XCTUnwrap(
            scene.root.children.compactMap { $0.getComponent(LightComponent.self) }.first)
        XCTAssertEqual(light.distanceFalloff, .linear)
        XCTAssertEqual(light.shadowTechnique, .rayTraced)
        XCTAssertEqual(light.angularRadius, 0.03, accuracy: 0.0001)
    }

    /// An unknown curve is reported, not silently substituted: rendering a scene with a different
    /// falloff than it asked for is exactly the mismatch this serialization exists to remove.
    func testRejectsUnknownDistanceFalloff() async throws {
        do {
            _ = try await loadSceneAsset(Self.unknownFalloffSceneJSON)
            XCTFail("Expected an unsupported-falloff error")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case .unsupportedLightDistanceFalloff(_, let falloff, _) = error else {
                return XCTFail("Unexpected loader error: \(error)")
            }
            XCTAssertEqual(falloff, "cubic")
        }
    }

    func testLoadsHDRPLikeLightAuthoringFields() async throws {
        let sceneAsset = try await loadSceneAsset(Self.hdrpLikeLightSceneJSON)

        let topLevel = try XCTUnwrap(sceneAsset.lights.first)
        XCTAssertEqual(topLevel.type, .point)
        XCTAssertEqual(topLevel.intensity, 600, accuracy: 0.0001)
        XCTAssertEqual(topLevel.intensityUnit, .lumen)
        XCTAssertEqual(topLevel.intensityMultiplier, 0.5, accuracy: 0.0001)
        XCTAssertEqual(topLevel.luxAtDistance, 0.5, accuracy: 0.0001)
        XCTAssertEqual(topLevel.volumetricMultiplier, 0.25, accuracy: 0.0001)

        let nested = try XCTUnwrap(sceneAsset.nodes.first?.light)
        XCTAssertEqual(nested.type, .directional)
        XCTAssertEqual(nested.intensity, -2, accuracy: 0.0001)
        XCTAssertEqual(nested.intensityUnit, .ev100)
        XCTAssertEqual(nested.intensityMultiplier, 2, accuracy: 0.0001)

        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        let topLevelLightNode = try XCTUnwrap(scene.root.children.first { $0.name == "Photometric Point" })
        let topLevelLight = try XCTUnwrap(topLevelLightNode.getComponent(LightComponent.self))
        XCTAssertEqual(topLevelLight.rendererIntensity, 0.5, accuracy: 0.0001)
        XCTAssertEqual(topLevelLight.volumetricMultiplier, 0.25, accuracy: 0.0001)
    }

    func testLoadsAreaLightWithExtentAndSidedness() async throws {
        let sceneAsset = try await loadSceneAsset(Self.areaLightSceneJSON)

        XCTAssertEqual(sceneAsset.lights.count, 1)
        let area = sceneAsset.lights[0]
        XCTAssertEqual(area.type, .area)
        XCTAssertEqual(area.areaWidth, 2.5, accuracy: 0.0001)
        XCTAssertEqual(area.areaHeight, 1.25, accuracy: 0.0001)
        XCTAssertTrue(area.isTwoSided)

        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        let lightNode = try XCTUnwrap(scene.root.children.first { $0.getComponent(LightComponent.self) != nil })
        let light = try XCTUnwrap(lightNode.getComponent(LightComponent.self))
        XCTAssertEqual(light.type, .area)
        XCTAssertEqual(light.areaWidth, 2.5, accuracy: 0.0001)
        XCTAssertEqual(light.areaHeight, 1.25, accuracy: 0.0001)
        XCTAssertTrue(light.isTwoSided)
    }

    func testAreaLightExtentDefaultsWhenAbsent() async throws {
        // A minimal area light omits extent/sidedness -> 1x1 one-sided defaults.
        let area = try await loadSceneAsset(Self.minimalAreaLightSceneJSON).lights[0]
        XCTAssertEqual(area.type, .area)
        XCTAssertEqual(area.areaWidth, LightComponent.defaultAreaExtent, accuracy: 0.0001)
        XCTAssertEqual(area.areaHeight, LightComponent.defaultAreaExtent, accuracy: 0.0001)
        XCTAssertFalse(area.isTwoSided)
    }

    func testLightCastsShadowsDefaultsFalseWhenAbsent() async throws {
        let sceneAsset = try await loadSceneAsset(Self.spotLightSceneJSON)
        // The second light omits castsShadows and cone angles → safe defaults.
        XCTAssertEqual(sceneAsset.lights.count, 1)
        let directional = try await loadSceneAsset(Self.directionalNoShadowFlagSceneJSON).lights[0]
        XCTAssertEqual(directional.type, .directional)
        XCTAssertFalse(directional.castsShadows)
        XCTAssertEqual(directional.innerConeAngle, LightComponent.defaultInnerConeAngle, accuracy: 0.0001)
    }

    func testLoadsTexturedMaterialWithRelativeTextureReferences() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("textured.ascene")
        try Data(Self.texturedMaterialSceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicSceneAssetLoader()
            ])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)
        let material = try XCTUnwrap(sceneAsset.meshes.first?.material)

        guard case .textured(let descriptor) = material else {
            return XCTFail("Expected textured material")
        }

        XCTAssertEqual(descriptor.color.x, 0.8, accuracy: 0.001)
        XCTAssertEqual(descriptor.color.y, 0.9, accuracy: 0.001)
        XCTAssertEqual(descriptor.color.z, 1.0, accuracy: 0.001)
        XCTAssertFalse(descriptor.lightingEnabled)
        XCTAssertEqual(descriptor.specularStrength, 0.45, accuracy: 0.001)
        XCTAssertEqual(descriptor.roughness, 0.65, accuracy: 0.001)
        XCTAssertEqual(descriptor.metallic, 0.2, accuracy: 0.001)
        XCTAssertEqual(descriptor.shininess, SurfaceProperties.shininess(fromRoughness: 0.65), accuracy: 0.001)
        XCTAssertEqual(descriptor.cullMode, .none)
        XCTAssertEqual(
            descriptor.diffuseTexture?.url.lastPathComponent,
            "checker_albedo.png"
        )
        XCTAssertEqual(
            descriptor.diffuseTexture?.url,
            directory.appendingPathComponent("textures/checker_albedo.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.diffuseTexture?.colorEncoding, .sRGB)
        XCTAssertEqual(
            descriptor.specularTexture?.url,
            directory.appendingPathComponent("textures/checker_specular.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.specularTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.normalTexture?.url,
            directory.appendingPathComponent("textures/checker_normal.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.normalTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.roughnessTexture?.url,
            directory.appendingPathComponent("textures/checker_roughness.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.roughnessTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.metallicTexture?.url,
            directory.appendingPathComponent("textures/checker_metallic.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.metallicTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.ambientOcclusionTexture?.url,
            directory.appendingPathComponent("textures/checker_ao.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.ambientOcclusionTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.occlusionRoughnessMetallicTexture?.url,
            directory.appendingPathComponent("textures/checker_orm.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.occlusionRoughnessMetallicTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.emissionTexture?.url,
            directory.appendingPathComponent("textures/checker_emission.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.emissionTexture?.colorEncoding, .linear)
        XCTAssertEqual(
            descriptor.displacementTexture?.url,
            directory.appendingPathComponent("textures/checker_displacement.png").standardizedFileURL
        )
        XCTAssertEqual(descriptor.displacementTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.uvTransform.scale, Vector2(2, 3))
        XCTAssertEqual(descriptor.uvTransform.offset, Vector2(0.25, 0.5))
        XCTAssertEqual(descriptor.textureFactors.roughness, 0.75)
        XCTAssertEqual(descriptor.textureFactors.metallic, 0.5)
        XCTAssertEqual(descriptor.textureFactors.ambientOcclusionStrength, 0.25)
        XCTAssertEqual(descriptor.textureFactors.displacementScale, 0.08)
    }

    func testLoadsMaterialAssetReferenceThroughRegistry() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("external-material.ascene")
        let materialURL = directory.appendingPathComponent("material.mtlx")
        try Data(Self.externalMaterialSceneJSON.utf8).write(to: sceneURL)
        try Data(MaterialXMaterialAssetLoaderTests.materialX.utf8).write(to: materialURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                MaterialXMaterialAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)
        let material = try XCTUnwrap(sceneAsset.meshes.first?.material)

        guard case .textured(let descriptor) = material else {
            return XCTFail("Expected textured material from external asset")
        }

        XCTAssertEqual(descriptor.diffuseTexture?.url, directory.appendingPathComponent("wood_BaseColor.jpg").standardizedFileURL)
        XCTAssertEqual(descriptor.normalTexture?.url, directory.appendingPathComponent("wood_Normal.png").standardizedFileURL)
        XCTAssertEqual(descriptor.roughnessTexture?.url, directory.appendingPathComponent("wood_Roughness.jpg").standardizedFileURL)
        XCTAssertEqual(descriptor.metallicTexture?.url, directory.appendingPathComponent("wood_Metallic.jpg").standardizedFileURL)
    }

    func testMissingMaterialAssetReferenceDegradesToFallbackInsteadOfFailing() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("missing-material.ascene")
        let sceneJSON = """
        {
          "version": 1,
          "nodes": [
            {
              "name": "Orphaned Cube",
              "primitive": { "type": "cube" },
              "material": { "asset": "../Assets/Materials/Missing.amaterial" },
              "children": [
                {
                  "name": "Orphaned Child",
                  "primitive": { "type": "cube" },
                  "material": { "asset": "../Assets/Materials/Missing.amaterial" }
                }
              ]
            }
          ]
        }
        """
        try Data(sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicMaterialAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )

        // The scene must load despite the dangling reference.
        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)
        let node = try XCTUnwrap(sceneAsset.nodes.first)

        // Both referencing nodes fall back to the magenta missing-asset material.
        for material in [node.material, node.children.first?.material] {
            guard case .basic(let descriptor) = try XCTUnwrap(material) else {
                return XCTFail("Expected basic fallback material")
            }
            XCTAssertEqual(descriptor.color, Vector3(1, 0, 1))
        }

        // Each unresolved reference is reported with its path and owner. Child
        // nodes resolve before their parent's material, so they report first.
        XCTAssertEqual(sceneAsset.issues.count, 2)
        XCTAssertEqual(sceneAsset.issues[0].kind, .missingMaterialAsset)
        XCTAssertEqual(sceneAsset.issues[0].path, "nodes[0].children[0].material.asset")
        XCTAssertEqual(sceneAsset.issues[0].ownerName, "Orphaned Child")
        XCTAssertEqual(sceneAsset.issues[0].referencedPath, "../Assets/Materials/Missing.amaterial")
        XCTAssertEqual(sceneAsset.issues[1].path, "nodes[0].material.asset")
        XCTAssertEqual(sceneAsset.issues[1].ownerName, "Orphaned Cube")
    }

    func testMissingMeshFileReferenceDegradesToMeshlessNodeInsteadOfFailing() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("missing-mesh.ascene")
        let sceneJSON = """
        {
          "version": 1,
          "nodes": [
            {
              "name": "Ghost",
              "mesh": "../Generated/Meshes/Gone.amesh",
              "position": [1, 2, 3],
              "children": [
                { "name": "Survivor", "primitive": { "type": "cube" } }
              ]
            }
          ]
        }
        """
        try Data(sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicMeshAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )

        // The scene must load; the node keeps its transform and children but
        // has no geometry.
        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)
        let node = try XCTUnwrap(sceneAsset.nodes.first)

        XCTAssertNil(node.mesh)
        XCTAssertEqual(node.position, Vector3(1, 2, 3))
        XCTAssertEqual(node.children.count, 1)
        XCTAssertEqual(node.children.first?.name, "Survivor")
        XCTAssertNotNil(node.children.first?.mesh)

        XCTAssertEqual(sceneAsset.issues.count, 1)
        XCTAssertEqual(sceneAsset.issues[0].kind, .missingMeshFile)
        XCTAssertEqual(sceneAsset.issues[0].path, "nodes[0].mesh")
        XCTAssertEqual(sceneAsset.issues[0].ownerName, "Ghost")
        XCTAssertEqual(sceneAsset.issues[0].referencedPath, "../Generated/Meshes/Gone.amesh")
    }

    func testValidSceneLoadReportsNoIssues() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("clean.ascene")
        let sceneJSON = """
        {
          "version": 1,
          "nodes": [
            { "name": "Cube", "primitive": { "type": "cube" } }
          ]
        }
        """
        try Data(sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)

        XCTAssertTrue(sceneAsset.issues.isEmpty)
    }

    func testLoadsProceduralSceneMeshFromRegisteredGenerator() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("custom-procedural.ascene")

        try Data(Self.customProceduralSceneJSON.utf8).write(to: sceneURL)

        let proceduralMeshes = ProceduralMeshGeneratorRegistry()
        proceduralMeshes.register(TestPanelMeshGenerator())

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicSceneAssetLoader(proceduralMeshes: proceduralMeshes)
            ])
        )

        let sceneAsset = try await runtime.loadSceneAsset(at: sceneURL)

        XCTAssertEqual(sceneAsset.meshes.count, 1)
        XCTAssertEqual(sceneAsset.meshes[0].name, "Generated Panel")
        XCTAssertEqual(sceneAsset.meshes[0].mesh.vertices.count, 4)
        XCTAssertEqual(sceneAsset.meshes[0].mesh.indices.count, 6)
    }

    func testLoadsExplicitVersionOneSceneFile() async throws {
        let sceneAsset = try await loadSceneAsset(Self.versionedSceneJSON)

        XCTAssertEqual(sceneAsset.meshes.count, 1)
        XCTAssertEqual(sceneAsset.meshes[0].name, "Versioned Cube")
    }

    func testReportsPathForUnsupportedSceneVersion() async throws {
        do {
            _ = try await loadSceneAsset(Self.unsupportedVersionSceneJSON)
            XCTFail("Expected unsupported scene version error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(error, .unsupportedSceneVersion(path: "version", version: 2))
        }
    }

    func testReportsPathForMeshEntryWithoutSource() async throws {
        do {
            _ = try await loadSceneAsset(Self.missingMeshSourceSceneJSON)
            XCTFail("Expected invalid mesh source error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(error, .invalidMeshSource(path: "meshes[0]", name: "Missing Source"))
        }
    }

    func testReportsPathForMeshEntryWithMultipleSources() async throws {
        do {
            _ = try await loadSceneAsset(Self.multipleMeshSourcesSceneJSON)
            XCTFail("Expected invalid mesh source error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(error, .invalidMeshSource(path: "meshes[0]", name: "Ambiguous Source"))
        }
    }

    func testReportsPathForUnsupportedProceduralType() async throws {
        do {
            _ = try await loadSceneAsset(Self.unknownProceduralSceneJSON)
            XCTFail("Expected unsupported procedural type error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(
                error,
                .unsupportedProceduralType(
                    path: "meshes[0].procedural.type",
                    type: "missing.generator",
                    name: "Unknown Procedural"
                )
            )
        }
    }

    func testReportsPathForInvalidMeshVectorLength() async throws {
        do {
            _ = try await loadSceneAsset(Self.invalidMeshVectorSceneJSON)
            XCTFail("Expected invalid vector length error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(error, .invalidVectorLength(path: "meshes[0].position", expected: 3, actual: 2))
        }
    }

    func testReportsPathForUnsupportedMaterialType() async throws {
        do {
            _ = try await loadSceneAsset(Self.unsupportedMaterialSceneJSON)
            XCTFail("Expected unsupported material type error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(
                error,
                .unsupportedMaterialType(path: "meshes[0].material.type", type: "toon", name: "Bad Material")
            )
        }
    }

    func testReportsPathForUnsupportedMaterialCullMode() async throws {
        do {
            _ = try await loadSceneAsset(Self.unsupportedMaterialCullModeSceneJSON)
            XCTFail("Expected unsupported material cull mode error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(
                error,
                .unsupportedMaterialCullMode(path: "meshes[0].material.cullMode", mode: "both", name: "Bad Cull")
            )
        }
    }

    func testReportsPathForUnsupportedLightType() async throws {
        do {
            _ = try await loadSceneAsset(Self.unsupportedLightSceneJSON)
            XCTFail("Expected unsupported light type error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(
                error,
                .unsupportedLightType(path: "lights[0].type", type: "tube", name: "Bad Light")
            )
        }
    }

    func testReportsPathForUnsupportedBackgroundColorEncoding() async throws {
        do {
            _ = try await loadSceneAsset(Self.unsupportedBackgroundColorEncodingSceneJSON)
            XCTFail("Expected unsupported color encoding error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(
                error,
                .unsupportedColorEncoding(path: "environment.background.colorEncoding", encoding: "display-p3")
            )
        }
    }

    func testLoadsProceduralSkyBackground() async throws {
        let sceneAsset = try await loadSceneAsset(Self.proceduralSkySceneJSON)

        XCTAssertEqual(
            sceneAsset.environment.background,
            .proceduralSky(
                ProceduralSky(
                    zenithColor: Vector3(0.1, 0.2, 0.3),
                    horizonColor: Vector3(0.4, 0.5, 0.6),
                    groundColor: Vector3(0.7, 0.8, 0.9),
                    colorEncoding: .linear,
                    sunDirection: Vector3(0, 1, 0),
                    sunColor: Vector3(1.0, 0.5, 0.25),
                    sunIntensity: 0.75,
                    sunGlowExponent: 256,
                    noiseLayers: [
                        ProceduralSkyNoiseLayer(
                            isEnabled: true,
                            seed: 7,
                            color: Vector3(0.2, 0.1, 0.6),
                            opacity: 0.35,
                            scale: 5,
                            coverage: 0.4,
                            softness: 0.2,
                            drift: Vector2(0.01, -0.02),
                            blendMode: .additive
                        ),
                        ProceduralSkyNoiseLayer(
                            isEnabled: true,
                            seed: 8,
                            color: Vector3(0.7, 0.65, 0.55),
                            opacity: 0.5,
                            scale: 12,
                            coverage: 0.65,
                            softness: 0.15,
                            drift: Vector2(-0.02, 0.01),
                            blendMode: .multiply
                        )
                    ],
                    stars: ProceduralSkyStars(
                        isEnabled: true,
                        seed: 42,
                        density: 0.2,
                        brightness: 3.5,
                        size: 0.18,
                        color: Vector3(0.8, 0.9, 1.0)
                    )
                )
            )
        )
    }

    /// Every tone-mapping mode name the editor serializer writes must load back. This is the seam the
    /// normalized-ACES addition missed: the enum case existed, the editor serialized it, and this loader
    /// threw `unsupportedRenderSetting` on the scene it had just saved.
    func testLoadsEveryToneMappingModeName() async throws {
        let namesByMode: [(String, RendererToneMappingMode)] = [
            ("none", .none),
            ("reinhard", .reinhard),
            ("acesApproximation", .acesApproximation),
            ("acesApproximationNormalized", .acesApproximationNormalized),
            ("aces_normalized", .acesApproximationNormalized)
        ]
        for (name, expected) in namesByMode {
            let json = """
            {"formatVersion": 1, "nodes": [],
             "renderSettings": {"toneMapping": "\(name)"}}
            """
            let sceneAsset = try await loadSceneAsset(json)
            XCTAssertEqual(sceneAsset.renderSettings.toneMappingMode, expected, "name: \(name)")
        }
        // The write side must emit only names the read side accepts — allCases keeps this exhaustive
        // when the enum grows again.
        for mode in RendererToneMappingMode.allCases {
            let name: String
            switch mode {
            case .none: name = "none"
            case .reinhard: name = "reinhard"
            case .acesApproximation: name = "acesApproximation"
            case .acesApproximationNormalized: name = "acesApproximationNormalized"
            case .highlightRolloff: name = "highlightRolloff"
            }
            let json = """
            {"formatVersion": 1, "nodes": [],
             "renderSettings": {"toneMapping": "\(name)"}}
            """
            let sceneAsset = try await loadSceneAsset(json)
            XCTAssertEqual(sceneAsset.renderSettings.toneMappingMode, mode)
        }
    }

    /// Both reduced-resolution effects spell ``RendererUpsampleFilter`` the same way, and an
    /// unrecognized spelling is a path-aware load error rather than a silent fallback.
    func testLoadsEveryUpsampleFilterNameAndRejectsUnknownOnes() async throws {
        for (name, expected) in [("bilinear", RendererUpsampleFilter.bilinear),
                                 ("depthAware", .depthAware),
                                 ("depth_aware", .depthAware)] {
            let json = """
            {"formatVersion": 1, "nodes": [], "renderSettings": {
              "volumetric": {"upsampleFilter": "\(name)"},
              "ambientOcclusion": {"upsampleFilter": "\(name)"}}}
            """
            let sceneAsset = try await loadSceneAsset(json)
            XCTAssertEqual(sceneAsset.renderSettings.volumetric.upsampleFilter, expected, "name: \(name)")
            XCTAssertEqual(sceneAsset.renderSettings.ambientOcclusion.upsampleFilter, expected, "name: \(name)")
        }

        do {
            _ = try await loadSceneAsset("""
            {"formatVersion": 1, "nodes": [],
             "renderSettings": {"volumetric": {"upsampleFilter": "cubic"}}}
            """)
            XCTFail("An unknown upsample filter must fail the load")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case let .unsupportedRenderSetting(path, value) = error else {
                return XCTFail("Unexpected loader error: \(error)")
            }
            XCTAssertEqual(path, "renderSettings.volumetric.upsampleFilter")
            XCTAssertEqual(value, "cubic")
        }
    }

    func testLoadsSceneRenderSettings() async throws {
        let sceneAsset = try await loadSceneAsset(Self.renderSettingsSceneJSON)

        XCTAssertEqual(sceneAsset.renderSettings.includesPostProcessing, true)
        XCTAssertEqual(sceneAsset.renderSettings.exposure, 0.35, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.renderSettings.toneMappingMode, .acesApproximation)
        XCTAssertEqual(sceneAsset.renderSettings.bloom.quality, .mipChain)
        XCTAssertEqual(sceneAsset.renderSettings.bloom.intensity, 1.8, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.renderSettings.colorGrading.isEnabled, true)
        XCTAssertEqual(sceneAsset.renderSettings.colorGrading.tint, Vector3(1, 0.94, 0.86))
        XCTAssertEqual(sceneAsset.renderSettings.colorGrading.vignetteIntensity, 0.22, accuracy: 0.001)
        XCTAssertEqual(sceneAsset.renderSettings.ambientOcclusion.isEnabled, true)
        XCTAssertEqual(sceneAsset.renderSettings.ambientOcclusion.technique, .gtao)
        XCTAssertEqual(sceneAsset.renderSettings.ambientOcclusion.denoiseStrength, 0.6, accuracy: 0.001)

        // World-look blocks (volumetric/fog/shadow) ride along so the editor reproduces the
        // authored image; omitted fields keep renderer defaults.
        XCTAssertEqual(sceneAsset.renderSettings.volumetric.isEnabled, true)
        XCTAssertEqual(sceneAsset.renderSettings.volumetric.scattering, 0.01, accuracy: 0.0001)
        XCTAssertEqual(sceneAsset.renderSettings.volumetric.sampleCount, 32)
        XCTAssertEqual(sceneAsset.renderSettings.volumetric.resolutionScale, 1, accuracy: 0.0001)
        XCTAssertEqual(sceneAsset.renderSettings.fog.isEnabled, true)
        XCTAssertEqual(sceneAsset.renderSettings.fog.density, 0.02, accuracy: 0.0001)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.strength, 1.0, accuracy: 0.0001)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.mapSize, 4096)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.cascadeCount, 4)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.softness, 1.5, accuracy: 0.0001)
        XCTAssertEqual(sceneAsset.renderSettings.volumetric.upsampleFilter, .bilinear)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.spotShadowMapSize, 2048)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.allowsRayTracedShadows, false)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.rayTracedShadowSamplesPerLight, 4)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.rayTracedShadowDenoise, false)
        // The init-time slice budgets are not scene state: an .ascene never moves them.
        XCTAssertEqual(
            sceneAsset.renderSettings.shadow.maxPointShadowLights,
            RendererShadowSettings().maxPointShadowLights
        )

        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        XCTAssertEqual(scene.renderSettings, sceneAsset.renderSettings)
    }

    /// Shadow map sizes are quantized, not free numbers. A hand-edited size loads (it is not an
    /// error) as the resolution the renderer allocates, so what the scene holds is what it renders.
    func testUnsupportedShadowMapSizesLoadAsTheResolutionTheRendererAllocates() async throws {
        let sceneAsset = try await loadSceneAsset("""
        {"version": 1, "nodes": [],
         "renderSettings": {"shadow": {"mapSize": 3152, "spotShadowMapSize": 1600}}}
        """)

        XCTAssertEqual(sceneAsset.renderSettings.shadow.mapSize, 2048)
        XCTAssertEqual(sceneAsset.renderSettings.shadow.spotShadowMapSize, 1024)
    }

    func testProceduralSkyBackgroundFallsBackToDefaultsForMissingFields() async throws {
        let sceneAsset = try await loadSceneAsset(Self.sparseProceduralSkySceneJSON)

        XCTAssertEqual(sceneAsset.environment.background, .proceduralSky(ProceduralSky()))
    }

    func testReportsPathForUnsupportedSkyNoiseBlendMode() async throws {
        do {
            _ = try await loadSceneAsset(Self.unsupportedSkyNoiseBlendModeSceneJSON)
            XCTFail("Expected unsupported sky noise blend mode error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(
                error,
                .unsupportedSkyNoiseBlendMode(path: "environment.background.noiseLayers[0].blendMode", mode: "screen")
            )
        }
    }

    func testLoadsLegacyHsceneReferencingHmesh() async throws {
        // Projects authored before the .ascene/.amesh rename must still open: same JSON,
        // old extensions. Regression for the missing migration that left them unloadable.
        let directory = try makeTemporaryDirectory()
        let meshURL = directory.appendingPathComponent("cube.hmesh")
        let sceneURL = directory.appendingPathComponent("room.hscene")

        try Data(Self.meshJSON.utf8).write(to: meshURL)
        try Data(Self.legacySceneJSON.utf8).write(to: sceneURL)

        let registry = AssetRegistry(loaders: [
            AtomicMeshAssetLoader(),
            AtomicSceneAssetLoader()
        ])
        let context = AssetLoadingContext(registry: registry)

        let asset = try await registry.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene),
            context: context
        )

        guard case .scene(let sceneAsset) = asset else {
            return XCTFail("Expected scene asset")
        }
        XCTAssertEqual(sceneAsset.meshes.count, 1)
        XCTAssertEqual(sceneAsset.meshes[0].name, "Legacy Cube")
        XCTAssertEqual(sceneAsset.meshes[0].mesh.vertices.count, 8)
    }

    private static let legacySceneJSON = """
    {
      "meshes": [
        {
          "name": "Legacy Cube",
          "mesh": "cube.hmesh",
          "position": [0, 0, 0]
        }
      ]
    }
    """

    func testInlineMaterialColorEncodingInLegacyAndValueLoaders() async throws {
        let directory = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("colors.ascene")
        let progress = AsyncStream<SceneBuildProgress>.makeStream(bufferingPolicy: .bufferingNewest(1))
        defer { progress.continuation.finish() }
        for kind in ["basic", "textured"] {
            for (field, expected) in [("", ColorEncoding.sRGB), (", \"colorEncoding\": \"srgb\"", .sRGB),
                                      (", \"colorEncoding\": \"sRGB\"", .sRGB), (", \"colorEncoding\": \"linear\"", .linear)] {
                let json = """
                { "version": 1, "nodes": [{ "name": "Surface", "procedural": { "type": "cube" },
                  "material": { "type": "\(kind)", "color": [0.125, 0.25, 0.5]\(field) } }] }
                """
                try Data(json.utf8).write(to: url)
                let legacy = try await loadSceneAsset(json)
                let product = try await AtomicSceneBuildProductLoader().loadSceneBuildProduct(
                    SceneBuildProductLoadRequest(url: url), reporter: .init(continuation: progress.continuation))
                for scene in [legacy, product.sceneAsset] {
                    let material = try XCTUnwrap(scene.nodes.first?.material)
                    switch material {
                    case .basic(let descriptor):
                        XCTAssertEqual(kind, "basic")
                        XCTAssertEqual(descriptor.colorEncoding, expected)
                        XCTAssertEqual(descriptor.color, Vector3(0.125, 0.25, 0.5))
                    case .textured(let descriptor):
                        XCTAssertEqual(kind, "textured")
                        XCTAssertEqual(descriptor.colorEncoding, expected)
                        XCTAssertEqual(descriptor.color, Vector3(0.125, 0.25, 0.5))
                    }
                }
            }
        }
    }

    func testUnsupportedInlineMaterialEncodingReportsExactPath() async throws {
        for kind in ["basic", "textured"] {
            do {
                _ = try await loadSceneAsset("""
                { "version": 1, "nodes": [{ "name": "Surface", "procedural": { "type": "cube" },
                  "material": { "type": "\(kind)", "colorEncoding": "display-p3" } }] }
                """)
                XCTFail("Expected unsupported color encoding")
            } catch let error as AtomicSceneAssetLoaderError {
                XCTAssertEqual(error, .unsupportedColorEncoding(path: "nodes[0].material.colorEncoding", encoding: "display-p3"))
            }
        }
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func loadSceneAsset(
        _ sceneJSON: String,
        loaders: [any AssetLoader]? = nil
    ) async throws -> SceneAsset {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("invalid.ascene")
        try Data(sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(SceneLoaderStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: loaders ?? [AtomicSceneAssetLoader()])
        )
        return try await runtime.loadSceneAsset(at: sceneURL)
    }

    private static let meshJSON = """
    {
      "vertices": [
        { "position": [-0.5, -0.5, -0.5] },
        { "position": [0.5, -0.5, -0.5] },
        { "position": [0.5, 0.5, -0.5] },
        { "position": [-0.5, 0.5, -0.5] },
        { "position": [-0.5, -0.5, 0.5] },
        { "position": [0.5, -0.5, 0.5] },
        { "position": [0.5, 0.5, 0.5] },
        { "position": [-0.5, 0.5, 0.5] }
      ],
      "indices": [0, 1, 2, 0, 2, 3]
    }
    """

    private static let sceneJSON = """
    {
      "environment": {
        "background": {
          "type": "color",
          "color": [0.03, 0.05, 0.08],
          "colorEncoding": "linear"
        },
        "ambient": [0.05, 0.06, 0.07],
        "lighting": {
          "color": [0.9, 0.95, 1.0],
          "colorEncoding": "sRGB",
          "intensity": 0.18
        },
        "imageBasedLighting": {
          "diffuseColor": [0.6, 0.7, 0.8],
          "specularColor": [1.0, 0.9, 0.75],
          "colorEncoding": "sRGB",
          "diffuseIntensity": 0.12,
          "specularIntensity": 0.32
        }
      },
      "cameras": [
        {
          "name": "Viewer Camera",
          "position": [0, 1.5, 5],
          "lookAt": [0, 0.5, 0],
          "fov": 55,
          "aperture": 0.12,
          "focusDistance": 7.5,
          "active": true
        }
      ],
      "lights": [
        {
          "name": "Key Light",
          "type": "directional",
          "color": [1, 0.95, 0.85],
          "intensity": 1.2,
          "rotation": [-0.7, -0.4, 0]
        },
        {
          "name": "Ambient",
          "type": "ambient",
          "color": [0.2, 0.24, 0.28],
          "intensity": 0.5
        }
      ],
      "meshes": [
        {
          "name": "Scene Cube",
          "mesh": "cube.amesh",
          "position": [1, 0, -1],
          "scale": [1, 2, 1],
          "material": {
            "type": "basic",
            "color": [0.25, 0.5, 0.75],
            "lightingEnabled": false,
            "specularStrength": 0.25,
            "shininess": 48,
            "clearcoat": 0.6,
            "clearcoatRoughness": 0.18,
            "sheen": 0.35,
            "sheenTint": [0.9, 0.7, 0.6],
            "sheenRoughness": 0.42,
            "anisotropy": 0.65,
            "anisotropyRotation": 1.2,
            "transmission": 0.4,
            "ior": 1.33,
            "thickness": 0.2,
            "attenuationColor": [0.7, 0.9, 1.0],
            "attenuationDistance": 4,
            "subsurface": 0.25,
            "subsurfaceColor": [0.8, 0.45, 0.35],
            "subsurfaceRadius": 0.12,
            "cullMode": "none"
          }
        }
      ]
    }
    """

    private static let repeatedFileSceneJSON = """
    {
      "meshes": [
        {
          "name": "First Cube",
          "mesh": "cube.amesh",
          "position": [0, 0, 0]
        },
        {
          "name": "Second Cube",
          "mesh": "cube.amesh",
          "position": [1, 0, 0]
        }
      ]
    }
    """

    private static let primitiveSceneJSON = """
    {
      "meshes": [
        {
          "name": "Generated Wall",
          "primitive": { "type": "cube" },
          "position": [0, 0, 0],
          "scale": [2, 1, 0.1]
        },
        {
          "name": "Generated Cabinet",
          "primitive": { "type": "cube" },
          "position": [1, 0, 0],
          "scale": [0.5, 0.8, 0.5]
        }
      ]
    }
    """

    private static let spotLightSceneJSON = """
    {
      "lights": [
        {
          "name": "Spot",
          "type": "spot",
          "color": [1, 0.9, 0.8],
          "intensity": 2.5,
          "range": 12,
          "sourceRadius": 0.35,
          "castsShadows": true,
          "innerConeAngle": 20,
          "outerConeAngle": 30,
          "position": [0, 4, 0],
          "rotation": [-1.5708, 0, 0]
        }
      ]
    }
    """

    private static let lightFalloffSceneJSON = """
    {
      "lights": [
        {
          "name": "Torch",
          "type": "point",
          "range": 8,
          "distanceFalloff": "linear",
          "shadowTechnique": "rayTraced",
          "angularRadius": 0.02,
          "castsShadows": true
        },
        {
          "name": "Lamp",
          "type": "point",
          "range": 6,
          "distanceFalloff": "smooth",
          "shadowTechnique": "shadowMap"
        },
        {
          "name": "Legacy",
          "type": "point",
          "range": 4
        }
      ]
    }
    """

    private static let nodeLightFalloffSceneJSON = """
    {
      "nodes": [
        {
          "name": "TorchNode",
          "light": {
            "type": "point",
            "range": 8,
            "distanceFalloff": "linear",
            "shadowTechnique": "rayTraced",
            "angularRadius": 0.03,
            "castsShadows": true
          }
        }
      ]
    }
    """

    private static let unknownFalloffSceneJSON = """
    {
      "lights": [
        { "name": "Odd", "type": "point", "distanceFalloff": "cubic" }
      ]
    }
    """

    private static let hdrpLikeLightSceneJSON = """
    {
      "lights": [
        {
          "name": "Photometric Point",
          "type": "point",
          "intensity": 600,
          "intensityUnit": "lumen",
          "intensityMultiplier": 0.5,
          "luxAtDistance": 0.5,
          "range": 12,
          "volumetricMultiplier": 0.25
        }
      ],
      "nodes": [
        {
          "name": "EV Sun",
          "light": {
            "type": "directional",
            "intensity": -2,
            "intensityUnit": "ev100",
            "intensityMultiplier": 2
          }
        }
      ]
    }
    """

    private static let areaLightSceneJSON = """
    {
      "lights": [
        {
          "name": "Softbox",
          "type": "area",
          "color": [1, 1, 1],
          "intensity": 4,
          "range": 15,
          "areaWidth": 2.5,
          "areaHeight": 1.25,
          "isTwoSided": true,
          "position": [0, 4, 0],
          "rotation": [-1.5708, 0, 0]
        }
      ]
    }
    """

    private static let minimalAreaLightSceneJSON = """
    {
      "lights": [
        { "name": "Softbox", "type": "area" }
      ]
    }
    """

    private static let directionalNoShadowFlagSceneJSON = """
    {
      "lights": [
        {
          "name": "Sun",
          "type": "directional",
          "color": [1, 1, 1],
          "intensity": 1.2,
          "rotation": [-0.7, 0.2, 0]
        }
      ]
    }
    """

    private static let hierarchicalSceneJSON = """
    {
      "nodes": [
        {
          "name": "Furniture Group",
          "position": [1, 0, 0],
          "children": [
            {
              "name": "Seat",
              "visible": false,
              "selectable": false,
              "procedural": { "type": "cube" },
              "position": [0, 0.5, 0],
              "scale": [2, 0.5, 1],
              "material": {
                "type": "basic",
                "color": [0.2, 0.4, 0.8]
              }
            },
            {
              "name": "Back",
              "procedural": { "type": "cube" },
              "position": [0, 1, -0.45],
              "scale": [2, 1, 0.1]
            }
          ]
        }
      ]
    }
    """

    private static let hierarchicalCameraLightSceneJSON = """
    {
      "nodes": [
        {
          "name": "Rig",
          "children": [
            {
              "name": "Nested Camera",
              "position": [0, 2, 5],
              "camera": {
                "fov": 70,
                "near": 0.2,
                "far": 300,
                "aperture": 0.2,
                "focusDistance": 5.5,
                "active": true
              }
            },
            {
              "name": "Nested Light",
              "position": [1, 2, 3],
              "light": {
                "type": "point",
                "color": [1, 0.8, 0.6],
                "intensity": 2,
                "range": 7
              }
            }
          ]
        }
      ]
    }
    """

    private static let customProceduralSceneJSON = """
    {
      "meshes": [
        {
          "name": "Generated Panel",
          "procedural": {
            "type": "test.panel",
            "data": {
              "width": 2,
              "height": 1
            }
          },
          "position": [0, 0, 0]
        }
      ]
    }
    """

    private static let texturedMaterialSceneJSON = """
    {
      "meshes": [
        {
          "name": "Textured Panel",
          "procedural": { "type": "cube" },
          "material": {
            "type": "textured",
            "color": [0.8, 0.9, 1.0],
            "diffuseTexture": "textures/checker_albedo.png",
            "specularTexture": "textures/checker_specular.png",
            "normalTexture": "textures/checker_normal.png",
            "roughnessTexture": "textures/checker_roughness.png",
            "metallicTexture": "textures/checker_metallic.png",
            "ambientOcclusionTexture": "textures/checker_ao.png",
            "occlusionRoughnessMetallicTexture": "textures/checker_orm.png",
            "emissionTexture": "textures/checker_emission.png",
            "displacementTexture": "textures/checker_displacement.png",
            "uvTransform": {
              "scale": [2, 3],
              "offset": [0.25, 0.5]
            },
            "textureFactors": {
              "roughness": 0.75,
              "metallic": 0.5,
              "ambientOcclusionStrength": 0.25,
              "displacementScale": 0.08
            },
            "lightingEnabled": false,
            "specularStrength": 0.45,
            "roughness": 0.65,
            "metallic": 0.2,
            "shininess": 64,
            "cullMode": "none"
          }
        }
      ]
    }
    """

    private static let externalMaterialSceneJSON = """
    {
      "meshes": [
        {
          "name": "Material Asset Cube",
          "procedural": { "type": "cube" },
          "material": {
            "asset": "material.mtlx"
          }
        }
      ]
    }
    """

    private static let versionedSceneJSON = """
    {
      "version": 1,
      "meshes": [
        {
          "name": "Versioned Cube",
          "procedural": { "type": "cube" }
        }
      ]
    }
    """

    private static let unsupportedVersionSceneJSON = """
    {
      "version": 2,
      "meshes": [
        {
          "name": "Future Cube",
          "procedural": { "type": "cube" }
        }
      ]
    }
    """

    private static let missingMeshSourceSceneJSON = """
    {
      "meshes": [
        {
          "name": "Missing Source",
          "position": [0, 0, 0]
        }
      ]
    }
    """

    private static let multipleMeshSourcesSceneJSON = """
    {
      "meshes": [
        {
          "name": "Ambiguous Source",
          "mesh": "cube.amesh",
          "procedural": { "type": "cube" }
        }
      ]
    }
    """

    private static let unknownProceduralSceneJSON = """
    {
      "meshes": [
        {
          "name": "Unknown Procedural",
          "procedural": { "type": "missing.generator" }
        }
      ]
    }
    """

    private static let invalidMeshVectorSceneJSON = """
    {
      "meshes": [
        {
          "name": "Bad Position",
          "procedural": { "type": "cube" },
          "position": [1, 2]
        }
      ]
    }
    """

    private static let unsupportedMaterialSceneJSON = """
    {
      "meshes": [
        {
          "name": "Bad Material",
          "procedural": { "type": "cube" },
          "material": { "type": "toon" }
        }
      ]
    }
    """

    private static let unsupportedMaterialCullModeSceneJSON = """
    {
      "meshes": [
        {
          "name": "Bad Cull",
          "procedural": { "type": "cube" },
          "material": { "type": "basic", "cullMode": "both" }
        }
      ]
    }
    """

    private static let unsupportedLightSceneJSON = """
    {
      "lights": [
        {
          "name": "Bad Light",
          "type": "tube"
        }
      ]
    }
    """

    private static let unsupportedBackgroundColorEncodingSceneJSON = """
    {
      "environment": {
        "background": {
          "type": "color",
          "color": [0.1, 0.2, 0.3],
          "colorEncoding": "display-p3"
        }
      }
    }
    """

    private static let proceduralSkySceneJSON = """
    {
      "environment": {
        "background": {
          "type": "proceduralSky",
          "zenithColor": [0.1, 0.2, 0.3],
          "horizonColor": [0.4, 0.5, 0.6],
          "groundColor": [0.7, 0.8, 0.9],
          "colorEncoding": "linear",
          "sunDirection": [0.0, 1.0, 0.0],
          "sunColor": [1.0, 0.5, 0.25],
          "sunIntensity": 0.75,
          "sunGlowExponent": 256,
          "noiseLayers": [
            {
              "isEnabled": true,
              "seed": 7,
              "color": [0.2, 0.1, 0.6],
              "opacity": 0.35,
              "scale": 5,
              "coverage": 0.4,
              "softness": 0.2,
              "drift": [0.01, -0.02],
              "blendMode": "additive"
            },
            {
              "isEnabled": true,
              "seed": 8,
              "color": [0.7, 0.65, 0.55],
              "opacity": 0.5,
              "scale": 12,
              "coverage": 0.65,
              "softness": 0.15,
              "drift": [-0.02, 0.01],
              "blendMode": "multiply"
            }
          ],
          "stars": {
            "isEnabled": true,
            "seed": 42,
            "density": 0.2,
            "brightness": 3.5,
            "size": 0.18,
            "color": [0.8, 0.9, 1.0]
          }
        }
      }
    }
    """

    private static let unsupportedSkyNoiseBlendModeSceneJSON = """
    {
      "environment": {
        "background": {
          "type": "proceduralSky",
          "noiseLayers": [
            {
              "blendMode": "screen"
            }
          ]
        }
      }
    }
    """

    private static let sparseProceduralSkySceneJSON = """
    {
      "environment": {
        "background": {
          "type": "proceduralSky"
        }
      }
    }
    """

    private static let renderSettingsSceneJSON = """
    {
      "renderSettings": {
        "includesPostProcessing": true,
        "exposure": 0.35,
        "toneMapping": "aces",
        "bloom": {
          "isEnabled": true,
          "threshold": 0.65,
          "intensity": 1.8,
          "radius": 3.2,
          "softKnee": 0.3,
          "quality": "mipChain"
        },
        "colorGrading": {
          "isEnabled": true,
          "tint": [1.0, 0.94, 0.86],
          "saturation": 1.15,
          "contrast": 1.08,
          "lift": 0.02,
          "vignetteIntensity": 0.22,
          "vignetteRadius": 1.1,
          "vignetteSoftness": 0.55
        },
        "ambientOcclusion": {
          "isEnabled": true,
          "intensity": 0.5,
          "radius": 9,
          "bias": 0.01,
          "radiusMode": "world",
          "worldRadius": 0.75,
          "resolutionScale": 0.5,
          "denoise": 0.6,
          "technique": "gtao",
          "quality": "high"
        },
        "volumetric": {
          "isEnabled": true,
          "scattering": 0.01,
          "absorption": 0.0012,
          "anisotropy": 0.3,
          "ambientColor": [0.5, 0.56, 0.66],
          "ambientIntensity": 0.0025,
          "maxDistance": 120,
          "sampleCount": 32,
          "heightFalloff": 0.045,
          "height": 0,
          "resolutionScale": 1,
          "jitterStrength": 1,
          "upsampleFilter": "bilinear"
        },
        "fog": {
          "isEnabled": true,
          "color": [0.2, 0.22, 0.25],
          "density": 0.02,
          "startDistance": 8,
          "maxOpacity": 0.9
        },
        "shadow": {
          "mapSize": 4096,
          "strength": 1.0,
          "softness": 1.5,
          "cascadeCount": 4,
          "spotShadowMapSize": 2048,
          "allowsRayTracedShadows": false,
          "rayTracedShadowSamplesPerLight": 4,
          "rayTracedShadowDenoise": false
        }
      }
    }
    """
}

@MainActor
private final class SceneLoaderStubRenderer: Renderer {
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

@MainActor
private final class TestPanelMeshGenerator: ProceduralMeshGenerator {
    let type = "test.panel"

    func makeMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset {
        let parameters = try source.decodeParameters(as: Parameters.self)
        let halfWidth = parameters.width * 0.5
        let halfHeight = parameters.height * 0.5
        let vertices = [
            Vertex(position: Vector3(-halfWidth, -halfHeight, 0), color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1)),
            Vertex(position: Vector3(-halfWidth, halfHeight, 0), color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1)),
            Vertex(position: Vector3(halfWidth, halfHeight, 0), color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1)),
            Vertex(position: Vector3(halfWidth, -halfHeight, 0), color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1))
        ]
        return MeshAsset(vertices: vertices, indices: [0, 3, 2, 0, 2, 1])
    }

    private struct Parameters: Decodable {
        var width: Float
        var height: Float
    }
}

/// The scene-wide shadow technique and the authored anti-aliasing: codec round trips and defaults.
@MainActor
final class SceneRenderSettingsAuthoringTests: XCTestCase {
    private func load(_ json: String) async throws -> SceneAsset {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("SceneRenderSettingsAuthoringTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("Scene.ascene")
        try json.data(using: .utf8)!.write(to: url)
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: url, requestedKind: .scene), context: AssetLoadingContext(registry: registry))
        guard case .scene(let asset) = loaded else { throw CocoaError(.coderInvalidValue) }
        return asset
    }

    /// An archive with no `renderSettings.shadow.technique` and no `antiAliasing` — every archive
    /// written before the fields existed — decodes to shadow maps and "not authored".
    func testArchiveWithoutTheNewFieldsKeepsTodaysDefaults() async throws {
        let asset = try await load("""
        { "version": 1, "nodes": [], "lights": [ { "name": "Sun", "type": "directional", "castsShadows": true } ] }
        """)
        XCTAssertEqual(asset.renderSettings.shadow.technique, .shadowMap)
        XCTAssertNil(asset.renderSettings.antiAliasing)
        XCTAssertEqual(asset.lights.first?.shadowTechnique, .inherit)
    }

    func testSceneWideTechniqueAndAntiAliasingDecode() async throws {
        let asset = try await load("""
        { "version": 1, "nodes": [],
          "renderSettings": {
            "shadow": { "technique": "rayTraced" },
            "antiAliasing": { "mode": "temporal", "temporalFeedback": 0.8 }
          } }
        """)
        XCTAssertEqual(asset.renderSettings.shadow.technique, .rayTraced)
        XCTAssertEqual(asset.renderSettings.antiAliasing?.mode, .temporal)
        XCTAssertEqual(asset.renderSettings.antiAliasing?.temporalFeedback ?? 0, 0.8, accuracy: 0.0001)

        let msaa = try await load("""
        { "version": 1, "nodes": [], "renderSettings": { "antiAliasing": { "mode": "msaa", "samples": 2 } } }
        """)
        XCTAssertEqual(msaa.renderSettings.antiAliasing?.mode, .msaa(2))
    }

    /// `inherit` is not a scene-wide value: the loader reports it instead of substituting.
    func testSceneWideInheritIsRejected() async throws {
        do {
            _ = try await load("""
            { "version": 1, "nodes": [], "renderSettings": { "shadow": { "technique": "inherit" } } }
            """)
            XCTFail("expected the loader to reject a scene-wide 'inherit'")
        } catch {
            // expected
        }
    }

    /// Applying scene settings pushes an authored anti-aliasing to the renderer and leaves the
    /// renderer's own choice alone when the scene does not say.
    func testApplyingSceneSettingsHonoursAuthoredAntiAliasingOnly() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)

        renderer.applySceneRenderSettings(SceneRenderSettings())
        XCTAssertEqual(renderer.antiAliasing.mode, .temporal, "an unauthored scene leaves the host's AA")

        renderer.applySceneRenderSettings(SceneRenderSettings(antiAliasing: RendererAntiAliasingSettings(mode: .msaa(2))))
        XCTAssertEqual(renderer.antiAliasing.mode, .msaa(2))
    }
}
