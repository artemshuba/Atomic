import XCTest
@testable import AtomicBase

@MainActor
final class DynamicFrameCaptureContractTests: XCTestCase {
    private func fixture(indexed: Bool) throws -> (Scene, CameraComponent, SceneRenderCollector) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)
        scene.addMesh(name: "Stable mesh", mesh: Primitives.cube())
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = indexed
        return (scene, try XCTUnwrap(cameraNode.getComponent(CameraComponent.self)), collector)
    }

    func testWarmRenameRefreshesRasterAndHybridDiagnosticNames() throws {
        let (scene, camera, collector) = try fixture(indexed: true)
        let node = try XCTUnwrap(scene.root.children.first { $0.name == "Stable mesh" })
        let first = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera),
                                        camera: camera, capturesRayTracedSceneSnapshot: true)
        let geometryRevision = scene.revisions.geometryRevision
        node.name = "Renamed mesh"
        let second = RenderFrameSnapshot(reusingItemStoresFrom: first,
            submission: collector.collect(scene: scene, camera: camera), camera: camera,
            settings: first.settings, target: first.target, time: 1)
        XCTAssertEqual(second.visibleItems.first?.nodeName, "Renamed mesh")
        XCTAssertEqual(second.shadowItems.first?.nodeName, "Renamed mesh")
        XCTAssertEqual(second.rayTracedSceneSnapshot?.items.first?.nodeName, "Renamed mesh")
        XCTAssertEqual(first.visibleItems.first?.nodeName, "Stable mesh")
        XCTAssertEqual(first.rayTracedSceneSnapshot?.items.first?.nodeName, "Stable mesh")
        XCTAssertEqual(scene.revisions.geometryRevision, geometryRevision)
        let revision = scene.revisions.contentRevision
        node.name = "Renamed mesh"
        XCTAssertEqual(scene.revisions.contentRevision, revision, "Identical rename must not invalidate")
        let third = RenderFrameSnapshot(reusingItemStoresFrom: second,
            submission: collector.collect(scene: scene, camera: camera), camera: camera,
            settings: first.settings, target: first.target, time: 2)
        XCTAssertTrue(third.reusedItemStores)
    }

    func testEveryLightValueSetterReachesWarmGraphAndIndexCaptures() throws {
        typealias Edit = (@MainActor (LightComponent) -> Void, @MainActor (RenderLight) -> Void)
        let edits: [Edit] = [
            ({ $0.type = .spot }, { XCTAssertEqual($0.type, .spot) }),
            ({ $0.color = Vector3(0.2, 0.3, 0.4) }, { XCTAssertEqual($0.color, Vector3(0.2, 0.3, 0.4)) }),
            ({ $0.intensity = 3 }, { XCTAssertEqual($0.intensity, 3) }),
            ({ $0.intensityUnit = .candela }, { XCTAssertEqual($0.intensity, 4 * 4 * .pi / 600, accuracy: 0.00001) }),
            ({ $0.intensityMultiplier = 0.25 }, { XCTAssertEqual($0.intensity, 1) }),
            ({ $0.range = 30 }, { XCTAssertEqual($0.range, 30) }),
            ({ $0.distanceFalloff = .linear }, { XCTAssertEqual($0.distanceFalloff, .linear) }),
            ({ $0.intensityUnit = .lux; $0.luxAtDistance = 3 },
             { XCTAssertEqual($0.intensity, 4 * 9 * 4 * .pi / 600, accuracy: 0.00001) }),
            ({ $0.sourceRadius = 0.3 }, { XCTAssertEqual($0.sourceRadius, 0.3) }),
            ({ $0.castsShadows = true }, { XCTAssertTrue($0.castsShadows) }),
            ({ $0.shadowTechnique = .rayTraced }, { XCTAssertEqual($0.shadowTechnique, .rayTraced) }),
            ({ $0.angularRadius = 0.04 }, { XCTAssertEqual($0.angularRadius, 0.04) }),
            ({ $0.participatesInVolumetrics = false },
             { XCTAssertFalse($0.participatesInVolumetrics); XCTAssertEqual($0.volumetricMultiplier, 0) }),
            ({ $0.volumetricMultiplier = 0.4 }, { XCTAssertEqual($0.volumetricMultiplier, 0.4) }),
            ({ $0.innerConeAngle = 0.1 }, { XCTAssertEqual($0.innerConeAngle, 0.1) }),
            ({ $0.outerConeAngle = 0.2 }, { XCTAssertEqual($0.outerConeAngle, 0.2) }),
            ({ $0.areaWidth = 2 }, { XCTAssertEqual($0.areaWidth, 2) }),
            ({ $0.areaHeight = 3 }, { XCTAssertEqual($0.areaHeight, 3) }),
            ({ $0.isTwoSided = true }, { XCTAssertTrue($0.isTwoSided) })
        ]
        for indexed in [false, true] {
            for (edit, check) in edits {
                let (scene, camera, collector) = try fixture(indexed: indexed)
                let node = scene.addLight(type: .point, intensity: 4)
                let light = try XCTUnwrap(node.getComponent(LightComponent.self))
                _ = collector.collect(scene: scene, camera: camera)
                let geometryRevision = scene.revisions.geometryRevision
                edit(light)
                let warm = collector.collect(scene: scene, camera: camera)
                check(try XCTUnwrap(warm.lights.first))
                XCTAssertTrue(collector.lastCollectWasCacheHit, "A light value is not geometry invalidation")
                XCTAssertEqual(scene.revisions.geometryRevision, geometryRevision)
                let cold = SceneRenderCollector().collect(scene: scene, camera: camera)
                XCTAssertEqual(warm.lights, cold.lights)
            }
        }
    }

    func testAmbientCaptureNeverAccumulatesThePreviousFrame() throws {
        for indexed in [false, true] {
            let (scene, camera, collector) = try fixture(indexed: indexed)
            let lightNode = scene.addLight(type: .ambient, color: Vector3(0.1, 0.1, 0.1), intensity: 0.25)
            let light = try XCTUnwrap(lightNode.getComponent(LightComponent.self))
            for _ in 0..<3 {
                let captured = collector.collect(scene: scene, camera: camera)
                XCTAssertEqual(captured.ambientLight.x, 0.105, accuracy: 0.00001)
            }
            light.intensityMultiplier = 0
            XCTAssertEqual(collector.collect(scene: scene, camera: camera).ambientLight, Vector3(0.08, 0.08, 0.08))
            light.type = .point
            XCTAssertEqual(collector.collect(scene: scene, camera: camera).lights.count, 1)
        }
    }

    func testBillboardSettersAndHierarchyVisibilityRefreshWithoutMovingCamera() throws {
        for indexed in [false, true] {
            let (scene, camera, collector) = try fixture(indexed: indexed)
            let parent = scene.addNode(name: "Effects")
            let node = Node(name: "Sprite")
            parent.addChild(node)
            let billboard = BillboardComponent()
            node.addComponent(billboard)
            _ = collector.collect(scene: scene, camera: camera)
            billboard.size = 2
            billboard.color = Vector3(0.2, 0.4, 0.6)
            billboard.alpha = 0.5
            billboard.rotationRadians = 0.7
            billboard.spriteFrame = 3
            billboard.spriteSheet = ParticleSpriteSheet(columns: 4, rows: 1)
            billboard.blendMode = .additive
            billboard.shape = .softCircle
            billboard.isDepthTested = false
            node.position = Vector3(2, 1, 0)
            let warm = collector.collect(scene: scene, camera: camera)
            let batch = try XCTUnwrap(warm.particleBatches.first)
            let particle = try XCTUnwrap(batch.instances.first)
            XCTAssertEqual(particle.worldPosition, Vector3(2, 1, 0))
            XCTAssertEqual(particle.size, 2)
            XCTAssertEqual(particle.color, Vector3(0.2, 0.4, 0.6))
            XCTAssertEqual(particle.alpha, 0.5)
            XCTAssertEqual(particle.rotationRadians, 0.7)
            XCTAssertEqual(particle.spriteFrame, 3)
            XCTAssertEqual(batch.blendMode, .additive)
            XCTAssertEqual(batch.shape, .softCircle)
            XCTAssertFalse(batch.isDepthTested)
            XCTAssertTrue(collector.lastCollectWasCacheHit)
            XCTAssertEqual(warm.particleBatches,
                           SceneRenderCollector().collect(scene: scene, camera: camera).particleBatches)
            billboard.isVisible = false
            XCTAssertTrue(collector.collect(scene: scene, camera: camera).particleBatches.isEmpty)
            billboard.isVisible = true
            parent.isVisible = false
            XCTAssertTrue(collector.collect(scene: scene, camera: camera).particleBatches.isEmpty)
            parent.isVisible = true
            XCTAssertEqual(collector.collect(scene: scene, camera: camera).particleBatches.count, 1)
            node.removeComponent(billboard)
            XCTAssertTrue(collector.collect(scene: scene, camera: camera).particleBatches.isEmpty)
        }
    }

    func testEmitterResetAndSimulationReachTheWarmCapture() throws {
        for indexed in [false, true] {
            let (scene, camera, collector) = try fixture(indexed: indexed)
            let node = scene.addNode(name: "Emitter")
            let emitter = ParticleEmitterComponent(isEmitting: false)
            emitter.initialSpeed = 0
            emitter.acceleration = Vector3(0, -2, 0)
            emitter.lifetime = 10
            node.addComponent(emitter)
            _ = collector.collect(scene: scene, camera: camera)
            emitter.emitBurst(2)
            let initial = collector.collect(scene: scene, camera: camera)
            XCTAssertEqual(initial.particleBatches.first?.instances.count, 2)
            scene.update(0.5)
            let moved = collector.collect(scene: scene, camera: camera)
            XCTAssertLessThan(try XCTUnwrap(moved.particleBatches.first?.instances.first).worldPosition.y, 0)
            emitter.reset()
            XCTAssertTrue(collector.collect(scene: scene, camera: camera).particleBatches.isEmpty)
        }
    }

    func testLightAndParticleEditsReuseMeshStoresAndRefreshHybridRTValues() throws {
        let (scene, camera, collector) = try fixture(indexed: true)
        let lightNode = scene.addLight(type: .point, intensity: 4)
        let light = try XCTUnwrap(lightNode.getComponent(LightComponent.self))
        let billboard = BillboardComponent()
        scene.addNode(name: "Sprite").addComponent(billboard)
        let first = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera),
                                        camera: camera, capturesRayTracedSceneSnapshot: true)
        light.intensityMultiplier = 0.25
        billboard.spriteFrame = 2
        camera.aperture = 0.2
        camera.focusDistance = 17
        let next = collector.collect(scene: scene, camera: camera)
        let frame = RenderFrameSnapshot(reusingItemStoresFrom: first, submission: next, camera: camera,
                                        settings: first.settings, target: first.target, time: 1)
        XCTAssertTrue(collector.lastCollectWasCacheHit)
        XCTAssertTrue(frame.reusedItemStores)
        XCTAssertEqual(frame.lights.first?.intensity, 1)
        XCTAssertEqual(frame.rayTracedSceneSnapshot?.lights.first?.intensity, 1)
        XCTAssertEqual(frame.rayTracedSceneSnapshot?.camera.aperture, 0.2)
        XCTAssertEqual(frame.rayTracedSceneSnapshot?.camera.focusDistance, 17)
        XCTAssertEqual(frame.particleBatches.first?.instances.first?.spriteFrame, 2)
        XCTAssertEqual(first.lights.first?.intensity, 4)
        XCTAssertEqual(first.particleBatches.first?.instances.first?.spriteFrame, 0)
        XCTAssertEqual(first.rayTracedSceneSnapshot?.camera.aperture, 0)
    }

    func testMaterialUniformAndCullPolicyHaveSeparateInvalidation() throws {
        for indexed in [false, true] {
            let (scene, camera, collector) = try fixture(indexed: indexed)
            let material = BasicMaterial(color: Vector3(0.2, 0.2, 0.2))
            scene.addMesh(name: "Edited", mesh: Primitives.cube(), material: material)
            let first = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera), camera: camera)
            let revision = scene.revisions.geometryRevision
            material.roughness = 0.8
            var next = collector.collect(scene: scene, camera: camera)
            XCTAssertTrue(collector.lastCollectWasCacheHit)
            let frame = RenderFrameSnapshot(reusingItemStoresFrom: first, submission: next, camera: camera,
                                            settings: first.settings, target: first.target, time: 1)
            let changed = try XCTUnwrap(frame.visibleItems.first { $0.nodeName == "Edited" })
            guard case .basic(let captured) = changed.material else { return XCTFail("Expected basic material") }
            XCTAssertEqual(captured.surface.roughness, 0.8)
            XCTAssertFalse(frame.reusedItemStores, "Changed uniforms require new material values")
            XCTAssertEqual(scene.revisions.geometryRevision, revision)
            material.cullMode = .none
            next = collector.collect(scene: scene, camera: camera)
            XCTAssertFalse(collector.lastCollectWasCacheHit, "Cull policy is a cached ordering input")
            let cold = SceneRenderCollector().collect(scene: scene, camera: camera)
            XCTAssertEqual(next.renderItems.map(\.renderSortKey), cold.renderItems.map(\.renderSortKey))
            let capturedAfterCull = RenderFrameSnapshot(submission: next, camera: camera)
            XCTAssertEqual(capturedAfterCull.visibleItems.first { $0.nodeName == "Edited" }?.material.cullMode, MaterialCullMode.none)
        }
    }

    func testEveryTextureSlotRefreshesResidencyAndFrozenMaterials() throws {
        let slots: [(ReferenceWritableKeyPath<TextureMaterial, TextureReference?>,
                     KeyPath<RenderTextureMaterialSnapshot, TextureReference?>)] = [
            (\.diffuseTexture, \.diffuseTexture), (\.specularTexture, \.specularTexture),
            (\.normalTexture, \.normalTexture), (\.roughnessTexture, \.roughnessTexture),
            (\.metallicTexture, \.metallicTexture), (\.ambientOcclusionTexture, \.ambientOcclusionTexture),
            (\.occlusionRoughnessMetallicTexture, \.occlusionRoughnessMetallicTexture),
            (\.emissionTexture, \.emissionTexture), (\.lightmapTexture, \.lightmapTexture),
            (\.displacementTexture, \.displacementTexture)
        ]
        for indexed in [false, true] {
            for (authoring, captured) in slots {
                let (scene, camera, collector) = try fixture(indexed: indexed)
                let material = TextureMaterial()
                scene.addMesh(name: "Textured", mesh: Primitives.cube(), material: material)
                let initial = RenderFrameSnapshot(
                    submission: collector.collect(scene: scene, camera: camera), camera: camera)
                let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false,
                                                initialBytes: [0, 255, 0, 255])
                let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
                material[keyPath: authoring] = reference
                let next = collector.collect(scene: scene, camera: camera)
                XCTAssertTrue(collector.lastCollectWasCacheHit)
                XCTAssertTrue(next.activeTextureReferences.contains(reference))
                let frame = RenderFrameSnapshot(reusingItemStoresFrom: initial, submission: next, camera: camera,
                                                settings: initial.settings, target: initial.target, time: 1)
                guard case .texture(let texture) = try XCTUnwrap(
                    frame.visibleItems.first { $0.nodeName == "Textured" }).material else {
                    return XCTFail("Expected texture material")
                }
                XCTAssertEqual(texture[keyPath: captured], reference)
                XCTAssertEqual(texture[keyPath: captured]?.dynamicFrameSnapshot?.revision, 0)
                XCTAssertFalse(initial.activeTextureReferences.contains(reference))
            }
        }
    }

    func testSharedDynamicRevisionAgreesAcrossRasterShadowRTParticlesAndResidency() throws {
        let (scene, camera, collector) = try fixture(indexed: true)
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false,
                                        initialBytes: [255, 0, 0, 255])
        let reference = TextureReference.dynamic(asset, colorEncoding: .linear)
        scene.addMesh(name: "Shared", mesh: Primitives.cube(), material: TextureMaterial(diffuse: reference))
        scene.addNode(name: "Sprite").addComponent(BillboardComponent(texture: reference))
        let first = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera),
                                        camera: camera, capturesRayTracedSceneSnapshot: true)
        XCTAssertTrue(asset.replaceSlice([0, 255, 0, 255]))
        let next = collector.collect(scene: scene, camera: camera)
        let frame = RenderFrameSnapshot(reusingItemStoresFrom: first, submission: next, camera: camera,
                                        settings: first.settings, target: first.target, time: 1)
        XCTAssertFalse(frame.reusedItemStores)
        for store in [frame.visibleItems, frame.shadowItems] {
            guard case .texture(let material) = try XCTUnwrap(store.first { $0.nodeName == "Shared" }).material else {
                return XCTFail("Expected texture material")
            }
            XCTAssertEqual(material.diffuseTexture?.dynamicFrameSnapshot?.revision, 1)
        }
        guard case .texture(let material) = try XCTUnwrap(
            frame.rayTracedSceneSnapshot?.items.first { $0.nodeName == "Shared" }).material else {
            return XCTFail("Expected RT texture material")
        }
        XCTAssertEqual(material.diffuseTexture?.dynamicFrameSnapshot?.revision, 1)
        XCTAssertEqual(frame.particleBatches.first?.texture?.dynamicFrameSnapshot?.revision, 1)
        XCTAssertEqual(frame.activeTextureReferences.first?.dynamicFrameSnapshot?.revision, 1)
        XCTAssertEqual(first.activeTextureReferences.first?.dynamicFrameSnapshot?.revision, 0)
        XCTAssertEqual(first.particleBatches.first?.texture?.dynamicFrameSnapshot?.revision, 0)
    }

    func testLightSelectionChangeIsReportedOnAGeometryCacheHit() throws {
        let (scene, camera, collector) = try fixture(indexed: true)
        collector.maxLights = 1
        let first = scene.addLight(type: .point, intensity: 1)
        let second = scene.addLight(type: .point, intensity: 2)
        XCTAssertEqual(collector.collect(scene: scene, camera: camera).lights.first?.nodeID, ObjectIdentifier(second))
        try XCTUnwrap(first.getComponent(LightComponent.self)).intensity = 20
        let next = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(collector.lastCollectWasCacheHit)
        XCTAssertEqual(next.lights.first?.nodeID, ObjectIdentifier(first))
        XCTAssertEqual(next.lightSelectionChangeCount, 2)
        XCTAssertEqual(collector.collect(scene: scene, camera: camera).lightSelectionChangeCount, 0)
    }
}
