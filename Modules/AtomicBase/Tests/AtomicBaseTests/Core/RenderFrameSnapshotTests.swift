import XCTest
@testable import AtomicBase

final class RenderFrameSnapshotTests: XCTestCase {
    @MainActor
    func testRasterFrameSnapshotCapturesResourceKeysWithoutGeometryCopies() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.cube()
        let material = BasicMaterial(color: Vector3(0.2, 0.4, 0.6), roughness: 0.7)
        scene.addMesh(name: "Raster Item", mesh: mesh, material: material)

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)

        assertSendable(snapshot)
        XCTAssertEqual(snapshot.visibleItems.count, 1)
        let item = try XCTUnwrap(snapshot.visibleItems.first)
        XCTAssertEqual(item.nodeName, "Raster Item")
        XCTAssertEqual(item.mesh.meshID, mesh.id)
        XCTAssertEqual(item.mesh.contentVersion, mesh.contentVersion)
        XCTAssertEqual(item.vertexCount, mesh.vertices.count)
        XCTAssertEqual(item.triangleCount, mesh.indices.count / 3)
        XCTAssertEqual(snapshot.sceneVertexCount, mesh.vertices.count)
        XCTAssertEqual(snapshot.sceneTriangleCount, mesh.indices.count / 3)

        guard case .basic(let materialSnapshot) = item.material else {
            return XCTFail("Expected a basic material snapshot")
        }
        XCTAssertEqual(materialSnapshot.surface.baseColor, Vector3(0.2, 0.4, 0.6))
        XCTAssertEqual(materialSnapshot.surface.roughness, 0.7, accuracy: 0.000_001)
    }

    @MainActor
    func testRasterRenderItemStoreKeepsHotDerivedFieldsInSyncWithColdMaterial() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // A solid caster and a portal backdrop (never a shadow caster) exercise the derived flags.
        scene.addMesh(name: "Solid", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6)))
        scene.addMesh(name: "Portal", mesh: Primitives.cube(), material: PortalBackdropMaterial())

        let store = RenderFrameSnapshot.make(scene: scene, camera: camera).visibleItems
        XCTAssertEqual(store.hot.count, store.cold.count, "hot/cold arrays must be parallel")
        XCTAssertEqual(store.count, store.hot.count)
        XCTAssertGreaterThan(store.hot.count, 0)

        for index in store.hot.indices {
            let hot = store.hot[index]
            let material = store.cold[index].material
            // Structure-of-arrays parallelism: the hot item's cold cursor must be its own position.
            XCTAssertEqual(hot.coldIndex, index)
            // Derived material policy must be a faithful projection of the cold material.
            XCTAssertEqual(hot.cullMode, material.cullMode)
            XCTAssertEqual(hot.rasterTransmission, material.rasterTransmission)
            XCTAssertEqual(hot.materialKind, material.kind)
            XCTAssertEqual(hot.depthPolicyHash, material.rasterDepthPolicyHash)
            XCTAssertEqual(hot.reducesResolution, material.reducesRasterResolution)
            let expectedCastsShadow = material.rasterTransmission <= 0.001 && material.kind != .portalBackdrop
            XCTAssertEqual(hot.castsShadow, expectedCastsShadow)
            // The façade recombines the parallel entry without altering the values.
            let facade = store[index]
            XCTAssertEqual(facade.objectID, hot.objectID)
            XCTAssertEqual(facade.mesh, hot.mesh)
            XCTAssertEqual(facade.nodeName, store.cold[index].nodeName)
            XCTAssertEqual(facade.material, material)
        }

        XCTAssertTrue(store.hot.contains { $0.materialKind == .portalBackdrop && !$0.castsShadow },
                      "portal backdrop must be classified as a non-caster")
        XCTAssertTrue(store.hot.contains { $0.materialKind != .portalBackdrop && $0.castsShadow },
                      "solid opaque mesh must be classified as a shadow caster")
    }

    @MainActor
    func testRasterFrameSnapshotFreezesMaterialValuesButOnlyReferencesMeshVersion() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial(color: Vector3(0.1, 0.2, 0.3))
        let node = scene.addMesh(name: "Mutable", mesh: Primitives.cube(), material: material)
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let item = try XCTUnwrap(snapshot.visibleItems.first)

        let capturedMeshGeneration = meshComponent.mesh.contentVersion
        material.color = Vector3(1, 0, 0)
        var mesh = meshComponent.mesh
        mesh.vertices[0].position = Vector3(9, 9, 9)
        meshComponent.mesh = mesh

        XCTAssertEqual(item.mesh.contentVersion, capturedMeshGeneration)
        guard case .basic(let materialSnapshot) = item.material else {
            return XCTFail("Expected a basic material snapshot")
        }
        XCTAssertEqual(materialSnapshot.surface.baseColor, Vector3(0.1, 0.2, 0.3))
    }

    @MainActor
    func testRasterFrameSnapshotCapturesRendererSettingsForWorkerBoundary() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial())
        let settings = RenderFrameSettingsSnapshot(
            debugViewMode: .roughness,
            exposure: 2.5,
            toneMappingMode: .reinhard,
            fog: RendererFogSettings(isEnabled: true, color: Vector3(0.1, 0.2, 0.3), density: 0.05),
            bloom: RendererBloomSettings(isEnabled: true, threshold: 1.5, intensity: 2, radius: 3, softKnee: 0.4),
            colorGrading: RendererColorGradeSettings(isEnabled: true, saturation: 0.65, contrast: 1.2),
            ambientOcclusion: RendererAmbientOcclusionSettings(isEnabled: true, intensity: 0.7, radius: 3),
            specularAntialiasing: RendererSpecularAntialiasingSettings(
                isEnabled: false,
                strength: 0.25,
                maxRoughnessIncrease: 0.1
            ),
            shadowSettings: RendererShadowSettings(isEnabled: false),
            viewportGrid: RendererViewportGridSettings(isEnabled: false),
            viewportOverlays: RendererViewportOverlaySettings(
                icons: [
                    RendererOverlayIcon(id: 42, glyph: .camera, worldPosition: Vector3(1, 2, 3), color: Vector3(1, 0, 0))
                ],
                billboardBatches: [
                    RendererOverlayBillboardBatch(
                        instances: [
                            RendererOverlayBillboard(
                                id: 99,
                                worldPosition: Vector3(4, 5, 6),
                                color: Vector3(0.2, 0.3, 0.4),
                                alpha: 0.75,
                                sizeInPixels: 14,
                                rotationRadians: 0.25
                            )
                        ],
                        depthMode: .alwaysVisible,
                        blendMode: .additive,
                        shape: .quad,
                        revision: 8
                    )
                ],
                lines3DRevision: 7
            ),
            objectOutlines: RendererObjectOutlineSettings(
                targetIDs: [RendererObjectID(node: scene.root)],
                color: Vector3(1, 0.5, 0.25)
            ),
            isWireframeModeEnabled: true
        )
        let target = RenderFrameTargetSnapshot(
            width: 640,
            height: 360,
            sampleCount: 4,
            colorFormat: .extendedLinear,
            depthStencilFormat: .depth32Float
        )

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera, settings: settings, target: target, time: 3.25)

        XCTAssertEqual(snapshot.settings.debugViewMode, .roughness)
        XCTAssertEqual(snapshot.settings.exposure, 2.5, accuracy: 0.000_001)
        XCTAssertEqual(snapshot.settings.toneMappingMode, .reinhard)
        XCTAssertTrue(snapshot.settings.fog.isEnabled)
        XCTAssertTrue(snapshot.settings.bloom.isEnabled)
        XCTAssertEqual(snapshot.settings.bloom.threshold, 1.5, accuracy: 0.000_001)
        XCTAssertEqual(snapshot.settings.bloom.intensity, 2, accuracy: 0.000_001)
        XCTAssertTrue(snapshot.settings.colorGrading.isEnabled)
        XCTAssertEqual(snapshot.settings.colorGrading.saturation, 0.65, accuracy: 0.000_001)
        XCTAssertTrue(snapshot.settings.ambientOcclusion.isEnabled)
        XCTAssertEqual(snapshot.settings.ambientOcclusion.radius, 3, accuracy: 0.000_001)
        XCTAssertFalse(snapshot.settings.specularAntialiasing.isEnabled)
        XCTAssertEqual(snapshot.settings.specularAntialiasing.strength, 0.25, accuracy: 0.000_001)
        XCTAssertEqual(snapshot.settings.specularAntialiasing.maxRoughnessIncrease, 0.1, accuracy: 0.000_001)
        XCTAssertFalse(snapshot.settings.shadowSettings.isEnabled)
        XCTAssertEqual(snapshot.settings.viewportGrid?.isEnabled, false)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.icons.first?.id, 42)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.billboardBatches.first?.instances.first?.id, 99)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.billboardBatches.first?.depthMode, .alwaysVisible)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.billboardBatches.first?.blendMode, .additive)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.billboardBatches.first?.shape, .quad)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.billboardBatches.first?.revision, 8)
        XCTAssertEqual(snapshot.settings.viewportOverlays?.lines3DRevision, 7)
        XCTAssertEqual(snapshot.settings.objectOutlines?.targetIDs, Set([RendererObjectID(node: scene.root)]))
        XCTAssertEqual(snapshot.settings.objectOutlines?.color, Vector3(1, 0.5, 0.25))
        XCTAssertTrue(snapshot.settings.isWireframeModeEnabled)
        XCTAssertEqual(snapshot.target.width, 640)
        XCTAssertEqual(snapshot.target.height, 360)
        XCTAssertEqual(snapshot.target.sampleCount, 4)
        XCTAssertEqual(snapshot.target.colorFormat, .extendedLinear)
        XCTAssertEqual(snapshot.target.depthStencilFormat, .depth32Float)
        XCTAssertEqual(snapshot.time, 3.25, accuracy: 0.000_001)
    }

    @MainActor
    func testRasterFrameSnapshotPreservesPortalBackdropMaterialForRasterWorker() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = PortalBackdropMaterial(
            layers: [
                PortalBackdropLayer(
                    texture: TextureReference.file(URL(fileURLWithPath: "/tmp/layer.png")),
                    scrollVelocity: Vector2(0.1, 0.2),
                    opacity: 0.7
                )
            ],
            fallbackColor: Vector3(0.1, 0.2, 0.3),
            colorEncoding: .linear,
            cullMode: .none
        )
        scene.addMesh(name: "Portal", mesh: Primitives.quad(size: 2), material: material)

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let item = try XCTUnwrap(snapshot.visibleItems.first)

        guard case .portalBackdrop(let materialSnapshot) = item.material else {
            return XCTFail("Expected a raster portal backdrop snapshot")
        }
        XCTAssertEqual(materialSnapshot.layers.count, 1)
        XCTAssertEqual(materialSnapshot.layers[0].scrollVelocity, Vector2(0.1, 0.2))
        XCTAssertEqual(materialSnapshot.layers[0].opacity, 0.7, accuracy: 0.000_001)
        XCTAssertEqual(materialSnapshot.fallbackColor, Vector3(0.1, 0.2, 0.3))
        XCTAssertEqual(materialSnapshot.colorEncoding, .linear)
        XCTAssertEqual(materialSnapshot.cullMode, .none)
    }

    @MainActor
    func testRasterFrameSnapshotCapturesShadowItemsAndLightsForWorkerBoundary() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.cube()
        let material = BasicMaterial(color: Vector3(0.2, 0.3, 0.4), roughness: 0.45)
        let caster = scene.addMesh(name: "Shadow Caster", mesh: mesh, material: material, castsShadows: true)
        let light = scene.addLight(name: "Shadow Spot", type: .spot, range: 12, castsShadows: true)

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)

        let shadowItem = try XCTUnwrap(snapshot.shadowItems.first)
        XCTAssertEqual(shadowItem.objectID, RendererObjectID(node: caster))
        XCTAssertEqual(shadowItem.mesh.meshID, mesh.id)
        guard case .basic(let materialSnapshot) = shadowItem.material else {
            return XCTFail("Expected a basic material snapshot")
        }
        XCTAssertEqual(materialSnapshot.surface.baseColor, Vector3(0.2, 0.3, 0.4))
        XCTAssertEqual(materialSnapshot.surface.roughness, 0.45, accuracy: 0.000_001)

        let renderLight = try XCTUnwrap(snapshot.lights.first)
        XCTAssertEqual(renderLight.type, .spot)
        XCTAssertTrue(renderLight.castsShadows)
        XCTAssertEqual(renderLight.nodeID, ObjectIdentifier(light))
    }

    func testRasterFrameSnapshotSourceDoesNotStoreLiveSceneObjectsOrGeometryArrays() throws {
        let source = try String(contentsOf: renderFrameSnapshotSourceURL(), encoding: .utf8)

        XCTAssertFalse(source.contains("let node:"))
        XCTAssertFalse(source.contains("var node:"))
        XCTAssertFalse(source.contains("let material: (any Material)"))
        XCTAssertFalse(source.contains("var material: (any Material)"))
        XCTAssertFalse(source.contains("vertices: [Vertex]"))
        XCTAssertFalse(source.contains("indices: [UInt32]"))
    }

    private func assertSendable<T: Sendable>(_ value: T) {
        _ = value
    }

    private func renderFrameSnapshotSourceURL() -> URL {
        var directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while directory.lastPathComponent != "AtomicBase" {
            directory.deleteLastPathComponent()
        }
        return directory
            .appendingPathComponent("Sources")
            .appendingPathComponent("Rendering")
            .appendingPathComponent("RenderFrameSnapshot.swift")
    }
}
