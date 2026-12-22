import XCTest
@testable import AtomicBase

final class SceneRenderCollectorTests: XCTestCase {
    /// An alpha-tested material's coverage map stays in the active set, including for a caster outside
    /// the view, so the renderer's end-of-frame prune keeps it resident instead of reloading it.
    @MainActor
    func testOpacityTextureIsGatheredForVisibleAndShadowOnlyCasters() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        func coverage() -> TextureReference {
            .generated(.rgba8Unorm(id: UUID(), revision: 0, width: 1, height: 1, bytes: [255, 255, 255, 255]),
                       colorEncoding: .linear)
        }
        let visible = coverage(), offscreen = coverage()
        scene.addMesh(name: "Leaves", mesh: Primitives.cube(),
                      material: TextureMaterial(opacityTexture: visible, opacityThreshold: 0.5))
        scene.addMesh(name: "Hedge behind", mesh: Primitives.cube(),
                      material: TextureMaterial(opacityTexture: offscreen, opacityThreshold: 0.5),
                      position: Vector3(0, 0, 40), castsShadows: true)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertTrue(submission.activeTextureReferences.contains(visible))
        XCTAssertTrue(submission.activeTextureReferences.contains(offscreen))
    }

    @MainActor
    func testCollectsVisibleRenderItemsAndSceneGeometryStats() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let visibleMesh = Primitives.cube()
        let culledMesh = Primitives.cube()
        let material = BasicMaterial(color: Vector3(0.2, 0.4, 0.6))
        let visibleNode = scene.addMesh(name: "Visible", mesh: visibleMesh, material: material, position: Vector3(0, 0, 0))
        scene.addMesh(name: "Culled", mesh: culledMesh, position: Vector3(50, 0, 0))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.visitedNodeCount, 4)
        XCTAssertEqual(submission.sceneItems.count, 2)
        XCTAssertEqual(submission.renderItems.count, 1)
        XCTAssertEqual(submission.shadowItems.count, 2)
        XCTAssertEqual(Set(submission.sceneItems.map(\.mesh.id)), Set([visibleMesh.id, culledMesh.id]))
        XCTAssertTrue(submission.renderItems[0].node === visibleNode)
        XCTAssertEqual(submission.renderItems[0].mesh.id, visibleMesh.id)
        XCTAssertTrue((submission.renderItems[0].material as? BasicMaterial) === material)
        XCTAssertEqual(Set(submission.shadowItems.map(\.mesh.id)), Set([visibleMesh.id, culledMesh.id]))
        XCTAssertEqual(submission.culledMeshCount, 1)
        XCTAssertEqual(submission.activeMeshIDs, Set([visibleMesh.id, culledMesh.id]))
        XCTAssertEqual(submission.sceneVertexCount, visibleMesh.vertices.count + culledMesh.vertices.count)
        XCTAssertEqual(submission.sceneTriangleCount, visibleMesh.indices.count / 3 + culledMesh.indices.count / 3)
    }

    @MainActor
    func testInvisibleNodesAreSkippedByRenderCollection() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let visible = scene.addMesh(name: "Visible", mesh: Primitives.cube(), position: Vector3(0, 0, 0))
        let hidden = scene.addMesh(name: "Hidden", mesh: Primitives.cube(), position: Vector3(0, 0, -1))
        hidden.isVisible = false
        let hiddenChild = Node(name: "Hidden Child")
        hiddenChild.addComponent(MeshComponent(mesh: Primitives.cube()))
        hidden.addChild(hiddenChild)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.renderItems.count, 1)
        XCTAssertTrue(submission.renderItems.first?.node === visible)
        XCTAssertFalse(submission.sceneItems.contains { $0.node === hidden })
        XCTAssertFalse(submission.sceneItems.contains { $0.node === hiddenChild })
    }

    @MainActor
    func testInvisibleLightsAreSkippedByRenderCollection() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(name: "Visible Light", type: .point, intensity: 1, position: Vector3(0, 1, 0))
        let hidden = scene.addLight(name: "Hidden Light", type: .point, intensity: 2, position: Vector3(0, 2, 0))
        hidden.isVisible = false

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, 1)
        XCTAssertEqual(submission.lights.first?.intensity, 1)
    }

    @MainActor
    func testRenderItemStoresCachedWorldTransformAndBounds() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(
            name: "Scaled",
            mesh: Primitives.cube(size: 2),
            position: Vector3(1, 2, 0),
            scale: Vector3(2, 1, 1)
        )

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let item = try XCTUnwrap(submission.renderItems.first)
        let bounds = try XCTUnwrap(item.worldBounds)
        let transformedOrigin = item.worldMatrix * Vector4(0, 0, 0, 1)

        XCTAssertTrue(item.node === node)
        XCTAssertEqual(Vector3(transformedOrigin.x, transformedOrigin.y, transformedOrigin.z), Vector3(1, 2, 0))
        XCTAssertEqual(bounds.min, Vector3(-1, 1, -1))
        XCTAssertEqual(bounds.max, Vector3(3, 3, 1))
    }

    @MainActor
    func testCollectsAmbientAndLimitedDirectLights() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addLight(type: .ambient, color: Vector3(1, 0.25, 0), intensity: 2)
        scene.addLight(name: "Point A", type: .point, color: Vector3(1, 0, 0), intensity: 1, position: Vector3(1, 2, 3))
        scene.addLight(name: "Point B", type: .point, color: Vector3(0, 1, 0), intensity: 2, position: Vector3(4, 5, 6))
        scene.addLight(name: "Point C", type: .point, color: Vector3(0, 0, 1), intensity: 3, position: Vector3(7, 8, 9))

        let submission = SceneRenderCollector(maxLights: 2).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, 2)
        XCTAssertEqual(submission.ambientLight, Vector3(1, 0.58, 0.08))
        XCTAssertEqual(submission.lights[0].position, Vector3(1, 2, 3))
        XCTAssertEqual(submission.lights[0].intensity, 1)
        XCTAssertEqual(submission.lights[1].position, Vector3(4, 5, 6))
        XCTAssertEqual(submission.lights[1].intensity, 2)
    }

    @MainActor
    func testDirectLightLimitPrioritizesCameraRelevantLightsOverTraversalOrder() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let closeLightPosition = Vector3(0, 0, 4)
        scene.addLight(name: "Close", type: .point, intensity: 1, range: 6, position: closeLightPosition)
        scene.addLight(name: "Far A", type: .point, intensity: 1, range: 6, position: Vector3(80, 0, 0))
        scene.addLight(name: "Far B", type: .point, intensity: 1, range: 6, position: Vector3(-80, 0, 0))

        let submission = SceneRenderCollector(maxLights: 2).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, 2)
        XCTAssertTrue(
            submission.lights.contains { $0.position == closeLightPosition },
            "The light closest to the camera must survive the maxLights cap even when traversal sees it last."
        )
    }

    @MainActor
    func testCollectsVolumetricParticipationFromLightComponents() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addLight(
            name: "Volume Light",
            type: .point,
            intensity: 600,
            intensityUnit: .lumen,
            intensityMultiplier: 0.5,
            participatesInVolumetrics: true,
            volumetricMultiplier: 0.25,
            position: Vector3(-1, 0, 0)
        )
        scene.addLight(name: "Direct Only", type: .point, participatesInVolumetrics: false, position: Vector3(1, 0, 0))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let volumeLight = try XCTUnwrap(submission.lights.first { $0.position == Vector3(-1, 0, 0) })
        let directOnly = try XCTUnwrap(submission.lights.first { $0.position == Vector3(1, 0, 0) })

        XCTAssertTrue(volumeLight.participatesInVolumetrics)
        XCTAssertEqual(volumeLight.intensity, 0.5, accuracy: 0.0001)
        XCTAssertEqual(volumeLight.volumetricMultiplier, 0.25, accuracy: 0.0001)
        XCTAssertFalse(directOnly.participatesInVolumetrics)
        XCTAssertEqual(directOnly.volumetricMultiplier, 0, accuracy: 0.0001)
    }

    @MainActor
    func testNonCastingMeshesReceiveButAreExcludedFromShadowCasters() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addMesh(name: "Caster", mesh: Primitives.cube(), position: Vector3(0, 0, 0))
        scene.addMesh(name: "Receiver", mesh: Primitives.cube(), position: Vector3(1, 0, 0), castsShadows: false)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        // Both meshes render (and so receive shadows); only the caster is in the shadow-caster set.
        XCTAssertEqual(submission.renderItems.count, 2)
        XCTAssertEqual(submission.shadowItems.count, 1)
        XCTAssertEqual(submission.shadowItems.first?.node.name, "Caster")
    }

    @MainActor
    func testBackgroundRenderLayerIsPreservedAndSortedBeforeMainItems() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addMesh(name: "Main", mesh: Primitives.cube(), position: Vector3(-1, 0, 0))
        scene.addMesh(name: "Background", mesh: Primitives.plane(), renderLayer: .background)

        let submission = SceneRenderCollector(renderItemSortMode: .byRenderState).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.renderItems.map(\.node.name), ["Background", "Main"])
        XCTAssertEqual(submission.renderItems.map(\.renderLayer), [.background, .main])
    }

    @MainActor
    func testForegroundLayerRendersButDefaultsOutOfWorldSystems() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let foreground = scene.addMesh(
            name: "Foreground",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 0),
            renderLayer: .foreground
        )
        let component = try XCTUnwrap(foreground.getComponent(MeshComponent.self))

        let submission = SceneRenderCollector(renderItemSortMode: .byRenderState).collect(scene: scene, camera: camera)

        XCTAssertFalse(component.isSelectable)
        XCTAssertFalse(component.castsShadows)
        XCTAssertFalse(component.contributesToPathTracing)
        XCTAssertEqual(submission.renderItems.map(\.node.name), ["Foreground"])
        XCTAssertEqual(submission.renderItems.map(\.renderLayer), [.foreground])
        XCTAssertTrue(submission.sceneItems.isEmpty)
        XCTAssertTrue(submission.shadowItems.isEmpty)
    }

    @MainActor
    func testForegroundLayerCanExplicitlyOptIntoWorldSystems() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let foreground = scene.addMesh(
            name: "Foreground",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 0),
            isSelectable: true,
            castsShadows: true,
            renderLayer: .foreground,
            contributesToPathTracing: true
        )
        let component = try XCTUnwrap(foreground.getComponent(MeshComponent.self))

        let submission = SceneRenderCollector(renderItemSortMode: .byRenderState).collect(scene: scene, camera: camera)

        XCTAssertTrue(component.isSelectable)
        XCTAssertTrue(component.castsShadows)
        XCTAssertTrue(component.contributesToPathTracing)
        XCTAssertEqual(submission.sceneItems.map(\.node.name), ["Foreground"])
        XCTAssertEqual(submission.shadowItems.map(\.node.name), ["Foreground"])
    }

    @MainActor
    func testCollectsSceneEnvironment() throws {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.2, 0.3, 0.4)),
            lighting: SceneEnvironmentLighting(
                color: Vector3(0.8, 0.9, 1.0),
                colorEncoding: .sRGB,
                intensity: 0.25
            ),
            imageBasedLighting: SceneImageBasedLighting(
                diffuseColor: Vector3(0.6, 0.7, 0.8),
                specularColor: Vector3(1.0, 0.9, 0.75),
                colorEncoding: .sRGB,
                diffuseIntensity: 0.12,
                specularIntensity: 0.32
            )
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .ambient, color: Vector3(0.1, 0.1, 0.1), intensity: 0.5)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.environment, scene.environment)
        XCTAssertEqual(submission.environment.lighting?.intensity ?? -1, 0.25, accuracy: 0.000_001)
        XCTAssertEqual(submission.environment.imageBasedLighting?.specularIntensity ?? -1, 0.32, accuracy: 0.000_001)
        XCTAssertEqual(submission.ambientLight.x, 0.25, accuracy: 0.000_001)
        XCTAssertEqual(submission.ambientLight.y, 0.35, accuracy: 0.000_001)
        XCTAssertEqual(submission.ambientLight.z, 0.45, accuracy: 0.000_001)
    }

    @MainActor
    func testCanKeepSceneTraversalRenderItemOrder() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addMesh(name: "First", mesh: Primitives.cube(), position: Vector3(-1, 0, 0))
        scene.addMesh(name: "Second", mesh: Primitives.cube(), position: Vector3(1, 0, 0))

        let submission = SceneRenderCollector(renderItemSortMode: .sceneTraversal).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.renderItems.map(\.node.name), ["Second", "First"])
        XCTAssertEqual(submission.renderItems.map(\.traversalIndex), [0, 1])
    }

    @MainActor
    func testRenderStateSortGroupsItemsBeforeTraversalTieBreak() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let sharedMesh = Primitives.cube()
        let sharedBasic = BasicMaterial(color: Vector3(0.2, 0.4, 0.6))
        let cullNoneMaterial = BasicMaterial(color: Vector3(1, 1, 1), cullMode: .none)
        let textureMaterial = TextureMaterial(color: Vector3(0.8, 0.8, 0.8))

        scene.addMesh(name: "Cull None", mesh: sharedMesh, material: cullNoneMaterial, position: Vector3(-3, 0, 0))
        scene.addMesh(name: "Texture", mesh: sharedMesh, material: textureMaterial, position: Vector3(-1, 0, 0))
        scene.addMesh(name: "Default", mesh: sharedMesh, position: Vector3(0, 0, 0))
        scene.addMesh(name: "Basic A", mesh: sharedMesh, material: sharedBasic, position: Vector3(1, 0, 0))
        scene.addMesh(name: "Basic B", mesh: sharedMesh, material: sharedBasic, position: Vector3(3, 0, 0))

        let submission = SceneRenderCollector(renderItemSortMode: .byRenderState).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.renderItems.map(\.node.name), [
            "Default",
            "Basic B",
            "Basic A",
            "Texture",
            "Cull None"
        ])
        XCTAssertEqual(submission.renderItems.map(\.traversalIndex), [2, 0, 1, 3, 4])
    }

    @MainActor
    func testRenderStateSortUsesPrecomputedKeysAndStaysStable() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: Vector3(0, 0, 0), fov: 90, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let sharedBasic = BasicMaterial(color: Vector3(0.2, 0.4, 0.6))
        let textureMaterial = TextureMaterial(color: Vector3(0.8, 0.8, 0.8))
        let frontMaterial = BasicMaterial(color: Vector3(0.4, 0.4, 0.9), cullMode: .front)
        let cullNoneMaterial = BasicMaterial(color: Vector3(1, 1, 1), cullMode: .none)
        let backgroundMaterial = BasicMaterial(color: Vector3(0.1, 0.1, 0.1), cullMode: .none)
        let lowMesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000001")
        let highMesh = fixedCubeMesh(id: "00000000-0000-0000-0000-000000000002")

        scene.addMesh(name: "Cull None", mesh: Primitives.cube(), material: cullNoneMaterial, position: Vector3(-4, 0, 0))
        scene.addMesh(name: "Front", mesh: Primitives.cube(), material: frontMaterial, position: Vector3(-3, 0, 0))
        scene.addMesh(name: "Texture", mesh: Primitives.cube(), material: textureMaterial, position: Vector3(-2, 0, 0))
        scene.addMesh(name: "Mesh Low", mesh: lowMesh, material: sharedBasic, position: Vector3(-1, 0, 0))
        scene.addMesh(name: "Mesh High", mesh: highMesh, material: sharedBasic, position: Vector3(1, 0, 0))
        scene.addMesh(name: "No Material", mesh: Primitives.cube(), position: Vector3(2, 0, 0))
        scene.addMesh(
            name: "Background",
            mesh: Primitives.plane(),
            material: backgroundMaterial,
            position: Vector3(0, -2, 0),
            renderLayer: .background
        )

        let collector = SceneRenderCollector(renderItemSortMode: .byRenderState)
        let first = collector.collect(scene: scene, camera: camera)
        let second = collector.collect(scene: scene, camera: camera)
        // Same-material items batch by mesh, but the mesh order within a material is now a dense
        // first-seen slot (traversal is LIFO over children, so "Mesh High" is seen before "Mesh Low")
        // rather than the mesh UUID. Either order batches identically; only stability matters.
        let expectedOrder = [
            "Background",
            "No Material",
            "Mesh High",
            "Mesh Low",
            "Texture",
            "Front",
            "Cull None"
        ]

        XCTAssertEqual(first.renderItems.map(\.node.name), expectedOrder)
        XCTAssertEqual(second.renderItems.map(\.node.name), expectedOrder)
        XCTAssertEqual(first.renderItems.map(\.renderSortKey), second.renderItems.map(\.renderSortKey))
    }

    @MainActor
    func testRepeatedCollectClearsReusableBuffersWithoutStaleData() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let firstMesh = Primitives.cube()
        let secondMesh = Primitives.cube()
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/reused-collector-diffuse.png"), colorEncoding: .sRGB)
        let firstNode = scene.addMesh(
            name: "First",
            mesh: firstMesh,
            material: TextureMaterial(diffuse: diffuse),
            position: Vector3(-1, 0, 0)
        )
        let collector = SceneRenderCollector()

        let first = collector.collect(scene: scene, camera: camera)
        firstNode.removeFromParent()
        scene.addMesh(name: "Second", mesh: secondMesh, position: Vector3(1, 0, 0), castsShadows: false)
        let second = collector.collect(scene: scene, camera: camera)

        XCTAssertEqual(first.renderItems.map(\.node.name), ["First"])
        XCTAssertEqual(first.activeMeshIDs, Set([firstMesh.id]))
        XCTAssertEqual(first.activeTextureReferences, Set([diffuse]))
        XCTAssertEqual(second.renderItems.map(\.node.name), ["Second"])
        XCTAssertEqual(second.sceneItems.map(\.mesh.id), [secondMesh.id])
        XCTAssertEqual(second.shadowItems.map(\.mesh.id), [])
        XCTAssertEqual(second.activeMeshIDs, Set([secondMesh.id]))
        XCTAssertEqual(second.activeTextureReferences, [])
        XCTAssertEqual(second.culledMeshCount, 0)
    }

    func testSceneRenderSubmissionDoesNotUseStringSortKeysOnHotPath() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Rendering/SceneRenderSubmission.swift")
            .standardizedFileURL
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        for forbiddenPattern in ["uuidString", "String(describing:", "type(of:"] {
            XCTAssertFalse(
                source.contains(forbiddenPattern),
                "Per-frame string allocation reintroduced in render-state sorting: \(forbiddenPattern)"
            )
        }
    }

    func testMetalForwardRenderPassDoesNotAllocateLayerFilterArrays() throws {
        // The forward pass split moved draw submission into
        // MetalForwardDrawEncoder; guard both the facade and the encoder against per-frame filters.
        for fileName in ["MetalForwardRenderPass.swift", "MetalForwardDrawEncoder.swift"] {
            let sourceURL = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .appendingPathComponent("../../../Sources/Metal/\(fileName)")
                .standardizedFileURL
            let source = try String(contentsOf: sourceURL, encoding: .utf8)

            XCTAssertFalse(
                source.contains("renderItems.filter"),
                "Per-frame layer array filters reintroduced in \(fileName)"
            )
            XCTAssertFalse(
                source.contains("mainItems.filter"),
                "Per-frame main-item filters reintroduced in \(fileName)"
            )
        }
    }

    func testMetalForwardRenderPassUsesReusableTransparentBuckets() throws {
        // The reusable split buckets moved to MetalForwardDrawEncoder with the forward-pass split;
        // the assertion intent is unchanged.
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/MetalForwardDrawEncoder.swift")
            .standardizedFileURL
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        // The forward pass is snapshot-only now; the reusable buckets are the snapshot ones.
        XCTAssertTrue(source.contains("opaqueMainItemSnapshots.removeAll(keepingCapacity: true)"))
        XCTAssertTrue(source.contains("transparentMainItemSnapshots.removeAll(keepingCapacity: true)"))
        XCTAssertTrue(source.contains("sortTransparentBackToFront(&transparentMainItemSnapshots"))
        XCTAssertTrue(source.contains("sortTransparentBackToFront(&reducedResolutionMainItemSnapshots"))
        XCTAssertTrue(source.contains("depthReadOnlyState"))
        XCTAssertTrue(source.contains("transparentPipeline"))
    }

    func testRasterTransparentMaterialsAreExcludedFromShadowCasterPasses() throws {
        let baseURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL

        for fileName in ["MetalShadowPass.swift", "MetalSpotShadowPass.swift"] {
            let source = try String(contentsOf: baseURL.appendingPathComponent(fileName), encoding: .utf8)
            XCTAssertTrue(
                source.contains("rasterTransmission"),
                "\(fileName) must skip raster-transparent materials until transparent shadows ship"
            )
        }

        // The point pass draws from the frame snapshot only, whose caster flag drops transmissive
        // surfaces when the snapshot is captured.
        let pointSource = try String(contentsOf: baseURL.appendingPathComponent("PointShadowCubeContent.swift"),
                                     encoding: .utf8)
        XCTAssertTrue(pointSource.contains("items[index].castsShadow"))
        let snapshotSource = try String(
            contentsOf: baseURL.appendingPathComponent("../Rendering/RenderFrameSnapshot.swift").standardizedFileURL,
            encoding: .utf8)
        XCTAssertTrue(snapshotSource.contains("self.castsShadow = transmission <= 0.001"))
    }

    @MainActor
    func testCollectsActiveTextureReferencesForTextureMaterials() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-diffuse.png"), colorEncoding: .sRGB)
        let normal = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-normal.png"), colorEncoding: .linear)
        let specular = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-specular.png"), colorEncoding: .linear)
        let roughness = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-roughness.png"), colorEncoding: .linear)
        let metallic = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-metallic.png"), colorEncoding: .linear)
        let ambientOcclusion = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-ao.png"), colorEncoding: .linear)
        let orm = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-orm.png"), colorEncoding: .linear)
        let emission = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-emission.png"), colorEncoding: .linear)
        let displacement = TextureReference.file(URL(fileURLWithPath: "/tmp/collector-height.png"), colorEncoding: .linear)
        let material = TextureMaterial(
            diffuse: diffuse,
            specular: specular,
            normal: normal,
            roughnessTexture: roughness,
            metallicTexture: metallic,
            ambientOcclusionTexture: ambientOcclusion,
            occlusionRoughnessMetallicTexture: orm,
            emissionTexture: emission,
            displacementTexture: displacement
        )
        scene.addMesh(name: "Textured", mesh: Primitives.cube(), material: material)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.activeTextureReferences, Set([
            diffuse,
            normal,
            specular,
            roughness,
            metallic,
            ambientOcclusion,
            orm,
            emission,
            displacement
        ]))
    }

    @MainActor
    func testCollectsPortalBackdropTextureReferencesAndExcludesShadowCaster() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let base = TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-base.png"), colorEncoding: .sRGB)
        let overlay = TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-overlay.png"), colorEncoding: .sRGB)
        let material = PortalBackdropMaterial(layers: [
            PortalBackdropLayer(texture: base),
            PortalBackdropLayer(texture: overlay, scrollVelocity: Vector2(0.1, 0))
        ])
        scene.addMesh(
            name: "Backdrop",
            mesh: Primitives.quad(size: 4),
            material: material,
            position: Vector3(0, 0, 0),
            castsShadows: true
        )

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.activeTextureReferences, Set([base, overlay]))
        XCTAssertEqual(submission.sceneItems.count, 1)
        XCTAssertEqual(submission.renderItems.count, 1)
        XCTAssertTrue(submission.shadowItems.isEmpty)
    }

    @MainActor
    func testCollectsShaderMaterialTextureReferences() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let first = TextureReference.file(URL(fileURLWithPath: "/tmp/shader-a.png"), colorEncoding: .linear)
        let second = TextureReference.file(URL(fileURLWithPath: "/tmp/shader-b.png"), colorEncoding: .sRGB)
        scene.addMesh(
            name: "Shader Material",
            mesh: Primitives.cube(),
            material: ShaderMaterial(shaderID: "test.shader", textures: [first, second])
        )

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.activeTextureReferences, Set([first, second]))
    }

    private func fixedCubeMesh(id: String) -> Mesh {
        let cube = Primitives.cube()
        return Mesh(id: UUID(uuidString: id)!, vertices: cube.vertices, indices: cube.indices)
    }

}
