import Darwin
import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class SceneRuntimeAssetLoadingTests: XCTestCase {
    func testRuntimeLoadsFixtureMeshAssetAndAddsItToScene() async throws {
        let fixtureURL = try XCTUnwrap(
            Bundle.module.url(
                forResource: "triangle",
                withExtension: "amesh"
            )
        )
        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let resources = AssetRegistry(loaders: [AtomicMeshAssetLoader()])
        let runtime = try SceneRuntime(renderer: renderer, resources: resources)

        let meshAsset = try await runtime.loadMeshAsset(at: fixtureURL)
        let scene = Scene()
        let node = scene.addMesh(name: "Fixture Triangle", meshAsset: meshAsset)

        runtime.setScene(scene)

        XCTAssertEqual(meshAsset.vertices.count, 3)
        XCTAssertEqual(meshAsset.indices, [0, 1, 2])
        XCTAssertTrue(scene.root.children.contains { $0 === node })

        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))
        XCTAssertEqual(meshComponent.mesh.vertices.count, 3)
        XCTAssertEqual(meshComponent.mesh.indices, [0, 1, 2])
    }

    func testRuntimeLoadsAndSetsSceneFileThroughPublicAPI() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let sceneURL = directory.appendingPathComponent("viewer.ascene")
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let resources = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let runtime = try SceneRuntime(renderer: renderer, resources: resources)
        var didConfigureScene = false

        let scene = try await runtime.loadAndSetScene(at: sceneURL) { _, asset in
            XCTAssertEqual(asset.meshes.count, 1)
            didConfigureScene = true
        }

        XCTAssertTrue(runtime.renderLoop.scene === scene)
        XCTAssertTrue(didConfigureScene)
        XCTAssertNotNil(scene.activeCamera)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.count, 1)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(LightComponent.self) != nil }.count, 1)
    }

    func testRuntimeCanLoadSceneBuildProductBeforeCommittingLiveScene() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let sceneURL = directory.appendingPathComponent("product.ascene")
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let resources = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let runtime = try SceneRuntime(renderer: renderer, resources: resources)

        let product = try await runtime.loadSceneBuildProduct(at: sceneURL)
        assertSendable(product)
        let scene = try runtime.makeScene(from: product)

        XCTAssertEqual(product.sourceURL, sceneURL)
        XCTAssertEqual(product.sceneAsset.meshes.count, 1)
        XCTAssertNotNil(scene.activeCamera)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.count, 1)
    }

    func testRuntimeBuildAndSetSceneRunsBuildOffMainThenCommitsOnMainActor() async throws {
        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let runtime = try SceneRuntime(renderer: renderer)
        var progress: [SceneBuildProgress] = []
        var didConfigureScene = false

        let scene = try await runtime.buildAndSetScene(
            configure: { scene, asset in
                XCTAssertTrue(Thread.isMainThread)
                XCTAssertEqual(asset.meshes.count, 1)
                XCTAssertNotNil(scene.root.children.first?.getComponent(MeshComponent.self))
                didConfigureScene = true
            },
            progress: { update in
                XCTAssertTrue(Thread.isMainThread)
                progress.append(update)
            },
            operation: { reporter in
                reporter.report(SceneBuildProgress(
                    phase: .generatingGeometry,
                    completedUnitCount: 1,
                    totalUnitCount: 1,
                    message: pthread_main_np() == 1 ? "main" : "background"
                ))
                return SceneBuildProduct(
                    sceneAsset: SceneAsset(
                        meshes: [
                            SceneMeshAsset(
                                name: "Worker Cube",
                                mesh: MeshAsset(mesh: Primitives.cube()),
                                material: .basic(BasicMaterialDescriptor(color: Vector3(0.3, 0.4, 0.8)))
                            )
                        ]
                    )
                )
            }
        )

        XCTAssertTrue(runtime.renderLoop.scene === scene)
        XCTAssertTrue(didConfigureScene)
        XCTAssertEqual(progress.map(\.phase), [.generatingGeometry, .committing, .completed])
        XCTAssertEqual(progress.first?.message, "background")
    }

    func testRuntimeBuildAndSetScenePropagatesResponsiveCommitOptions() async throws {
        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let runtime = try SceneRuntime(renderer: renderer)
        var progress: [SceneBuildProgress] = []

        _ = try await runtime.buildAndSetScene(
            commitOptions: SceneBuildCommitOptions(batchSize: 1),
            progress: { update in
                progress.append(update)
            },
            operation: { _ in
                SceneBuildProduct(
                    sceneAsset: SceneAsset(
                        meshes: [
                            SceneMeshAsset(name: "A", mesh: MeshAsset(mesh: Primitives.triangle())),
                            SceneMeshAsset(name: "B", mesh: MeshAsset(mesh: Primitives.quad())),
                            SceneMeshAsset(name: "C", mesh: MeshAsset(mesh: Primitives.cube()))
                        ]
                    )
                )
            }
        )

        let commitProgress = progress.filter { $0.phase == .committing }
        XCTAssertEqual(commitProgress.map(\.completedUnitCount), [1, 2, 3])
        XCTAssertEqual(commitProgress.map(\.totalUnitCount), [3, 3, 3])
        XCTAssertEqual(runtime.renderLoop.scene?.root.children.count, 3)
    }

    func testRuntimeBuildAndSetSceneAtURLUsesBackgroundProductRegistry() async throws {
        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let loader = SceneBuildProductLoaderTestDouble()
        let sceneBuildProducts = SceneBuildProductLoaderRegistry(loaders: [loader])
        let runtime = try SceneRuntime(renderer: renderer, sceneBuildProducts: sceneBuildProducts)
        let sceneURL = URL(fileURLWithPath: "/tmp/runtime-build.testscene")
        var progress: [SceneBuildProgress] = []

        let scene = try await runtime.buildAndSetScene(at: sceneURL, progress: { update in
            XCTAssertTrue(Thread.isMainThread)
            progress.append(update)
        })

        XCTAssertTrue(runtime.renderLoop.scene === scene)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.count, 1)
        XCTAssertEqual(progress.map(\.phase), [.decoding, .committing, .completed])
        XCTAssertEqual(progress.first?.message, "background")
        let loadCount = await loader.loadCount()
        XCTAssertEqual(loadCount, 1)
    }

    func testRuntimeBuildAndSetSceneAtURLUsesDefaultAtomicSceneBuildProductLoader() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let sceneURL = directory.appendingPathComponent("default-loader.ascene")
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let runtime = try SceneRuntime(renderer: renderer)
        var progress: [SceneBuildProgress] = []

        let scene = try await runtime.buildAndSetScene(at: sceneURL, progress: { update in
            XCTAssertTrue(Thread.isMainThread)
            progress.append(update)
        })

        XCTAssertTrue(runtime.renderLoop.scene === scene)
        XCTAssertNotNil(scene.activeCamera)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.count, 1)
        XCTAssertEqual(scene.root.children.filter { $0.getComponent(LightComponent.self) != nil }.count, 1)
        XCTAssertEqual(progress.map(\.phase), [.reading, .decoding, .readyToCommit, .committing, .completed])
    }

    func testRuntimeLoadSceneBuildProductFallsBackForExternalMaterialReferences() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let sceneURL = directory.appendingPathComponent("external-material.ascene")
        let materialURL = directory.appendingPathComponent("Shared.amaterial")
        let materialDocument = AtomicMaterialAssetDocument(color: [0.25, 0.5, 0.75], roughness: 0.2)
        try JSONEncoder().encode(materialDocument).write(to: materialURL)
        try Data(Self.externalMaterialSceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicMaterialAssetLoader(),
                AtomicSceneAssetLoader()
            ])
        )
        var progress: [SceneBuildProgress] = []

        let product = try await runtime.loadSceneBuildProduct(at: sceneURL, progress: { update in
            progress.append(update)
        })

        XCTAssertTrue(product.issues.isEmpty)
        XCTAssertTrue(progress.map(\.phase).contains(.importingAssets))
        guard case .basic(let descriptor) = try XCTUnwrap(product.sceneAsset.meshes.first?.material) else {
            return XCTFail("Expected resolved external material")
        }
        XCTAssertEqual(descriptor.color, Vector3(0.25, 0.5, 0.75))
        XCTAssertEqual(descriptor.roughness, 0.2, accuracy: 0.001)
    }

    func testSceneBuildProductLoadingReportsProgressPhases() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let sceneURL = directory.appendingPathComponent("progress.ascene")
        try Data(Self.sceneJSON.utf8).write(to: sceneURL)

        let renderer = try XCTUnwrap(RuntimeAssetLoadingStubRenderer())
        let resources = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let runtime = try SceneRuntime(renderer: renderer, resources: resources)
        var progress: [SceneBuildProgress] = []

        _ = try await runtime.loadAndSetScene(at: sceneURL, progress: { update in
            progress.append(update)
        })

        XCTAssertEqual(progress.map(\.phase), [.queued, .reading, .decoding, .readyToCommit, .committing, .completed])
        let ready = try XCTUnwrap(progress.first { $0.phase == .readyToCommit })
        XCTAssertEqual(ready.fractionCompleted, 1)
        XCTAssertEqual(ready.completedUnitCount, 3)
        XCTAssertEqual(ready.totalUnitCount, 3)
    }

    private static let sceneJSON = """
    {
      "version": 1,
      "cameras": [
        {
          "name": "Scene Camera",
          "position": [0, 1, 4],
          "lookAt": [0, 0, 0],
          "active": true
        }
      ],
      "lights": [
        {
          "name": "Ambient",
          "type": "ambient",
          "intensity": 0.4
        }
      ],
      "meshes": [
        {
          "name": "Generated Cube",
          "procedural": { "type": "cube" }
        }
      ]
    }
    """

    private static let externalMaterialSceneJSON = """
    {
      "version": 1,
      "meshes": [
        {
          "name": "External Material Cube",
          "procedural": { "type": "cube" },
          "material": { "asset": "Shared.amaterial" }
        }
      ]
    }
    """

    private func assertSendable<T: Sendable>(_ value: T) {
        _ = value
    }
}

@MainActor
private final class RuntimeAssetLoadingStubRenderer: Renderer {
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

extension SceneRuntimeAssetLoadingTests {
    func testNewerBuildInstallationWinsOverOlderCompletion() async throws {
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()))
        let gate = AssetLoadingTestGate()
        var oldConfigured = false
        var oldCompleted = false
        let old = Task {
            try await runtime.buildAndSetScene(configure: { _, _ in oldConfigured = true }, progress: {
                if $0.phase == .completed { oldCompleted = true }
            }) { _ in
                await gate.suspend()
                return SceneBuildProduct(sceneAsset: SceneAsset(nodes: [SceneNodeAsset(name: "old")]))
            }
        }
        await gate.waitUntilEntered()
        let newer = try await runtime.buildAndSetScene { _ in
            SceneBuildProduct(sceneAsset: SceneAsset(nodes: [SceneNodeAsset(name: "new")]))
        }
        await gate.resume()
        do { _ = try await old.value; XCTFail("Superseded load returned success") }
        catch is CancellationError {}
        XCTAssertTrue(runtime.renderLoop.scene === newer)
        XCTAssertFalse(oldConfigured)
        XCTAssertFalse(oldCompleted)
    }

    func testExplicitSceneReplacementDuringCommitRemainsAuthoritative() async throws {
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()))
        let replacement = Scene()
        var replaced = false
        var configured = false
        do {
            _ = try await runtime.buildAndSetScene(configure: { _, _ in configured = true }, progress: {
                if $0.phase == .committing, !replaced {
                    replaced = true
                    runtime.setScene(replacement)
                }
            }) { _ in SceneBuildProduct(sceneAsset: SceneAsset(nodes: [SceneNodeAsset(name: "pending")])) }
            XCTFail("Superseded commit returned success")
        } catch is CancellationError {}
        XCTAssertTrue(replaced)
        XCTAssertFalse(configured)
        XCTAssertTrue(runtime.renderLoop.scene === replacement)
    }

    func testURLJobInheritsParentContainmentAcrossDetachedBoundary() async throws {
        let registry = SceneBuildProductLoaderRegistry(loaders: [RuntimeRootRecordingLoader()])
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()), sceneBuildProducts: registry)
        let root = URL(fileURLWithPath: "/private/tmp")
        let job = SceneAssetReferenceContainment.$rootURL.withValue(root) {
            runtime.buildSceneProduct(at: root.appendingPathComponent("root.recordroot"))
        }
        let product = try await job.value()
        XCTAssertEqual(product.sceneAsset.nodes.first?.name, root.path)
    }
}

private struct RuntimeRootRecordingLoader: SceneBuildProductLoader {
    let supportedFileExtensions: Set<String> = ["recordroot"]
    func loadSceneBuildProduct(_ request: SceneBuildProductLoadRequest,
                               reporter: SceneBuildProgressReporter) async throws -> SceneBuildProduct {
        SceneBuildProduct(sceneAsset: SceneAsset(nodes: [SceneNodeAsset(
            name: SceneAssetReferenceContainment.rootURL?.path ?? "unrestricted")]))
    }
}

extension SceneRuntimeAssetLoadingTests {
    func testSupersededPrivateCommitStopsBeforeRemainingBatches() async throws {
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()))
        let replacement = Scene()
        var completedUnits: [Int] = []
        do {
            _ = try await runtime.buildAndSetScene(commitOptions: .init(batchSize: 2), progress: {
                if $0.phase == .committing {
                    completedUnits.append($0.completedUnitCount)
                    runtime.setScene(replacement)
                }
            }) { _ in
                SceneBuildProduct(sceneAsset: SceneAsset(nodes: (0..<100).map { SceneNodeAsset(name: "Node-\($0)") }))
            }
            XCTFail("Superseded private commit returned success")
        } catch is CancellationError {}
        XCTAssertEqual(completedUnits, [2])
        XCTAssertTrue(runtime.renderLoop.scene === replacement)
    }

    func testConfiguratorReplacementIsNotOverwritten() async throws {
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()))
        let replacement = Scene()
        do {
            _ = try await runtime.buildAndSetScene(configure: { _, _ in runtime.setScene(replacement) }) { _ in
                SceneBuildProduct(sceneAsset: SceneAsset())
            }
            XCTFail("Configurator replacement was ignored")
        } catch is CancellationError {}
        XCTAssertTrue(runtime.renderLoop.scene === replacement)
    }

    func testDetachedURLLoadCannotWidenParentPolicy() async throws {
        let registry = SceneBuildProductLoaderRegistry(loaders: [RuntimeRootRecordingLoader()])
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()), sceneBuildProducts: registry)
        let job = SceneAssetReferenceContainment.$rootURL.withValue(URL(fileURLWithPath: "/private/tmp")) {
            runtime.buildSceneProduct(at: URL(fileURLWithPath: "/private/tmp/root.recordroot"),
                                      referenceContainmentRootURL: URL(fileURLWithPath: "/private"))
        }
        do { _ = try await job.value(); XCTFail("Detached request widened parent authority") }
        catch let error as AtomicSceneAssetLoaderError {
            guard case .referenceOutsideContainmentRoot = error else { return XCTFail("Unexpected error: \(error)") }
        }
    }
}

extension SceneRuntimeAssetLoadingTests {
    func testLegacyInstallationCannotReplaceNewerBuild() async throws {
        let gate = AssetLoadingTestGate()
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()),
            resources: AssetRegistry(loaders: [RuntimeGatedLegacyLoader(gate: gate)]),
            sceneBuildProducts: SceneBuildProductLoaderRegistry())
        let old = Task { try await runtime.loadAndSetScene(at: URL(fileURLWithPath: "/tmp/old.gatedlegacy")) }
        await gate.waitUntilEntered()
        let newer = try await runtime.buildAndSetScene { _ in SceneBuildProduct(sceneAsset: SceneAsset()) }
        await gate.resume()
        do { _ = try await old.value; XCTFail("Old legacy load overwrote a newer build") }
        catch is CancellationError {}
        XCTAssertTrue(runtime.renderLoop.scene === newer)
    }

    func testCancellationDuringPrivateCommitDiscardsPartialScene() async throws {
        let runtime = try SceneRuntime(renderer: XCTUnwrap(RuntimeAssetLoadingStubRenderer()))
        let original = Scene()
        runtime.setScene(original)
        var task: Task<Scene, Error>?
        var configured = false
        var units: [Int] = []
        task = Task {
            try await runtime.buildAndSetScene(commitOptions: .init(batchSize: 2),
                configure: { _, _ in configured = true }, progress: {
                    if $0.phase == .committing {
                        units.append($0.completedUnitCount)
                        task?.cancel()
                    }
                }) { _ in
                    SceneBuildProduct(sceneAsset: SceneAsset(nodes: (0..<100).map { SceneNodeAsset(name: "Node-\($0)") }))
                }
        }
        do { _ = try await task?.value; XCTFail("Cancelled commit returned success") }
        catch is CancellationError {}
        task = nil
        XCTAssertEqual(units, [2])
        XCTAssertFalse(configured)
        XCTAssertTrue(runtime.renderLoop.scene === original)
    }
}

@MainActor
private final class RuntimeGatedLegacyLoader: AssetLoader {
    let supportedFileExtensions: Set<String> = ["gatedlegacy"]
    let gate: AssetLoadingTestGate
    init(gate: AssetLoadingTestGate) { self.gate = gate }
    func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        await gate.suspend()
        return .scene(SceneAsset(nodes: [SceneNodeAsset(name: "Old")]))
    }
}
