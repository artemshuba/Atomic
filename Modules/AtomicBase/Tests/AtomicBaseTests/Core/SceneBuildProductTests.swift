import Darwin
import Foundation
import XCTest
@testable import AtomicBase

final class SceneBuildProductTests: XCTestCase {
    func testProgressReportsDeterminateFractionWhenTotalIsKnown() {
        let progress = SceneBuildProgress(
            phase: .generatingGeometry,
            completedUnitCount: 25,
            totalUnitCount: 100,
            message: "Building cells"
        )

        XCTAssertEqual(progress.phase, .generatingGeometry)
        XCTAssertEqual(progress.fractionCompleted, 0.25)
        XCTAssertEqual(progress.message, "Building cells")
    }

    func testProgressIsIndeterminateWithoutTotal() {
        let progress = SceneBuildProgress(phase: .decoding, completedUnitCount: 3)

        XCTAssertNil(progress.fractionCompleted)
    }

    func testSceneBuildWorkerRunsOperationOffMainAndStreamsProgress() async throws {
        let worker = SceneBuildWorker()
        let job = worker.build { reporter in
            reporter.report(
                SceneBuildProgress(
                    phase: .generatingGeometry,
                    completedUnitCount: 1,
                    totalUnitCount: 2,
                    message: pthread_main_np() == 1 ? "main" : "background"
                )
            )
            return SceneBuildProduct(
                sceneAsset: SceneAsset(
                    meshes: [
                        SceneMeshAsset(
                            name: "Generated",
                            mesh: MeshAsset(mesh: Primitives.cube()),
                            material: .basic(BasicMaterialDescriptor(color: Vector3(0.2, 0.3, 0.4)))
                        )
                    ]
                )
            )
        }

        let product = try await job.value()
        var updates: [SceneBuildProgress] = []
        for await update in job.progress {
            updates.append(update)
        }

        assertSendable(product)
        XCTAssertEqual(product.sceneAsset.meshes.count, 1)
        XCTAssertEqual(updates.map(\.phase), [.generatingGeometry])
        XCTAssertEqual(updates.first?.fractionCompleted, 0.5)
        XCTAssertEqual(updates.first?.message, "background")
    }

    func testSceneBuildWorkerSourceKeepsWorkerProductValueOriented() throws {
        let source = try String(
            contentsOf: atomicBaseSourceURL("Assets", "SceneBuildWorker.swift"),
            encoding: .utf8
        )

        XCTAssertTrue(source.contains("Task.detached"))
        XCTAssertTrue(source.contains("SceneBuildProduct"))
        XCTAssertFalse(source.contains("Scene()"))
        XCTAssertFalse(source.contains("Node("))
        XCTAssertFalse(source.contains("addMesh("))
        XCTAssertFalse(source.contains("addLight("))
        XCTAssertFalse(source.contains("@MainActor"))
    }

    func testSceneBuildProductLoaderRegistryLoadsOffMainAndCachesProducts() async throws {
        let loader = SceneBuildProductLoaderTestDouble()
        let registry = SceneBuildProductLoaderRegistry(loaders: [loader])
        let request = SceneBuildProductLoadRequest(
            url: URL(fileURLWithPath: "/tmp/generated.testscene")
        )
        let worker = SceneBuildWorker()

        let firstJob = worker.build { reporter in
            try await registry.load(request, reporter: reporter)
        }
        let firstProduct = try await firstJob.value()
        let firstProgress = await collectProgress(from: firstJob)

        let secondJob = worker.build { reporter in
            try await registry.load(request, reporter: reporter)
        }
        let secondProduct = try await secondJob.value()
        let secondProgress = await collectProgress(from: secondJob)

        XCTAssertEqual(firstProduct.sourceURL, request.url)
        XCTAssertEqual(secondProduct.sourceURL, request.url)
        XCTAssertEqual(firstProgress.map(\.phase), [.decoding])
        XCTAssertEqual(firstProgress.first?.message, "background")
        XCTAssertEqual(secondProgress.map(\.phase), [.readyToCommit])
        let loadCount = await loader.loadCount()
        let cachedProductCount = await registry.cachedProductCount
        XCTAssertEqual(loadCount, 1)
        XCTAssertEqual(cachedProductCount, 1)
    }

    @MainActor
    func testBuildProductCommitsSceneAssetOnMainActor() throws {
        let scene = Scene()
        let asset = SceneAsset(
            environment: SceneEnvironment(
                background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
                ambientLight: .color(Vector3(0.04, 0.05, 0.06))
            ),
            meshes: [
                SceneMeshAsset(
                    name: "Generated Wall",
                    mesh: MeshAsset(mesh: Primitives.triangle()),
                    material: .basic(BasicMaterialDescriptor(color: Vector3(0.8, 0.7, 0.4))),
                    position: Vector3(1, 2, 3)
                )
            ]
        )
        let product = SceneBuildProduct(sceneAsset: asset)

        assertSendable(product)
        let nodes = scene.commitSceneBuildProduct(product)

        XCTAssertEqual(scene.environment, asset.environment)
        XCTAssertEqual(nodes.count, 1)
        XCTAssertEqual(nodes[0].name, "Generated Wall")
        XCTAssertEqual(nodes[0].position, Vector3(1, 2, 3))
        let material = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self)?.material as? BasicMaterial)
        XCTAssertEqual(material.color, Vector3(0.8, 0.7, 0.4))
    }

    @MainActor
    func testBuildProductResponsiveCommitReportsBatches() async throws {
        let scene = Scene()
        let asset = SceneAsset(
            cameras: [
                SceneCameraAsset(name: "Camera", position: Vector3(0, 1, 4), isActive: true)
            ],
            lights: [
                SceneLightAsset(name: "Light", type: .point, position: Vector3(1, 2, 3))
            ],
            meshes: [
                SceneMeshAsset(name: "Mesh A", mesh: MeshAsset(mesh: Primitives.triangle())),
                SceneMeshAsset(name: "Mesh B", mesh: MeshAsset(mesh: Primitives.quad()))
            ],
            nodes: [
                SceneNodeAsset(
                    name: "Parent",
                    children: [
                        SceneNodeAsset(name: "Child")
                    ]
                )
            ]
        )
        let product = SceneBuildProduct(sceneAsset: asset)
        var progress: [SceneBuildProgress] = []

        let topLevelNodes = await scene.commitSceneBuildProduct(
            product,
            options: SceneBuildCommitOptions(batchSize: 2),
            progress: { update in
                progress.append(update)
            }
        )

        XCTAssertEqual(asset.buildUnitCount, 6)
        XCTAssertEqual(progress.map(\.phase), [.committing, .committing, .committing])
        XCTAssertEqual(progress.map(\.completedUnitCount), [2, 4, 6])
        XCTAssertEqual(progress.map(\.totalUnitCount), [6, 6, 6])
        XCTAssertEqual(topLevelNodes.map(\.name), ["Mesh A", "Mesh B", "Parent"])
        XCTAssertEqual(scene.root.children.count, 5)
        XCTAssertEqual(scene.activeCamera?.name, "Camera")
    }

    func testResponsiveSceneAssetCommitSourceYieldsBetweenBatches() throws {
        let source = try String(
            contentsOf: atomicBaseSourceURL("Assets", "SceneAssetAssembly.swift"),
            encoding: .utf8
        )

        XCTAssertTrue(source.contains("Task.yield()"))
        XCTAssertTrue(source.contains("SceneBuildCommitOptions"))
        XCTAssertTrue(source.contains("didMaterializeUnit"))
    }

    private func assertSendable<T: Sendable>(_ value: T) {
        _ = value
    }

    private func atomicBaseSourceURL(_ components: String...) -> URL {
        var directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        while directory.lastPathComponent != "AtomicBase" {
            let parent = directory.deletingLastPathComponent()
            if parent.path == directory.path { break }
            directory = parent
        }

        return components.reduce(directory.appendingPathComponent("Sources")) { url, component in
            url.appendingPathComponent(component)
        }
    }

    private func collectProgress(from job: SceneBuildJob) async -> [SceneBuildProgress] {
        var updates: [SceneBuildProgress] = []
        for await update in job.progress {
            updates.append(update)
        }
        return updates
    }
}

final class SceneBuildProductLoaderTestDouble: SceneBuildProductLoader, @unchecked Sendable {
    let supportedFileExtensions: Set<String> = ["testscene"]

    private let counter = SceneBuildProductLoaderTestCounter()

    func loadCount() async -> Int {
        await counter.count
    }

    func loadSceneBuildProduct(
        _ request: SceneBuildProductLoadRequest,
        reporter: SceneBuildProgressReporter
    ) async throws -> SceneBuildProduct {
        await counter.increment()

        reporter.report(SceneBuildProgress(
            phase: .decoding,
            completedUnitCount: 1,
            totalUnitCount: 1,
            message: pthread_main_np() == 1 ? "main" : "background"
        ))
        return SceneBuildProduct(
            sceneAsset: SceneAsset(
                meshes: [
                    SceneMeshAsset(
                        name: "Loaded \(request.url.lastPathComponent)",
                        mesh: MeshAsset(mesh: Primitives.cube()),
                        material: .basic(BasicMaterialDescriptor(color: Vector3(0.2, 0.6, 0.4)))
                    )
                ]
            )
        )
    }
}

private actor SceneBuildProductLoaderTestCounter {
    private(set) var count = 0

    func increment() {
        count += 1
    }
}
