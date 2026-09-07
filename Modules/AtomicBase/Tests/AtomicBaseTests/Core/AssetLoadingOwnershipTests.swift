import XCTest
@testable import AtomicBase

/// Explicit gates make completion order independent of scheduler timing or artificial sleeps.
actor AssetLoadingTestGate {
    private var entered = false
    private var entrance: [CheckedContinuation<Void, Never>] = []
    private var release: CheckedContinuation<Void, Never>?

    func suspend() async {
        entered = true
        entrance.forEach { $0.resume() }
        entrance.removeAll()
        await withCheckedContinuation { release = $0 }
    }

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { entrance.append($0) }
    }

    func resume() { release?.resume(); release = nil }
}

private actor GatedProductLoader: SceneBuildProductLoader {
    nonisolated let supportedFileExtensions: Set<String> = ["gated"]
    let gate: AssetLoadingTestGate
    private var calls = 0
    init(gate: AssetLoadingTestGate) { self.gate = gate }
    func loadSceneBuildProduct(_ request: SceneBuildProductLoadRequest,
                               reporter: SceneBuildProgressReporter) async throws -> SceneBuildProduct {
        calls += 1
        let ordinal = calls
        if ordinal == 1 { await gate.suspend() }
        return SceneBuildProduct(sceneAsset: SceneAsset(nodes: [SceneNodeAsset(name: "load-\(ordinal)")]))
    }
}

@MainActor
private final class GatedLegacyLoader: AssetLoader {
    let supportedFileExtensions: Set<String> = ["gated"]
    let gate: AssetLoadingTestGate
    private var calls = 0
    init(gate: AssetLoadingTestGate) { self.gate = gate }
    func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        calls += 1
        let ordinal = calls
        if ordinal == 1 { await gate.suspend() }
        return .scene(SceneAsset(nodes: [SceneNodeAsset(name: "load-\(ordinal)")]))
    }
}

final class AssetLoadingOwnershipTests: XCTestCase {
    func testCancellingWaiterCancelsJobEvenWhenOperationReturnsSuccess() async throws {
        let gate = AssetLoadingTestGate()
        let job = SceneBuildWorker().build { _ in
            await gate.suspend()
            return SceneBuildProduct(sceneAsset: SceneAsset())
        }
        let waiter = Task { try await job.value() }
        await gate.waitUntilEntered()
        waiter.cancel()
        await gate.resume()
        do { _ = try await waiter.value; XCTFail("Cancelled waiter returned a product") }
        catch is CancellationError {}
        do { _ = try await job.value(); XCTFail("Waiter cancellation did not reach the job") }
        catch is CancellationError {}
    }

    func testExplicitJobCancellationRejectsNoncooperativeSuccess() async throws {
        let gate = AssetLoadingTestGate()
        let job = SceneBuildWorker().build { _ in
            await gate.suspend()
            return SceneBuildProduct(sceneAsset: SceneAsset())
        }
        await gate.waitUntilEntered()
        job.cancel()
        await gate.resume()
        do { _ = try await job.value(); XCTFail("Cancelled job returned a product") }
        catch is CancellationError {}
    }

    func testProductCacheClearRejectsLatePublication() async throws {
        let gate = AssetLoadingTestGate()
        let registry = SceneBuildProductLoaderRegistry(loaders: [GatedProductLoader(gate: gate)])
        let job = SceneBuildWorker().build { reporter in
            try await registry.load(.init(url: URL(fileURLWithPath: "/tmp/cache.gated")), reporter: reporter)
        }
        await gate.waitUntilEntered()
        await registry.clearCache()
        await gate.resume()
        _ = try await job.value()
        let count = await registry.cachedProductCount
        XCTAssertEqual(count, 0)
    }

    func testOlderProductReloadCannotReplaceNewerCacheEntry() async throws {
        let gate = AssetLoadingTestGate()
        let registry = SceneBuildProductLoaderRegistry(loaders: [GatedProductLoader(gate: gate)])
        let request = SceneBuildProductLoadRequest(url: URL(fileURLWithPath: "/tmp/cache.gated"),
                                                  cachePolicy: .reloadIgnoringCache)
        let old = SceneBuildWorker().build { try await registry.load(request, reporter: $0) }
        await gate.waitUntilEntered()
        let newer = SceneBuildWorker().build { try await registry.load(request, reporter: $0) }
        _ = try await newer.value()
        await gate.resume()
        _ = try await old.value()
        let cached = SceneBuildWorker().build {
            try await registry.load(.init(url: request.url), reporter: $0)
        }
        let product = try await cached.value()
        XCTAssertEqual(product.sceneAsset.nodes.first?.name, "load-2")
    }

    func testCancelledProductLoadCannotPopulateCache() async throws {
        let gate = AssetLoadingTestGate()
        let registry = SceneBuildProductLoaderRegistry(loaders: [GatedProductLoader(gate: gate)])
        let job = SceneBuildWorker().build {
            try await registry.load(.init(url: URL(fileURLWithPath: "/tmp/cache.gated")), reporter: $0)
        }
        await gate.waitUntilEntered()
        job.cancel()
        await gate.resume()
        do { _ = try await job.value(); XCTFail("Cancelled load returned a product") }
        catch is CancellationError {}
        let count = await registry.cachedProductCount
        XCTAssertEqual(count, 0)
    }

    @MainActor
    func testLegacyCacheClearRejectsLatePublication() async throws {
        let gate = AssetLoadingTestGate()
        let registry = AssetRegistry()
        registry.register(GatedLegacyLoader(gate: gate))
        let task = Task { _ = try await registry.load(.init(url: URL(fileURLWithPath: "/tmp/cache.gated")),
                                                   context: .init(registry: registry)) }
        await gate.waitUntilEntered()
        registry.clearCache()
        await gate.resume()
        _ = try await task.value
        XCTAssertEqual(registry.cachedAssetCount, 0)
    }

    @MainActor
    func testOlderLegacyReloadCannotReplaceNewerCacheEntry() async throws {
        let gate = AssetLoadingTestGate()
        let registry = AssetRegistry()
        registry.register(GatedLegacyLoader(gate: gate))
        let request = AssetLoadRequest(url: URL(fileURLWithPath: "/tmp/cache.gated"), cachePolicy: .reloadIgnoringCache)
        let old = Task { _ = try await registry.load(request, context: .init(registry: registry)) }
        await gate.waitUntilEntered()
        _ = try await registry.load(request, context: .init(registry: registry))
        await gate.resume()
        _ = try await old.value
        let cached = try await registry.load(.init(url: request.url), context: .init(registry: registry))
        guard case .scene(let scene) = cached else { return XCTFail("Expected scene") }
        XCTAssertEqual(scene.nodes.first?.name, "load-2")
    }

    @MainActor
    func testCancelledLegacyLoadCannotPopulateCache() async throws {
        let gate = AssetLoadingTestGate()
        let registry = AssetRegistry()
        registry.register(GatedLegacyLoader(gate: gate))
        let task = Task { _ = try await registry.load(.init(url: URL(fileURLWithPath: "/tmp/cache.gated")),
                                                   context: .init(registry: registry)) }
        await gate.waitUntilEntered()
        task.cancel()
        await gate.resume()
        do { _ = try await task.value; XCTFail("Cancelled load returned an asset") }
        catch is CancellationError {}
        XCTAssertEqual(registry.cachedAssetCount, 0)
    }
}

extension AssetLoadingOwnershipTests {
    @MainActor
    func testRecipeCancellationPropagatesInsteadOfBecomingMissingAsset() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"nodes":[{"name":"Part","procedural":{"type":"cube"},"material":{"asset":"stop.cancel"}}]}"#.utf8)
            .write(to: directory.appendingPathComponent("Part.arecipe"))
        let scene = directory.appendingPathComponent("Scene.ascene")
        try Data(#"{"nodes":[{"name":"Placed","recipe":{"asset":"Part.arecipe"}}]}"#.utf8).write(to: scene)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader(), CancellationMaterialLoader()])
        do {
            _ = try await registry.load(.init(url: scene), context: .init(registry: registry))
            XCTFail("Cancellation became a missing recipe issue")
        } catch is CancellationError {}
        XCTAssertEqual(registry.cachedAssetCount, 0)
    }

    @MainActor
    func testStandaloneRecipeCannotDiscardInheritedContainment() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let recipe = directory.appendingPathComponent("Part.arecipe")
        try Data(#"{"nodes":[{"name":"Part","procedural":{"type":"cube"},"material":{"type":"textured","diffuseTexture":"../escape.png"}}]}"#.utf8)
            .write(to: recipe)
        do {
            _ = try await SceneAssetReferenceContainment.$rootURL.withValue(directory) {
                try await AtomicAssetRecipeLoader.load(at: recipe, context: .init(registry: AssetRegistry()))
            }
            XCTFail("Recipe discarded its parent's containment root")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case .referenceOutsideContainmentRoot = error else { return XCTFail("Unexpected error: \(error)") }
        }
    }
}

@MainActor
private final class CancellationMaterialLoader: AssetLoader {
    let supportedFileExtensions: Set<String> = ["cancel"]
    func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        throw CancellationError()
    }
}

extension AssetLoadingOwnershipTests {
    func testSlowProgressConsumerRetainsOnlyNewestUpdates() async throws {
        let job = SceneBuildWorker().build { reporter in
            for i in 0..<4096 {
                reporter.report(.init(phase: .decoding, completedUnitCount: i, totalUnitCount: 4096))
            }
            reporter.report(.init(phase: .readyToCommit, completedUnitCount: 4096, totalUnitCount: 4096))
            return SceneBuildProduct(sceneAsset: SceneAsset())
        }
        _ = try await job.value()
        var updates: [SceneBuildProgress] = []
        for await update in job.progress { updates.append(update) }
        XCTAssertEqual(updates.count, 64)
        XCTAssertEqual(updates.first?.completedUnitCount, 4033)
        XCTAssertEqual(updates.last?.phase, .readyToCommit)
        XCTAssertEqual(updates.last?.fractionCompleted, 1)
    }

    func testCancelledQueuedNativePreparationNeverExecutesItsDecoder() async throws {
        let entered = AsyncStream<Void>.makeStream()
        let release = DispatchSemaphore(value: 0)
        let first = Task {
            try await NativeAssetPreparation.shared.run {
                entered.continuation.yield(())
                entered.continuation.finish()
                release.wait()
                return 1
            }
        }
        for await _ in entered.stream { break }
        let second = Task {
            try await NativeAssetPreparation.shared.run {
                XCTFail("Cancelled queued decoder must not run")
                return 2
            }
        }
        second.cancel()
        release.signal()
        let value = try await first.value
        XCTAssertEqual(value, 1)
        do { _ = try await second.value; XCTFail("Cancelled preparation returned success") }
        catch is CancellationError {}
    }

    func testNativePreparationPreservesTaskLocalPolicy() async throws {
        let root = URL(fileURLWithPath: "/private/tmp")
        let observed = try await SceneAssetReferenceContainment.$rootURL.withValue(root) {
            try await NativeAssetPreparation.shared.run { SceneAssetReferenceContainment.rootURL }
        }
        XCTAssertEqual(observed, root)
    }
}

extension AssetLoadingOwnershipTests {
    func testGenericBuildJobInheritsContainmentForCustomOperations() async throws {
        let root = URL(fileURLWithPath: "/private/tmp")
        let job = SceneAssetReferenceContainment.$rootURL.withValue(root) {
            SceneBuildWorker().build { _ in
                SceneBuildProduct(sceneAsset: SceneAsset(nodes: [SceneNodeAsset(
                    name: SceneAssetReferenceContainment.rootURL?.path ?? "unrestricted")]))
            }
        }
        let product = try await job.value()
        XCTAssertEqual(product.sceneAsset.nodes.first?.name, root.path)
    }
}
