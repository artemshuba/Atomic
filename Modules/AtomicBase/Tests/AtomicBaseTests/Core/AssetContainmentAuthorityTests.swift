import Foundation
import XCTest
@testable import AtomicBase

/// Policy-scoped cache and filesystem regression coverage from C6.
@MainActor
final class AssetContainmentAuthorityTests: XCTestCase {
    func testAssetRegistryRevalidatesWhenContainmentPolicyChanges() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let sceneURL = directory.appendingPathComponent("escape.ascene")
        try Data(Self.escapingScene.utf8).write(to: sceneURL)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        _ = try await registry.load(AssetLoadRequest(url: sceneURL, requestedKind: .scene), context: context)
        do {
            _ = try await registry.load(AssetLoadRequest(
                url: sceneURL, requestedKind: .scene, referenceContainmentRootURL: directory
            ), context: context)
            XCTFail("A cached unrestricted scene must not bypass a later containment policy")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case .referenceOutsideContainmentRoot = error else {
                return XCTFail("Unexpected loader error: \(error)")
            }
        }
    }

    func testProductRegistryRevalidatesWhenContainmentPolicyChanges() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let sceneURL = directory.appendingPathComponent("escape.ascene")
        try Data(Self.escapingScene.utf8).write(to: sceneURL)
        let registry = SceneBuildProductLoaderRegistry.engineDefaults()
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        defer { stream.continuation.finish() }
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)
        _ = try await registry.load(SceneBuildProductLoadRequest(url: sceneURL), reporter: reporter)
        do {
            _ = try await registry.load(SceneBuildProductLoadRequest(
                url: sceneURL, referenceContainmentRootURL: directory
            ), reporter: reporter)
            XCTFail("A cached unrestricted product must not bypass a later containment policy")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case .referenceOutsideContainmentRoot = error else {
                return XCTFail("Unexpected loader error: \(error)")
            }
        }
    }

    func testContainedMaterialCannotResolveAnOutsideTexture() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let sceneURL = directory.appendingPathComponent("scene.ascene")
        let materialURL = directory.appendingPathComponent("surface.amaterial")
        let material = AtomicMaterialAssetDocument(type: "textured", diffuseTexture: "../outside.png")
        try JSONEncoder().encode(material).write(to: materialURL)
        try Data(#"{"meshes":[{"name":"Panel","procedural":{"type":"cube"},"material":{"asset":"surface.amaterial"}}]}"#.utf8)
            .write(to: sceneURL)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader(), AtomicMaterialAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(
            url: sceneURL, requestedKind: .scene, referenceContainmentRootURL: directory
        ), context: AssetLoadingContext(registry: registry))
        guard case .scene(let scene) = loaded else { return XCTFail("Expected scene") }
        XCTAssertEqual(scene.issues.count, 1, "Escaping material dependency should be reported and replaced by fallback")
        guard let mesh = scene.meshes.first else { return XCTFail("Expected panel") }
        guard case .basic = mesh.material else {
            return XCTFail("Outside texture survived the containment boundary inside an external material")
        }
    }

    func testContainmentRejectsSymlinkEscape() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let root = directory.appendingPathComponent("root", isDirectory: true)
        let outside = directory.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("linked"), withDestinationURL: outside)
        XCTAssertThrowsError(try SceneAssetReferenceContainment.$rootURL.withValue(root) {
            try SceneAssetReferenceContainment.resolveURL(reference: "linked/texture.png", baseURL: root, path: "material.diffuseTexture")
        }, "Containment is a filesystem boundary, so an in-root symlink cannot resolve outside it")
    }

    func testNestedMaterialCacheSeparatesBothPolicyOrders() async throws {
        for restrictedFirst in [false, true] {
            let directory = try temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let materialURL = directory.appendingPathComponent("surface.amaterial")
            try JSONEncoder().encode(AtomicMaterialAssetDocument(type: "textured", diffuseTexture: "../outside.png"))
                .write(to: materialURL)
            let sceneURL = directory.appendingPathComponent("scene.ascene")
            try Data(#"{"meshes":[{"procedural":{"type":"cube"},"material":{"asset":"surface.amaterial"}}]}"#.utf8).write(to: sceneURL)
            let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader(), AtomicMaterialAssetLoader()])
            let context = AssetLoadingContext(registry: registry)
            for restricted in [restrictedFirst, !restrictedFirst, restrictedFirst] {
                let loaded = try await registry.load(AssetLoadRequest(url: sceneURL, requestedKind: .scene,
                    referenceContainmentRootURL: restricted ? directory : nil), context: context)
                guard case .scene(let scene) = loaded else { return XCTFail("Expected scene") }
                XCTAssertEqual(scene.issues.count, restricted ? 1 : 0)
                let material = try XCTUnwrap(scene.meshes.first?.material)
                if restricted {
                    guard case .basic(let fallback) = material else { return XCTFail("Expected containment fallback") }
                    XCTAssertEqual(fallback.color, Vector3(1, 0, 1))
                } else {
                    guard case .textured(let textured) = material else { return XCTFail("Restricted cache poisoned unrestricted load") }
                    XCTAssertEqual(textured.diffuseTexture?.url.lastPathComponent, "outside.png")
                }
            }
        }
    }

    func testProductCacheSeparatesBothPolicyOrdersAndEquivalentRootsReuse() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let inner = directory.appendingPathComponent("inner", isDirectory: true)
        try FileManager.default.createDirectory(at: inner, withIntermediateDirectories: true)
        let alias = directory.appendingPathComponent("alias", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: inner)
        let sceneURL = inner.appendingPathComponent("scene.ascene")
        try Data(Self.escapingScene.utf8).write(to: sceneURL)
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        defer { stream.continuation.finish() }
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)
        for restrictedFirst in [false, true] {
            let registry = SceneBuildProductLoaderRegistry.engineDefaults()
            for restricted in [restrictedFirst, !restrictedFirst, restrictedFirst] {
                do {
                    let product = try await registry.load(SceneBuildProductLoadRequest(url: sceneURL,
                        referenceContainmentRootURL: restricted ? inner : directory), reporter: reporter)
                    XCTAssertFalse(restricted, "A wider root cache cannot satisfy the inner policy")
                    XCTAssertEqual(product.sceneAsset.meshes.count, 1)
                } catch let error as AtomicSceneAssetLoaderError {
                    XCTAssertTrue(restricted)
                    guard case .referenceOutsideContainmentRoot = error else { return XCTFail("Unexpected error: \(error)") }
                }
            }
            let count = await registry.cachedProductCount
            XCTAssertEqual(count, 1, "Failed contained loads never enter the cache")
        }
        try Data(#"{"meshes":[{"procedural":{"type":"cube"}}]}"#.utf8).write(to: sceneURL)
        let registry = SceneBuildProductLoaderRegistry.engineDefaults()
        for root in [inner, alias] {
            _ = try await registry.load(SceneBuildProductLoadRequest(url: sceneURL, referenceContainmentRootURL: root), reporter: reporter)
        }
        let count = await registry.cachedProductCount
        XCTAssertEqual(count, 1, "Canonical root aliases identify the same policy")
    }

    func testEveryNativeMaterialTextureSlotEnforcesDirectLoadPolicy() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("material.amaterial")
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        let base = try JSONEncoder().encode(AtomicMaterialAssetDocument(type: "textured"))
        let fields = ["diffuseTexture", "specularTexture", "normalTexture", "roughnessTexture", "metallicTexture",
                      "ambientOcclusionTexture", "occlusionRoughnessMetallicTexture", "emissionTexture", "lightmapTexture", "displacementTexture"]
        for field in fields {
            var document = try XCTUnwrap(JSONSerialization.jsonObject(with: base) as? [String: Any])
            document[field] = "../outside.png"
            try JSONSerialization.data(withJSONObject: document).write(to: url)
            do {
                _ = try await AtomicMaterialAssetLoader().load(AssetLoadRequest(url: url,
                    referenceContainmentRootURL: directory), context: context)
                XCTFail("Escaping \(field) survived")
            } catch let error as AtomicSceneAssetLoaderError {
                XCTAssertEqual(error, .referenceOutsideContainmentRoot(path: "material.\(field)", reference: "../outside.png"))
            }
        }
    }

    func testMaterialXDirectAndNestedLoadsPropagatePolicy() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("surface.mtlx")
        try Data(#"<materialx version="1.38"><image name="basecolor" type="color3"><input name="file" type="filename" value="../outside.png"/></image></materialx>"#.utf8).write(to: url)
        XCTAssertThrowsError(try MaterialXMaterialAssetLoader().loadMaterialAsset(at: url, referenceContainmentRootURL: directory)) { error in
            XCTAssertEqual(error as? AtomicSceneAssetLoaderError,
                           .referenceOutsideContainmentRoot(path: "material.image", reference: "../outside.png"))
        }
        let sceneURL = directory.appendingPathComponent("scene.ascene")
        try Data(#"{"meshes":[{"procedural":{"type":"cube"},"material":{"asset":"surface.mtlx"}}]}"#.utf8).write(to: sceneURL)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader(), MaterialXMaterialAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        _ = try await registry.load(AssetLoadRequest(url: url, requestedKind: .material), context: context)
        let result = try await registry.load(AssetLoadRequest(url: sceneURL, referenceContainmentRootURL: directory), context: context)
        guard case .scene(let scene) = result else { return XCTFail("Expected scene") }
        XCTAssertEqual(scene.issues.count, 1)
        guard case .basic = scene.meshes.first?.material else { return XCTFail("Expected safe material fallback") }
    }

    func testInheritedPolicyCannotBeErasedOrWidened() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let sceneURL = directory.appendingPathComponent("scene.ascene")
        try Data(Self.escapingScene.utf8).write(to: sceneURL)
        let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        _ = try await registry.load(AssetLoadRequest(url: sceneURL), context: context)
        for requested in [nil, directory.deletingLastPathComponent()] as [URL?] {
            do {
                _ = try await SceneAssetReferenceContainment.$rootURL.withValue(directory) {
                    try await registry.load(AssetLoadRequest(url: sceneURL, referenceContainmentRootURL: requested), context: context)
                }
                XCTFail("Nested request erased or widened its parent root")
            } catch is AtomicSceneAssetLoaderError { }
        }
        XCTAssertNil(SceneAssetReferenceContainment.rootURL, "Scoped policy must unwind after failure")
    }

    func testCanonicalSymlinksParentTraversalDanglingLinksAndLoops() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let root = directory.appendingPathComponent("root", isDirectory: true)
        let child = root.appendingPathComponent("child", isDirectory: true)
        let outside = directory.appendingPathComponent("outside/deep", isDirectory: true)
        for path in [child, outside] { try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true) }
        try Data([1]).write(to: child.appendingPathComponent("texture.png"))
        try Data([2]).write(to: root.appendingPathComponent("texture.png"))
        let fm = FileManager.default
        try fm.createSymbolicLink(at: root.appendingPathComponent("inside"), withDestinationURL: child)
        try fm.createSymbolicLink(at: root.appendingPathComponent("escape"), withDestinationURL: outside)
        try fm.createSymbolicLink(at: root.appendingPathComponent("dangling"), withDestinationURL: directory.appendingPathComponent("missing"))
        try fm.createSymbolicLink(atPath: root.appendingPathComponent("loop").path, withDestinationPath: "loop")
        try SceneAssetReferenceContainment.$rootURL.withValue(root) {
            let allowed = try SceneAssetReferenceContainment.resolveURL(reference: "inside/texture.png", baseURL: root, path: "texture")
            XCTAssertEqual(try Data(contentsOf: allowed), Data([1]))
            XCTAssertFalse(allowed.pathComponents.contains("inside"))
            let parent = try SceneAssetReferenceContainment.resolveURL(reference: "inside/../texture.png", baseURL: root, path: "texture")
            XCTAssertEqual(try Data(contentsOf: parent), Data([2]))
            XCTAssertFalse(parent.pathComponents.contains("inside"))
            for reference in ["escape/texture.png", "escape/../texture.png", "dangling/texture.png", "loop/texture.png"] {
                XCTAssertThrowsError(try SceneAssetReferenceContainment.resolveURL(reference: reference, baseURL: root, path: "texture"), reference)
            }
        }
    }

    func testContainedModelIORequestsFailBeforeImporting() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let absent = directory.appendingPathComponent("not-read.obj")
        let registry = AssetRegistry(loaders: [ModelIOSceneAssetLoader()])
        do {
            _ = try await registry.load(AssetLoadRequest(url: absent, referenceContainmentRootURL: directory), context: AssetLoadingContext(registry: registry))
            XCTFail("Opaque importer ignored the policy")
        } catch let error as ModelIOSceneAssetLoaderError {
            XCTAssertEqual(error, .referenceContainmentUnsupported(absent))
        }
        let products = SceneBuildProductLoaderRegistry.engineDefaults()
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        defer { stream.continuation.finish() }
        do {
            _ = try await products.load(SceneBuildProductLoadRequest(url: absent, referenceContainmentRootURL: directory),
                reporter: SceneBuildProgressReporter(continuation: stream.continuation))
            XCTFail("Opaque product importer ignored the policy")
        } catch let error as ModelIOSceneAssetLoaderError {
            XCTAssertEqual(error, .referenceContainmentUnsupported(absent))
        }
    }

    func testLegacyRegistryReusesEquivalentRootAliasesAndAllowedTextureBytes() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let root = directory.appendingPathComponent("root", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let alias = directory.appendingPathComponent("alias", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: root)
        try Data([4, 8, 15, 16]).write(to: root.appendingPathComponent("texture.png"))
        let materialURL = root.appendingPathComponent("surface.amaterial")
        try JSONEncoder().encode(AtomicMaterialAssetDocument(type: "textured", diffuseTexture: "texture.png"))
            .write(to: materialURL)
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader()])
        let context = AssetLoadingContext(registry: registry)
        for boundary in [root, alias] {
            let loaded = try await registry.load(AssetLoadRequest(url: materialURL, requestedKind: .material,
                referenceContainmentRootURL: boundary), context: context)
            guard case .material(.textured(let material)) = loaded else { return XCTFail("Expected allowed material") }
            let texture = try XCTUnwrap(material.diffuseTexture)
            XCTAssertEqual(try Data(contentsOf: texture.url), Data([4, 8, 15, 16]))
        }
        XCTAssertEqual(registry.cachedAssetCount, 1)
    }

    func testDirectMaterialXValueLoadingWorksOffMainActor() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("background.mtlx")
        try Data(#"<materialx version="1.38"><image name="basecolor" type="color3"><input name="file" type="filename" value="texture.png"/></image></materialx>"#.utf8).write(to: url)
        let material = try await Task.detached {
            try MaterialXMaterialAssetLoader().loadMaterialAsset(at: url, referenceContainmentRootURL: directory)
        }.value
        guard case .textured(let descriptor) = material else { return XCTFail("Expected background-loaded material") }
        XCTAssertEqual(descriptor.diffuseTexture?.url.lastPathComponent, "texture.png")
    }

    func testNativeMaterialPreservesFilesystemLoopErrorAndPath() async throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let loop = directory.appendingPathComponent("loop")
        try FileManager.default.createSymbolicLink(atPath: loop.path, withDestinationPath: "loop")
        let materialURL = directory.appendingPathComponent("surface.amaterial")
        try JSONEncoder().encode(AtomicMaterialAssetDocument(type: "textured", diffuseTexture: "loop/texture.png"))
            .write(to: materialURL)
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader()])
        do {
            _ = try await registry.load(AssetLoadRequest(url: materialURL, referenceContainmentRootURL: directory),
                                       context: AssetLoadingContext(registry: registry))
            XCTFail("Loop must fail resolution")
        } catch {
            let underlying = error as NSError
            XCTAssertEqual(underlying.domain, NSPOSIXErrorDomain)
            XCTAssertEqual(underlying.code, Int(ELOOP))
            XCTAssertEqual((underlying.userInfo[NSFilePathErrorKey] as? String).map { URL(fileURLWithPath: $0).lastPathComponent }, "loop")
        }
    }

    func testRecipePackageManifestAndPayloadSymlinksCannotEscapeEitherLoader() async throws {
        for escapingMember in ["asset.json", "recipe.ascene"] {
            let directory = try temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let root = directory.appendingPathComponent("root", isDirectory: true)
            let package = root.appendingPathComponent("Part.aasset", isDirectory: true)
            try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
            let manifest = Data(#"{"version":1,"type":"recipe","name":"Part"}"#.utf8)
            let recipe = Data(#"{"version":1,"nodes":[{"name":"UnexpectedOutside","procedural":{"type":"cube"}}]}"#.utf8)
            for (name, data) in [("asset.json", manifest), ("recipe.ascene", recipe)] {
                if name == escapingMember {
                    let outside = directory.appendingPathComponent(name)
                    try data.write(to: outside)
                    try FileManager.default.createSymbolicLink(at: package.appendingPathComponent(name), withDestinationURL: outside)
                } else { try data.write(to: package.appendingPathComponent(name)) }
            }
            XCTAssertThrowsError(try SceneAssetReferenceContainment.$rootURL.withValue(root) {
                try AtomicAssetPackage.payloadURL(for: .recipe, at: package)
            }, escapingMember)
            let sceneURL = root.appendingPathComponent("scene.ascene")
            try Data(#"{"nodes":[{"name":"Placed","recipe":{"asset":"Part.aasset"}}]}"#.utf8).write(to: sceneURL)
            let registry = AssetRegistry(loaders: [AtomicSceneAssetLoader()])
            let loaded = try await registry.load(AssetLoadRequest(url: sceneURL, referenceContainmentRootURL: root),
                context: AssetLoadingContext(registry: registry))
            guard case .scene(let legacy) = loaded else { return XCTFail("Expected scene") }
            let stream = AsyncStream<SceneBuildProgress>.makeStream()
            defer { stream.continuation.finish() }
            let product = try await AtomicSceneBuildProductLoader().loadSceneBuildProduct(
                SceneBuildProductLoadRequest(url: sceneURL, referenceContainmentRootURL: root),
                reporter: SceneBuildProgressReporter(continuation: stream.continuation))
            for scene in [legacy, product.sceneAsset] {
                XCTAssertEqual(scene.issues.count, 1, escapingMember)
                XCTAssertEqual(scene.nodes.first?.children.count, 0, escapingMember)
            }
        }
    }

    func testMaterialBaseDirectoryDoesNotDependOnURLDirectoryHint() throws {
        let material = try AtomicMaterialAssetDocument(type: "textured", diffuseTexture: "../Textures/color.png")
            .makeMaterialAsset(baseURL: URL(fileURLWithPath: "/tmp/Project/Assets/Materials", isDirectory: false))
        guard case .textured(let descriptor) = material else { return XCTFail("Expected textured material") }
        XCTAssertEqual(descriptor.diffuseTexture?.url.path, "/tmp/Project/Assets/Textures/color.png")
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("atomic-audit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static let escapingScene = #"{"meshes":[{"name":"Panel","procedural":{"type":"cube"},"material":{"type":"textured","diffuseTexture":"../outside.png"}}]}"#
}
