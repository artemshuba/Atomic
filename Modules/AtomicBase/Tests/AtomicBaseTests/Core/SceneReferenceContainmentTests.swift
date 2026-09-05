import XCTest
@testable import AtomicBase

/// Covers the scene-reference containment boundary: when a load request carries
/// `referenceContainmentRootURL`, every mesh/material/texture/cubemap reference resolved from the
/// scene document must stay inside that root; without a root, legacy unrestricted resolution is
/// preserved.
final class SceneReferenceContainmentTests: XCTestCase {
    // MARK: - Resolver unit tests

    func testResolvesRelativeReferenceWithoutRoot() throws {
        let base = URL(fileURLWithPath: "/tmp/project/Scenes", isDirectory: true)
        let resolved = try SceneAssetReferenceContainment.resolveURL(
            reference: "../Generated/cube.amesh",
            baseURL: base,
            path: "meshes[0].mesh"
        )
        XCTAssertEqual(resolved.path, "/tmp/project/Generated/cube.amesh")
    }

    func testAllowsParentTraversalInsideRoot() throws {
        let root = URL(fileURLWithPath: "/tmp/project", isDirectory: true)
        let base = URL(fileURLWithPath: "/tmp/project/Scenes", isDirectory: true)
        let resolved = try SceneAssetReferenceContainment.$rootURL.withValue(root) {
            try SceneAssetReferenceContainment.resolveURL(
                reference: "../Generated/cube.amesh",
                baseURL: base,
                path: "meshes[0].mesh"
            )
        }
        // Contained references now return physical paths; /tmp is a macOS alias for /private/tmp.
        XCTAssertEqual(resolved.path, "/private/tmp/project/Generated/cube.amesh")
    }

    func testRejectsEscapeAboveRoot() {
        let root = URL(fileURLWithPath: "/tmp/project", isDirectory: true)
        let base = URL(fileURLWithPath: "/tmp/project/Scenes", isDirectory: true)
        XCTAssertThrowsError(
            try SceneAssetReferenceContainment.$rootURL.withValue(root) {
                try SceneAssetReferenceContainment.resolveURL(
                    reference: "../../secrets/key.pem",
                    baseURL: base,
                    path: "meshes[0].mesh"
                )
            }
        ) { error in
            XCTAssertEqual(
                error as? AtomicSceneAssetLoaderError,
                .referenceOutsideContainmentRoot(path: "meshes[0].mesh", reference: "../../secrets/key.pem")
            )
        }
    }

    func testRejectsAbsoluteReferenceOutsideRoot() {
        let root = URL(fileURLWithPath: "/tmp/project", isDirectory: true)
        let base = URL(fileURLWithPath: "/tmp/project/Scenes", isDirectory: true)
        XCTAssertThrowsError(
            try SceneAssetReferenceContainment.$rootURL.withValue(root) {
                try SceneAssetReferenceContainment.resolveURL(
                    reference: "/etc/passwd",
                    baseURL: base,
                    path: "environment.background.file"
                )
            }
        )
    }

    func testRejectsPrefixSiblingDirectoryOfRoot() {
        // "/tmp/project-evil" shares the string prefix "/tmp/project" but is *not* inside the root;
        // the check must compare path components, not raw prefixes.
        let root = URL(fileURLWithPath: "/tmp/project", isDirectory: true)
        let base = URL(fileURLWithPath: "/tmp/project/Scenes", isDirectory: true)
        XCTAssertThrowsError(
            try SceneAssetReferenceContainment.$rootURL.withValue(root) {
                try SceneAssetReferenceContainment.resolveURL(
                    reference: "../../project-evil/texture.png",
                    baseURL: base,
                    path: "texture reference"
                )
            }
        )
    }

    // MARK: - End-to-end through the self-contained scene loader

    func testBuildProductLoaderRejectsEscapingTextureReferenceWhenRootIsSet() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("escape.ascene")
        try Data(Self.escapingTextureSceneJSON.utf8).write(to: sceneURL)

        let loader = AtomicSceneBuildProductLoader()
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)
        defer { stream.continuation.finish() }

        do {
            _ = try await loader.loadSceneBuildProduct(
                SceneBuildProductLoadRequest(url: sceneURL, referenceContainmentRootURL: directory),
                reporter: reporter
            )
            XCTFail("Expected referenceOutsideContainmentRoot")
        } catch let error as AtomicSceneAssetLoaderError {
            guard case .referenceOutsideContainmentRoot(_, let reference) = error else {
                return XCTFail("Unexpected loader error: \(error)")
            }
            XCTAssertEqual(reference, "../../outside/albedo.png")
        }
    }

    func testBuildProductLoaderAllowsEscapingReferenceWithoutRoot() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("escape.ascene")
        try Data(Self.escapingTextureSceneJSON.utf8).write(to: sceneURL)

        let loader = AtomicSceneBuildProductLoader()
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)
        defer { stream.continuation.finish() }

        // Legacy behavior: no root means unrestricted resolution (reference resolves, load succeeds;
        // the texture file itself is only touched later at render time).
        let product = try await loader.loadSceneBuildProduct(
            SceneBuildProductLoadRequest(url: sceneURL),
            reporter: reporter
        )
        XCTAssertEqual(product.sceneAsset.meshes.count, 1)
    }

    func testBuildProductLoaderAllowsContainedTextureReferenceWithRoot() async throws {
        let directory = try makeTemporaryDirectory()
        let sceneURL = directory.appendingPathComponent("contained.ascene")
        try Data(Self.containedTextureSceneJSON.utf8).write(to: sceneURL)

        let loader = AtomicSceneBuildProductLoader()
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)
        defer { stream.continuation.finish() }

        let product = try await loader.loadSceneBuildProduct(
            SceneBuildProductLoadRequest(url: sceneURL, referenceContainmentRootURL: directory),
            reporter: reporter
        )
        XCTAssertEqual(product.sceneAsset.meshes.count, 1)
    }

    // MARK: - Fixtures

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private static let escapingTextureSceneJSON = """
    {
      "meshes": [
        {
          "name": "Escaping Panel",
          "procedural": { "type": "cube" },
          "material": {
            "type": "textured",
            "diffuseTexture": "../../outside/albedo.png"
          }
        }
      ]
    }
    """

    private static let containedTextureSceneJSON = """
    {
      "meshes": [
        {
          "name": "Contained Panel",
          "procedural": { "type": "cube" },
          "material": {
            "type": "textured",
            "diffuseTexture": "textures/albedo.png"
          }
        }
      ]
    }
    """
}
