import MetalKit
import XCTest
@testable import AtomicFoundation

@MainActor
final class AssetRegistryTests: XCTestCase {
    func testFindsLoaderByFileExtension() {
        let registry = AssetRegistry()
        let loader = StubAssetLoader(extensions: ["mesh"])
        registry.register(loader)

        let request = AssetLoadRequest(url: URL(fileURLWithPath: "/tmp/chair.mesh"))

        XCTAssertTrue(registry.loader(for: request) === loader)
    }

    func testReplacesSameLoaderInstanceWhenRegisteredAgain() {
        let registry = AssetRegistry()
        let loader = StubAssetLoader(extensions: ["mesh"])

        registry.register(loader)
        registry.register(loader)

        let request = AssetLoadRequest(url: URL(fileURLWithPath: "/tmp/chair.mesh"))
        XCTAssertTrue(registry.loader(for: request) === loader)
    }

    func testThrowsWhenLoadedAssetKindDoesNotMatchRequest() async throws {
        let registry = AssetRegistry()
        registry.register(StubAssetLoader(extensions: ["mesh"], asset: .mesh(MeshAsset(mesh: Primitives.triangle()))))

        let renderer = try XCTUnwrap(StubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(
            url: URL(fileURLWithPath: "/tmp/chair.mesh"),
            requestedKind: .scene
        )

        do {
            _ = try await registry.load(request, context: context)
            XCTFail("Expected kind mismatch")
        } catch let error as AssetRegistryError {
            XCTAssertEqual(error, .loadedUnexpectedKind(expected: .scene, actual: .mesh))
        }
    }

    func testTextureAssetUsesTextureReference() {
        let reference = TextureReference.file(URL(fileURLWithPath: "/tmp/wall.png"))
        let asset = LoadedAsset.texture(reference)

        XCTAssertEqual(asset.kind, .texture)
        if case .texture(let loadedReference) = asset {
            XCTAssertEqual(loadedReference, reference)
        } else {
            XCTFail("Expected texture asset")
        }
    }

    func testCachesLoadedAssetForSameRequest() async throws {
        let registry = AssetRegistry()
        let loader = StubAssetLoader(extensions: ["mesh"])
        registry.register(loader)

        let renderer = try XCTUnwrap(StubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(
            url: URL(fileURLWithPath: "/tmp/cached.mesh"),
            requestedKind: .mesh
        )

        _ = try await registry.load(request, context: context)
        _ = try await registry.load(request, context: context)

        XCTAssertEqual(loader.loadCount, 1)
        XCTAssertEqual(registry.cachedAssetCount, 1)
    }

    func testReloadIgnoringCacheCallsLoaderAgain() async throws {
        let registry = AssetRegistry()
        let loader = StubAssetLoader(extensions: ["mesh"])
        registry.register(loader)

        let renderer = try XCTUnwrap(StubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let url = URL(fileURLWithPath: "/tmp/reload.mesh")

        _ = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh),
            context: context
        )
        _ = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh, cachePolicy: .reloadIgnoringCache),
            context: context
        )

        XCTAssertEqual(loader.loadCount, 2)
        XCTAssertEqual(registry.cachedAssetCount, 1)
    }

    func testClearCacheForcesNextLoadToCallLoader() async throws {
        let registry = AssetRegistry()
        let loader = StubAssetLoader(extensions: ["mesh"])
        registry.register(loader)

        let renderer = try XCTUnwrap(StubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let request = AssetLoadRequest(
            url: URL(fileURLWithPath: "/tmp/clear.mesh"),
            requestedKind: .mesh
        )

        _ = try await registry.load(request, context: context)
        registry.clearCache()
        _ = try await registry.load(request, context: context)

        XCTAssertEqual(loader.loadCount, 2)
        XCTAssertEqual(registry.cachedAssetCount, 1)
    }

    func testRequestedKindIsPartOfCacheKey() async throws {
        let registry = AssetRegistry()
        let loader = StubAssetLoader(extensions: ["mesh"])
        registry.register(loader)

        let renderer = try XCTUnwrap(StubRenderer())
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let url = URL(fileURLWithPath: "/tmp/kind.mesh")

        _ = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: nil),
            context: context
        )
        _ = try await registry.load(
            AssetLoadRequest(url: url, requestedKind: .mesh),
            context: context
        )

        XCTAssertEqual(loader.loadCount, 2)
        XCTAssertEqual(registry.cachedAssetCount, 2)
    }
}

private final class StubAssetLoader: AssetLoader {
    let supportedFileExtensions: Set<String>
    let asset: LoadedAsset
    private(set) var loadCount = 0

    init(extensions: Set<String>, asset: LoadedAsset = .mesh(MeshAsset(mesh: Primitives.triangle()))) {
        self.supportedFileExtensions = extensions
        self.asset = asset
    }

    func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        loadCount += 1
        return asset
    }
}

@MainActor
private final class StubRenderer: Renderer {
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
