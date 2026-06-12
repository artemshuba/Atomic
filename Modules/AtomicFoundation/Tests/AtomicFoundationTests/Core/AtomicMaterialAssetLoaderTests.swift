import XCTest
import Metal
import MetalKit
@testable import AtomicFoundation

final class AtomicMaterialAssetLoaderTests: XCTestCase {
    @MainActor
    func testLoadsAtomicMaterialAssetDocument() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicMaterialAssetLoaderTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let materialURL = directory.appendingPathComponent("Oak.amaterial")
        let document = AtomicMaterialAssetDocument(
            color: [0.7, 0.5, 0.3],
            roughness: 0.28,
            metallic: 0.12,
            specularStrength: 0.8,
            isEmissive: true,
            lightingEnabled: false,
            usesVertexColor: true,
            cullMode: .none
        )
        let data = try JSONEncoder().encode(document)
        try data.write(to: materialURL)

        let renderer = try XCTUnwrap(AtomicMaterialStubRenderer())
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader()])
        let context = AssetLoadingContext(renderer: renderer, registry: registry)
        let asset = try await registry.load(
            AssetLoadRequest(url: materialURL, requestedKind: .material),
            context: context
        )

        guard case .material(.basic(let descriptor)) = asset else {
            return XCTFail("Expected basic material asset")
        }

        XCTAssertEqual(descriptor.color, Vector3(0.7, 0.5, 0.3))
        XCTAssertEqual(descriptor.roughness, 0.28, accuracy: 0.001)
        XCTAssertEqual(descriptor.metallic, 0.12, accuracy: 0.001)
        XCTAssertEqual(descriptor.specularStrength, 0.8, accuracy: 0.001)
        XCTAssertTrue(descriptor.isEmissive)
        XCTAssertFalse(descriptor.lightingEnabled)
        XCTAssertTrue(descriptor.usesVertexColor)
        XCTAssertEqual(descriptor.cullMode, .none)
    }
}

private final class AtomicMaterialStubRenderer: Renderer {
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
