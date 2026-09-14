import Foundation
import XCTest
import AtomicAssets
@testable import AtomicBase

final class SwiftAssetRecipeIntegrationTests: XCTestCase {
    @MainActor
    func testSwiftCompositionLoadsThroughNativeRecipeWithoutLosingDimensionsOrMaterial() async throws {
        let group = AssetGroup {
            Box(width: 4, height: 0.2, depth: 0.3)
                .material(AssetMaterial(red: 0.6, green: 0.3, blue: 0.1))
                .offset(y: 1).named("Beam")
            Cylinder(radius: 0.1, length: 2, capped: false).rotated(z: .pi / 2).named("Log")
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("swift-asset-\(UUID().uuidString).arecipe")
        defer { try? FileManager.default.removeItem(at: url) }
        try AssetRecipe(group).encoded().write(to: url)
        let loaded = try await AtomicAssetRecipeLoader.load(at: url, context: AssetLoadingContext(registry: AssetRegistry()))
        XCTAssertTrue(loaded.issues.isEmpty, "\(loaded.issues)")
        XCTAssertEqual(loaded.nodes.map(\.name), ["Beam", "Log"])
        XCTAssertEqual(loaded.nodes[0].children[0].position.y, 1)
        let scene = Scene()
        let nodes = scene.addSceneNodes(loaded.nodes, parent: scene.root)
        let beam = try XCTUnwrap(nodes[0].children[0].children[0].getComponent(MeshComponent.self))
        let vertices = beam.mesh.vertices
        XCTAssertEqual((vertices.map { $0.position.x }.max() ?? 0) - (vertices.map { $0.position.x }.min() ?? 0), 4, accuracy: 0.0001)
        let material = try XCTUnwrap(beam.material as? BasicMaterial)
        XCTAssertEqual(material.color, Vector3(0.6, 0.3, 0.1))
    }
}
