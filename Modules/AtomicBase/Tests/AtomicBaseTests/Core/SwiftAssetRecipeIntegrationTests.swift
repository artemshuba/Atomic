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
    @MainActor
    func testMeasuredStackAndSeparateEndsMatchLoadedGeometry() async throws {
        let brown = AssetMaterial(red: 0.4, green: 0.2, blue: 0.1)
        let pale = AssetMaterial(red: 0.8, green: 0.6, blue: 0.3)
        let asset = AssetStack(along: .y, spacing: 0.2) {
            Box(width: 3, height: 0.1, depth: 2)
            Cylinder(radius: 0.5, length: 2, along: .x).materials(side: brown, ends: pale)
        }.grounded()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("swift-layout-\(UUID().uuidString).arecipe")
        defer { try? FileManager.default.removeItem(at: url) }
        try AssetRecipe(asset).encoded().write(to: url)
        let loaded = try await AtomicAssetRecipeLoader.load(at: url, context: AssetLoadingContext(registry: AssetRegistry()))
        XCTAssertTrue(loaded.issues.isEmpty, "\(loaded.issues)")
        let scene = Scene()
        let roots = scene.addSceneNodes(loaded.nodes, parent: scene.root)
        var meshNodes: [Node] = []
        func visit(_ node: Node) {
            if node.getComponent(MeshComponent.self) != nil { meshNodes.append(node) }
            for child in node.children { visit(child) }
        }
        for root in roots { visit(root) }
        XCTAssertEqual(meshNodes.count, 4)
        func points(_ node: Node) throws -> [Vector4] {
            let mesh = try XCTUnwrap(node.getComponent(MeshComponent.self)).mesh
            return mesh.vertices.map { node.worldMatrix * Vector4($0.position.x, $0.position.y, $0.position.z, 1) }
        }
        let base = try points(meshNodes[0])
        let shell = try points(meshNodes[1])
        XCTAssertEqual(try XCTUnwrap(base.map(\.y).min()), 0, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(shell.map(\.y).min()) - XCTUnwrap(base.map(\.y).max()), 0.2, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(shell.map(\.y).max()), 1.3, accuracy: 0.0001)
        for (index, sign): (Int, Float) in [(2, 1), (3, -1)] {
            let node = meshNodes[index]
            let mesh = try XCTUnwrap(node.getComponent(MeshComponent.self))
            for point in try points(node) { XCTAssertEqual(point.x, sign, accuracy: 0.0001) }
            let normal = try XCTUnwrap(mesh.mesh.vertices.first).normal
            let worldNormal = node.worldMatrix * Vector4(normal.x, normal.y, normal.z, 0)
            XCTAssertEqual(worldNormal.x, sign, accuracy: 0.0001)
            XCTAssertEqual(try XCTUnwrap(mesh.material as? BasicMaterial).color, Vector3(0.8, 0.6, 0.3))
        }
    }

}
