import XCTest
@testable import AtomicBase

/// Verifies content-hash deduplication of inline scene materials at assembly: identical inline
/// descriptors share one live ``Material`` instance when opted in, while the default assembly keeps a
/// per-node instance (so a host that edits inline materials in place does not leak edits between nodes).
@MainActor
final class InlineMaterialDedupTests: XCTestCase {
    func testIdenticalInlineMaterialsShareInstanceWhenEnabled() {
        let scene = Scene()
        let asset = SceneAsset(nodes: [
            inlineNode(named: "A", color: Vector3(0.2, 0.4, 0.6)),
            inlineNode(named: "B", color: Vector3(0.2, 0.4, 0.6)),
            inlineNode(named: "C", color: Vector3(0.9, 0.1, 0.1))
        ])

        scene.addSceneAsset(asset, deduplicateInlineMaterials: true)

        let a = try? XCTUnwrap(material(named: "A", in: scene))
        let b = try? XCTUnwrap(material(named: "B", in: scene))
        let c = try? XCTUnwrap(material(named: "C", in: scene))
        XCTAssertTrue(a === b, "Content-equal inline materials should share one instance")
        XCTAssertFalse(a === c, "Different inline materials must not share an instance")
    }

    func testIdenticalInlineMaterialsStayDistinctByDefault() {
        let scene = Scene()
        let asset = SceneAsset(nodes: [
            inlineNode(named: "A", color: Vector3(0.2, 0.4, 0.6)),
            inlineNode(named: "B", color: Vector3(0.2, 0.4, 0.6))
        ])

        scene.addSceneAsset(asset)

        let a = material(named: "A", in: scene)
        let b = material(named: "B", in: scene)
        XCTAssertNotNil(a)
        XCTAssertNotNil(b)
        XCTAssertFalse(a === b, "Default assembly must keep per-node instances (no edit bleed)")
    }

    func testDedupSharesInstancesAcrossHierarchyAsync() async {
        let scene = Scene()
        let asset = SceneAsset(nodes: [
            SceneNodeAsset(
                name: "Parent",
                mesh: cube(),
                material: .basic(descriptor(Vector3(0.2, 0.4, 0.6))),
                children: [inlineNode(named: "Child", color: Vector3(0.2, 0.4, 0.6))]
            )
        ])

        await scene.addSceneAsset(asset, commitOptions: .responsive, deduplicateInlineMaterials: true)

        let parent = material(named: "Parent", in: scene)
        let child = material(named: "Child", in: scene)
        XCTAssertNotNil(parent)
        XCTAssertTrue(parent === child, "Dedup should span the whole hierarchy in one assembly pass")
    }

    // MARK: - Fixtures

    private func inlineNode(named name: String, color: Vector3) -> SceneNodeAsset {
        SceneNodeAsset(name: name, mesh: cube(), material: .basic(descriptor(color)))
    }

    private func descriptor(_ color: Vector3) -> BasicMaterialDescriptor {
        BasicMaterialDescriptor(color: color, roughness: 0.5)
    }

    private func cube() -> MeshAsset {
        MeshAsset(mesh: Primitives.cube(size: 1))
    }

    private func material(named name: String, in scene: Scene) -> AnyObject? {
        guard let material = node(named: name, under: scene.root)?
            .getComponent(MeshComponent.self)?.material else {
            return nil
        }
        return material as AnyObject
    }

    private func node(named name: String, under root: Node) -> Node? {
        if root.name == name { return root }
        for child in root.children {
            if let found = node(named: name, under: child) { return found }
        }
        return nil
    }
}
