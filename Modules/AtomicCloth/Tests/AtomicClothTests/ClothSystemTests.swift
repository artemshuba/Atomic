import XCTest
import AtomicBase
@testable import AtomicCloth

@MainActor
final class ClothSystemTests: XCTestCase {
    /// Mirrors the editor path: a ClothSystem registered on a Scene, a cloth node with a MeshComponent,
    /// driven only by `scene.update(_:)`. Verifies the system steps the solver AND rebuilds the render
    /// mesh (new id ⇒ the render index/GPU cache re-uploads).
    func testClothSystemStepsAndRebuildsMeshViaSceneUpdate() {
        let scene = Scene()
        scene.addSystem(ClothSystem())

        let cloth = ClothComponent.grid(
            rows: 6,
            columns: 6,
            origin: Vector3(-1, 3, 0),
            columnStep: Vector3(0.4, 0, 0),
            rowStep: Vector3(0, -0.4, 0),
            colliders: [],
            isPinned: { _, _ in false }  // unpinned: the whole sheet falls, so motion is unambiguous
        )
        let node = scene.addMesh(name: "Cloth", mesh: cloth.renderMesh(), material: BasicMaterial(color: cloth.color))
        node.addComponent(cloth)

        let meshIDBefore = node.getComponent(MeshComponent.self)?.mesh.id
        let minYBefore = cloth.state.positions.map(\.y).min() ?? 0

        for _ in 0..<30 { scene.update(1.0 / 60.0) }

        let meshIDAfter = node.getComponent(MeshComponent.self)?.mesh.id
        let minYAfter = cloth.state.positions.map(\.y).min() ?? 0

        XCTAssertLessThan(minYAfter, minYBefore - 0.05, "ClothSystem should advance the cloth via scene.update")
        XCTAssertNotEqual(meshIDBefore, meshIDAfter, "ClothSystem should rebuild the MeshComponent mesh each step")
    }
}
