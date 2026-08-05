import XCTest
@testable import AtomicBase

/// The frame snapshot captures one material snapshot per collector-assigned material slot instead of
/// one per item. These tests pin the two properties that makes safe: items sharing a slot genuinely
/// share a material, and slot `0` — which a manually assembled item carries whatever its material —
/// is never shared.
@MainActor
final class RasterMaterialSnapshotMemoTests: XCTestCase {

    private func makeScene() throws -> (Scene, CameraComponent, [any Material]) {
        let scene = Scene()
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 24), lookAt: Vector3(0, 0, 0), fov: 70, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let materials: [any Material] = [
            BasicMaterial(color: Vector3(0.9, 0.1, 0.1)),
            BasicMaterial(color: Vector3(0.1, 0.9, 0.1)),
            BasicMaterial(color: Vector3(0.1, 0.1, 0.9))
        ]
        for index in 0..<30 {
            scene.addMesh(
                name: "mesh\(index)",
                mesh: Primitives.cube(),
                material: materials[index % materials.count],
                position: Vector3(Float(index % 6) * 2 - 5, Float(index / 6) * 2 - 2, 0)
            )
        }
        return (scene, camera, materials)
    }

    /// Every item's captured surface must be exactly what capturing it individually would produce.
    func testMemoizedCaptureMatchesPerItemCapture() throws {
        let (scene, camera, materials) = try makeScene()
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        collector.collectsSceneItems = false
        let submission = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(submission.renderItems.count, 30)

        var memoPins = DynamicTextureFramePinRegistry()
        var memo = RasterMaterialSnapshotMemo()
        let memoized = RasterRenderItemStore(
            items: submission.renderItems, pinningWith: &memoPins, reusingMaterialsWith: &memo)

        var perItemPins = DynamicTextureFramePinRegistry()
        var perItem: [RasterMaterialSnapshot] = []
        for item in submission.renderItems {
            perItem.append(RasterMaterialSnapshot(material: item.material, pinningWith: &perItemPins))
        }

        XCTAssertEqual(memoized.cold.count, perItem.count)
        for index in perItem.indices {
            XCTAssertEqual(
                memoized.cold[index].material,
                perItem[index],
                "item \(index) captured a different surface than a per-item capture would")
        }
        // The fixture cycles three materials, so slot reuse must actually be happening.
        XCTAssertEqual(Set(submission.renderItems.map(\.materialIdentitySlot)).count, materials.count)
    }

    /// Two different materials both carrying slot `0` (manually assembled items) must not share a
    /// snapshot — that would render one object with another's surface.
    func testManuallyAssembledItemsWithSlotZeroAreNotShared() throws {
        let scene = Scene()
        let redNode = scene.addMesh(
            name: "red", mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 0, 0)), position: .zero)
        let blueNode = scene.addMesh(
            name: "blue", mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(0, 0, 1)), position: Vector3(3, 0, 0))

        // Built by hand, so `materialIdentitySlot` stays 0 on both — the ambiguous case.
        func manualItem(_ node: Node) throws -> RenderItem {
            let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
            return RenderItem(
                node: node,
                mesh: component.mesh,
                material: component.material,
                worldMatrix: node.worldMatrix,
                normalMatrix: node.worldNormalMatrix,
                worldBounds: component.worldBounds
            )
        }
        let items = [try manualItem(redNode), try manualItem(blueNode)]
        XCTAssertTrue(items.allSatisfy { $0.materialIdentitySlot == 0 })

        var pins = DynamicTextureFramePinRegistry()
        var memo = RasterMaterialSnapshotMemo()
        let store = RasterRenderItemStore(
            items: items, pinningWith: &pins, reusingMaterialsWith: &memo)

        XCTAssertNotEqual(
            store.cold[0].material,
            store.cold[1].material,
            "slot-0 items must each capture their own material")
    }
}
