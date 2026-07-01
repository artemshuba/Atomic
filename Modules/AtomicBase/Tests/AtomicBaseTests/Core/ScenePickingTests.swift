import XCTest
@testable import AtomicBase

final class ScenePickingTests: XCTestCase {
    @MainActor
    func testScenePickerRayUsesCameraForwardAtScreenCenter() {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = cameraNode.getComponent(CameraComponent.self)!

        let ray = ScenePicker.makeRay(
            cameraNode: cameraNode,
            camera: camera,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100)
        )

        XCTAssertNotNil(ray)
        assertEqual(ray?.direction ?? .zero, Vector3(0, 0, -1), accuracy: 0.001)
    }

    @MainActor
    func testScenePickerReturnsClosestMeshHit() {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        let far = scene.addMesh(
            name: "Far Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, -1)
        )
        let near = scene.addMesh(
            name: "Near Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 1)
        )

        let result = ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100)
        )

        XCTAssertTrue(result?.node === near)
        XCTAssertFalse(result?.node === far)
    }

    @MainActor
    func testScenePickerSkipsNonSelectableMeshes() {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        let nonSelectableNear = scene.addMesh(
            name: "Debug Grid",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 1),
            isSelectable: false
        )
        let selectableFar = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, -1)
        )

        let result = ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100)
        )

        XCTAssertTrue(result?.node === selectableFar)
        XCTAssertFalse(result?.node === nonSelectableNear)
    }

    @MainActor
    func testScenePickerSkipsForegroundMeshesByDefault() {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        let foregroundNear = scene.addMesh(
            name: "Foreground",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 1),
            renderLayer: .foreground
        )
        let selectableFar = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, -1)
        )

        let result = ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100)
        )

        XCTAssertTrue(result?.node === selectableFar)
        XCTAssertFalse(result?.node === foregroundNear)
    }

    @MainActor
    func testScenePickerCanPickExplicitlySelectableForegroundMeshes() {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        let foregroundNear = scene.addMesh(
            name: "Foreground",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 1),
            isSelectable: true,
            renderLayer: .foreground
        )
        scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, -1)
        )

        let result = ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100)
        )

        XCTAssertTrue(result?.node === foregroundNear)
    }

    @MainActor
    func testScenePickerSkipsInvisibleAndNodeLockedMeshes() {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        let invisibleNear = scene.addMesh(
            name: "Hidden Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 1)
        )
        invisibleNear.isVisible = false
        let lockedMiddle = scene.addMesh(
            name: "Locked Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 0)
        )
        lockedMiddle.isSelectable = false
        let selectableFar = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, -1)
        )

        let result = ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100)
        )

        XCTAssertTrue(result?.node === selectableFar)
    }

    @MainActor
    func testObjectFocusSelectionAddsBoundsHighlightWithoutMutatingMaterialAndFocusesCamera() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: .zero
        )
        cameraNode.addComponent(cameraController)

        let originalMaterial = BasicMaterial(color: Vector3(0.2, 0.3, 0.4))
        let cube = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            material: originalMaterial,
            position: Vector3(2, 0, 0)
        )
        let selector = ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController)
        let worldBounds = cube.getComponent(MeshComponent.self)!.mesh.bounds!.transformed(by: cube.worldMatrix)

        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))

        XCTAssertTrue(selector.selectedNode === cube)
        XCTAssertNotNil(selector.selectedWorldBounds)
        assertEqual(selector.selectedFocusPoint ?? .zero, Vector3(2, 0, 0), accuracy: 0.001)
        assertEqual(cameraController.rig.target, Vector3(2, 0, 0), accuracy: 0.001)
        XCTAssertTrue((cube.getComponent(MeshComponent.self)?.material as? BasicMaterial) === originalMaterial)
        let boundsNode = try XCTUnwrap(scene.root.children.first { $0.name == "Selection Bounds" })
        XCTAssertFalse(try XCTUnwrap(boundsNode.getComponent(MeshComponent.self)).isSelectable)

        selector.clearSelection()

        XCTAssertNil(selector.selectedNode)
        XCTAssertNil(selector.selectedWorldBounds)
        XCTAssertNil(selector.selectedFocusPoint)
        XCTAssertTrue((cube.getComponent(MeshComponent.self)?.material as? BasicMaterial) === originalMaterial)
        XCTAssertFalse(scene.root.children.contains { $0.name == "Selection Bounds" })
    }

    @MainActor
    func testObjectFocusSelectionCallsSelectionChangeOnlyWhenNodeChanges() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: .zero
        )
        let cube = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(2, 0, 0)
        )
        let selector = ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController)
        let worldBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.mesh.bounds?.transformed(by: cube.worldMatrix))
        var changes: [Node?] = []
        selector.onSelectedNodeChange = { changes.append($0) }

        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))
        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))
        selector.clearSelection()

        XCTAssertEqual(changes.count, 2)
        XCTAssertTrue(changes[0] === cube)
        XCTAssertNil(changes[1])
    }

    @MainActor
    func testObjectFocusSelectionCanDisableCameraFocusForPickSelection() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: Vector3(0, 0.8, 0)
        )
        let cube = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(2, 0, 0)
        )
        let selector = ObjectFocusSelectionComponent(
            sceneRoot: scene.root,
            cameraController: cameraController,
            focusesCameraOnSelection: false
        )
        let worldBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.mesh.bounds?.transformed(by: cube.worldMatrix))

        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds), focusCamera: false)

        XCTAssertTrue(selector.selectedNode === cube)
        assertEqual(cameraController.rig.target, Vector3(0, 0.8, 0), accuracy: 0.001)
    }

    @MainActor
    func testObjectFocusSelectionMaterialHighlightModeRestoresOriginalMaterial() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: .zero
        )

        let originalMaterial = BasicMaterial(color: Vector3(0.2, 0.3, 0.4))
        let cube = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            material: originalMaterial,
            position: Vector3(2, 0, 0)
        )
        let selector = ObjectFocusSelectionComponent(
            sceneRoot: scene.root,
            cameraController: cameraController,
            materialHighlightMode: .replaceWithColor(Vector3(1, 0.8, 0.2)),
            showsBoundsHighlight: false
        )
        let worldBounds = cube.getComponent(MeshComponent.self)!.mesh.bounds!.transformed(by: cube.worldMatrix)

        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))

        XCTAssertFalse((cube.getComponent(MeshComponent.self)?.material as? BasicMaterial) === originalMaterial)

        selector.clearSelection()

        XCTAssertTrue((cube.getComponent(MeshComponent.self)?.material as? BasicMaterial) === originalMaterial)
    }

    @MainActor
    func testObjectFocusSelectionRefreshesBoundsAfterSelectedNodeTransformChanges() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: .zero
        )

        let cube = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 0)
        )
        let selector = ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController)
        let initialBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.mesh.bounds?.transformed(by: cube.worldMatrix))

        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: initialBounds))
        cube.position = Vector3(3, 0.5, -2)

        XCTAssertTrue(selector.refreshSelectionBounds())

        assertEqual(selector.selectedFocusPoint ?? .zero, Vector3(3, 0.5, -2), accuracy: 0.001)
        assertEqual(selector.selectedWorldBounds?.center ?? .zero, Vector3(3, 0.5, -2), accuracy: 0.001)
        assertEqual(cameraController.rig.target, Vector3(0, 0, 0), accuracy: 0.001)

        XCTAssertTrue(selector.refreshSelectionBounds(focusCamera: true))

        assertEqual(cameraController.rig.target, Vector3(3, 0.5, -2), accuracy: 0.001)
    }

    @MainActor
    func testObjectFocusSelectionCanSelectGroupNodeBounds() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: .zero
        )

        let group = scene.addNode(name: "Group")
        scene.addMesh(
            name: "Left Part",
            mesh: Primitives.cube(),
            position: Vector3(-1, 0, 0),
            parent: group
        )
        scene.addMesh(
            name: "Right Part",
            mesh: Primitives.cube(),
            position: Vector3(1, 0, 0),
            parent: group
        )

        let selector = ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController)
        selector.select(node: group)

        XCTAssertTrue(selector.selectedNode === group)
        assertEqual(selector.selectedWorldBounds?.min ?? .zero, Vector3(-1.5, -0.5, -0.5), accuracy: 0.001)
        assertEqual(selector.selectedWorldBounds?.max ?? .zero, Vector3(1.5, 0.5, 0.5), accuracy: 0.001)
        assertEqual(selector.selectedFocusPoint ?? .zero, Vector3(0, 0, 0), accuracy: 0.001)
        XCTAssertNotNil(scene.root.children.first { $0.name == "Selection Bounds" })
    }

    @MainActor
    func testObjectFocusSelectionReusesBoundsHighlightMeshForPositionOnlyChanges() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(
            cameraPosition: cameraNode.position,
            target: .zero
        )

        let cube = scene.addMesh(
            name: "Selectable Cube",
            mesh: Primitives.cube(),
            position: Vector3(0, 0, 0)
        )
        let selector = ObjectFocusSelectionComponent(sceneRoot: scene.root, cameraController: cameraController)
        let initialBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.mesh.bounds?.transformed(by: cube.worldMatrix))

        selector.select(ScenePickResult(node: cube, distance: 1, worldBounds: initialBounds))
        let boundsNode = try XCTUnwrap(scene.root.children.first { $0.name == "Selection Bounds" })
        let initialHighlightMeshID = try XCTUnwrap(boundsNode.getComponent(MeshComponent.self)?.mesh.id)

        cube.position = Vector3(2, 0, -1)
        XCTAssertTrue(selector.refreshSelectionBounds())

        let updatedHighlightMeshID = try XCTUnwrap(boundsNode.getComponent(MeshComponent.self)?.mesh.id)
        XCTAssertEqual(updatedHighlightMeshID, initialHighlightMeshID)
        assertEqual(boundsNode.position, Vector3(2, 0, -1), accuracy: 0.001)
    }

    private func assertEqual(
        _ actual: Vector3,
        _ expected: Vector3,
        accuracy: Float = 0.001,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, file: file, line: line)
    }
}
