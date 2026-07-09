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
        let boundsMesh = try XCTUnwrap(boundsNode.getComponent(MeshComponent.self))
        XCTAssertFalse(boundsMesh.isSelectable)
        XCTAssertFalse(boundsMesh.castsShadows)
        XCTAssertFalse(boundsMesh.contributesToPathTracing)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertFalse(submission.sceneItems.contains { $0.node === boundsNode })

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
    func testObjectFocusSelectionCallsSelectionPickForRepeatedClick() throws {
        let (scene, selector, _) = makeSelectorWithCameraController()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: Vector3(3, 0, 0))
        let worldBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.worldBounds)
        var pickedNodes: [Node?] = []

        selector.viewportPickOverrideHandler = { _, _ in
            .hit(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))
        }
        selector.onSelectionPick = { node, _ in
            pickedNodes.append(node)
        }

        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100))
        selector.update(deltaTime: 0)
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100))
        selector.update(deltaTime: 0)

        XCTAssertEqual(pickedNodes.count, 2)
        XCTAssertTrue(pickedNodes[0] === cube)
        XCTAssertTrue(pickedNodes[1] === cube)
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
        let boundsMesh = try XCTUnwrap(boundsNode.getComponent(MeshComponent.self))
        boundsMesh.isSelectable = true
        boundsMesh.castsShadows = true
        boundsMesh.contributesToPathTracing = true

        cube.position = Vector3(2, 0, -1)
        XCTAssertTrue(selector.refreshSelectionBounds())

        let updatedHighlightMeshID = try XCTUnwrap(boundsNode.getComponent(MeshComponent.self)?.mesh.id)
        XCTAssertEqual(updatedHighlightMeshID, initialHighlightMeshID)
        assertEqual(boundsNode.position, Vector3(2, 0, -1), accuracy: 0.001)
        XCTAssertFalse(boundsMesh.isSelectable)
        XCTAssertFalse(boundsMesh.castsShadows)
        XCTAssertFalse(boundsMesh.contributesToPathTracing)
    }

    // MARK: - Precise (triangle) picking

    /// The core case: a ray through a mesh's AABB that misses every triangle hits in `.bounds`
    /// mode but not in `.triangles` mode. The mesh is a right triangle filling the lower-left half of
    /// its `[-1,1]²` XY bounds; the ray is aimed at the empty upper-right corner.
    @MainActor
    func testPreciseModeRejectsAABBHitThatMissesTriangles() {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "Diagonal", mesh: lowerLeftTriangleMesh(), position: .zero)

        // Screen point mapping to a world ray near (+0.5, +0.5, 0): inside the mesh's [-1,1] AABB,
        // outside the lower-left triangle (which covers x + y <= 0). Camera FOV 65° at z=5 makes the
        // visible half-extent at z=0 ≈ 3.19, so ndc 0.16 → world ≈ 0.51.
        let cornerScreenPoint = Vector2(58, 42)
        let size = Vector2(100, 100)

        let boundsHit = ScenePicker.pick(in: scene, screenPoint: cornerScreenPoint, viewportSize: size, precision: .bounds)
        let triangleHit = ScenePicker.pick(in: scene, screenPoint: cornerScreenPoint, viewportSize: size, precision: .triangles)

        XCTAssertNotNil(boundsHit, "AABB pick should hit the mesh bounding box")
        XCTAssertNil(triangleHit, "Precise pick should miss when the ray misses all triangles")
    }

    /// A ray through the covered half of the same mesh hits in `.triangles` mode, and reports the
    /// nearest-triangle distance plus hit metadata.
    @MainActor
    func testPreciseModeHitsCoveredTriangleWithMetadata() throws {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let node = scene.addMesh(name: "Diagonal", mesh: lowerLeftTriangleMesh(), position: .zero)

        // Screen center → ray straight down -Z through world origin (inside the triangle).
        let result = try XCTUnwrap(ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100),
            precision: .triangles
        ))

        XCTAssertTrue(result.node === node)
        // Camera at z = 5, triangle at z = 0 → distance 5 (triangle distance, not AABB entry).
        XCTAssertEqual(result.distance, 5, accuracy: 0.01)
        assertEqual(try XCTUnwrap(result.worldHitPoint), Vector3(0, 0, 0), accuracy: 0.01)
        assertEqual(try XCTUnwrap(result.localHitPoint), Vector3(0, 0, 0), accuracy: 0.01)
        // Facing the camera (+Z, toward the ray which travels -Z).
        assertEqual(try XCTUnwrap(result.hitNormal), Vector3(0, 0, 1), accuracy: 0.01)
        XCTAssertNotNil(result.triangleIndex)
        XCTAssertNotNil(result.barycentric)
    }

    /// Bounds mode leaves all precise-hit fields nil (additive fields do not leak into the default
    /// path).
    @MainActor
    func testBoundsModeLeavesPreciseFieldsNil() throws {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: .zero)

        let result = try XCTUnwrap(ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100),
            precision: .bounds
        ))

        XCTAssertNil(result.worldHitPoint)
        XCTAssertNil(result.localHitPoint)
        XCTAssertNil(result.triangleIndex)
        XCTAssertNil(result.barycentric)
        XCTAssertNil(result.hitNormal)
        XCTAssertEqual(result.focusPoint.z, result.worldBounds.center.z, accuracy: 0.001)
    }

    /// Precise picking honors node rotation, non-uniform scale, and parent transforms: it returns the
    /// right node and a correct world-space nearest-triangle distance.
    @MainActor
    func testPreciseModeHonorsTransformedAndScaledMesh() throws {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)

        // Parent translates +2 in Z; child is rotated 45° about Y and scaled non-uniformly. A front-
        // facing quad still contains its own local origin, so a center ray hits the quad's world
        // position at z = 2.
        let parent = scene.addNode(name: "Parent", position: Vector3(0, 0, 2))
        let quad = scene.addMesh(
            name: "Rotated Quad",
            mesh: unitQuadMesh(),
            position: .zero,
            rotation: Vector3(0, .pi / 4, 0),
            scale: Vector3(2, 3, 1),
            parent: parent
        )

        let result = try XCTUnwrap(ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(50, 50),
            viewportSize: Vector2(100, 100),
            precision: .triangles
        ))

        XCTAssertTrue(result.node === quad)
        // Quad center is at world z = 2, camera at z = 10 → world distance 8.
        XCTAssertEqual(result.distance, 8, accuracy: 0.05)
        assertEqual(try XCTUnwrap(result.worldHitPoint), Vector3(0, 0, 2), accuracy: 0.05)
    }

    /// Indexed and non-indexed builds of the same quad geometry both pick correctly.
    @MainActor
    func testPreciseModeSupportsIndexedAndNonIndexedMeshes() throws {
        for mesh in [indexedQuadMesh(), nonIndexedQuadMesh()] {
            let scene = Scene()
            scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
            let node = scene.addMesh(name: "Quad", mesh: mesh, position: .zero)

            let result = try XCTUnwrap(ScenePicker.pick(
                in: scene,
                screenPoint: Vector2(50, 50),
                viewportSize: Vector2(100, 100),
                precision: .triangles
            ))

            XCTAssertTrue(result.node === node)
            XCTAssertEqual(result.distance, 5, accuracy: 0.01)
        }
    }

    /// With two overlapping AABBs, precise mode picks the mesh whose triangles are actually hit — even
    /// when the other mesh's AABB is nearer. The near mesh is a diagonal triangle whose covered half
    /// the ray misses; the far mesh is a solid quad the ray hits.
    @MainActor
    func testPreciseModePicksActuallyHitTriangleAcrossOverlappingBounds() throws {
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)

        // Near diagonal triangle covers the lower-left half; the ray aims at the upper-right corner.
        scene.addMesh(name: "Near Diagonal", mesh: upperRightGapTriangleMesh(), position: Vector3(0, 0, 1))
        let farQuad = scene.addMesh(name: "Far Quad", mesh: unitQuadMesh(), position: Vector3(0, 0, -1))

        // Screen point → ray through world (~+0.5, +0.5): inside both [-1,1] AABBs, but it misses the
        // near lower-left triangle and hits the solid far quad.
        let result = try XCTUnwrap(ScenePicker.pick(
            in: scene,
            screenPoint: Vector2(58, 42),
            viewportSize: Vector2(100, 100),
            precision: .triangles
        ))

        XCTAssertTrue(result.node === farQuad)
    }

    // MARK: - Tri-state pick override

    @MainActor
    func testViewportPickOverrideHitSelectsWithoutDefaultPicker() throws {
        let (scene, selector) = makeSelector()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: Vector3(3, 0, 0))
        let worldBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.worldBounds)

        selector.viewportPickOverrideHandler = { _, _ in
            .hit(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))
        }
        // A click somewhere that the default picker would resolve to nothing.
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(0, 0), viewportSize: Vector2(100, 100))
        selector.update(deltaTime: 0)

        XCTAssertTrue(selector.selectedNode === cube)
    }

    @MainActor
    func testViewportPickOverrideMissClearsWithoutDefaultFallback() throws {
        let (scene, selector) = makeSelector()
        // A cube dead-center that the default picker WOULD select.
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: .zero)
        selector.select(node: scene.addMesh(name: "Preselected", mesh: Primitives.cube(), position: Vector3(3, 0, 0)))
        XCTAssertNotNil(selector.selectedNode)

        selector.viewportPickOverrideHandler = { _, _ in .miss }
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100))
        selector.update(deltaTime: 0)

        XCTAssertNil(selector.selectedNode, ".miss must clear selection with no default fallback")
    }

    @MainActor
    func testViewportPickOverrideUseDefaultFallsBackToDefaultPicker() throws {
        let (scene, selector) = makeSelector()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: .zero)

        selector.viewportPickOverrideHandler = { _, _ in .useDefault }
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100))
        selector.update(deltaTime: 0)

        XCTAssertTrue(selector.selectedNode === cube, ".useDefault must run the default ScenePicker")
    }

    @MainActor
    func testViewportPickOverrideHandlerWinsOverLegacyHandler() throws {
        let (scene, selector) = makeSelector()
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: .zero)
        let overrideCube = scene.addMesh(name: "Override", mesh: Primitives.cube(), position: Vector3(3, 0, 0))
        let worldBounds = try XCTUnwrap(overrideCube.getComponent(MeshComponent.self)?.worldBounds)
        var legacyCalled = false

        selector.viewportPickHandler = { _, _ in
            legacyCalled = true
            return nil
        }
        selector.viewportPickOverrideHandler = { _, _ in
            .hit(ScenePickResult(node: overrideCube, distance: 1, worldBounds: worldBounds))
        }
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100))
        selector.update(deltaTime: 0)

        XCTAssertTrue(selector.selectedNode === overrideCube)
        XCTAssertFalse(legacyCalled, "override handler's .hit must short-circuit the legacy handler")
    }

    @MainActor
    func testSingleClickPickSelectsWithoutFocusingCameraWhenSelectionFocusDisabled() throws {
        let (scene, selector, cameraController) = makeSelectorWithCameraController()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: Vector3(3, 0, 0))
        let worldBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.worldBounds)

        selector.viewportPickOverrideHandler = { _, _ in
            .hit(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))
        }
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100), clickCount: 1)
        selector.update(deltaTime: 0)

        XCTAssertTrue(selector.selectedNode === cube)
        assertEqual(cameraController.rig.target, .zero, accuracy: 0.001)
    }

    @MainActor
    func testDoubleClickPickFocusesCameraWhenSelectionFocusDisabled() throws {
        let (scene, selector, cameraController) = makeSelectorWithCameraController()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(), position: Vector3(3, 0, 0))
        let worldBounds = try XCTUnwrap(cube.getComponent(MeshComponent.self)?.worldBounds)

        selector.viewportPickOverrideHandler = { _, _ in
            .hit(ScenePickResult(node: cube, distance: 1, worldBounds: worldBounds))
        }
        Input.shared.resetTransientState()
        Input.shared.addPrimaryClick(position: Vector2(50, 50), viewportSize: Vector2(100, 100), clickCount: 2)
        selector.update(deltaTime: 0)

        XCTAssertTrue(selector.selectedNode === cube)
        assertEqual(cameraController.rig.target, worldBounds.center, accuracy: 0.001)
    }

    // MARK: - Test fixtures

    @MainActor
    private func makeSelector() -> (Scene, ObjectFocusSelectionComponent) {
        let (scene, selector, _) = makeSelectorWithCameraController()
        return (scene, selector)
    }

    @MainActor
    private func makeSelectorWithCameraController() -> (
        Scene,
        ObjectFocusSelectionComponent,
        OrbitCameraControllerComponent
    ) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let cameraController = OrbitCameraControllerComponent(cameraPosition: cameraNode.position, target: .zero)
        let selector = ObjectFocusSelectionComponent(
            sceneRoot: scene.root,
            cameraController: cameraController,
            showsBoundsHighlight: false,
            focusesCameraOnSelection: false
        )
        cameraNode.addComponent(selector)
        return (scene, selector, cameraController)
    }

    /// Right triangle filling the lower-left half of the `[-1,1]²` XY plane at `z = 0` (the region
    /// `x + y <= 0`), so its AABB is the full square but the upper-right corner is empty.
    private func lowerLeftTriangleMesh() -> Mesh {
        Mesh(vertices: [
            vertex(-1, -1, 0),
            vertex(1, -1, 0),
            vertex(-1, 1, 0)
        ])
    }

    /// A right triangle covering the lower-left half, leaving the upper-right corner uncovered.
    private func upperRightGapTriangleMesh() -> Mesh {
        lowerLeftTriangleMesh()
    }

    /// A solid unit quad in the `z = 0` plane spanning `[-1,1]²`, non-indexed (two triangles).
    private func unitQuadMesh() -> Mesh {
        nonIndexedQuadMesh()
    }

    private func nonIndexedQuadMesh() -> Mesh {
        Mesh(vertices: [
            vertex(-1, -1, 0), vertex(1, -1, 0), vertex(1, 1, 0),
            vertex(-1, -1, 0), vertex(1, 1, 0), vertex(-1, 1, 0)
        ])
    }

    private func indexedQuadMesh() -> Mesh {
        Mesh(
            vertices: [
                vertex(-1, -1, 0), vertex(1, -1, 0), vertex(1, 1, 0), vertex(-1, 1, 0)
            ],
            indices: [0, 1, 2, 0, 2, 3]
        )
    }

    private func vertex(_ x: Float, _ y: Float, _ z: Float) -> Vertex {
        Vertex(position: Vector3(x, y, z), color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1))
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
