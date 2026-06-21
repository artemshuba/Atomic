import Foundation
import MetalKit
import Testing
import AtomicBase
@testable import AtomicEditor

@Suite("AtomicEditor Smoke Tests")
struct AtomicEditorTests {
    @Test("Editor app test target builds")
    func editorAppTestTargetBuilds() {
        #expect(true)
    }

    @MainActor
    @Test("Editor viewport creates a project-independent camera outside scene graph")
    func editorViewportCreatesCameraOutsideSceneGraph() {
        let scene = Scene()
        let controls = EditorViewportSceneSupport.addViewportControls(to: scene)

        #expect(controls != nil)
        #expect(scene.activeCamera == nil)
        #expect(controls?.cameraNode.name == EditorViewportSceneSupport.cameraNodeName)
        #expect(controls?.cameraNode.parent == nil)
        #expect(controls?.cameraNode.getComponent(CameraComponent.self) != nil)
        #expect(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.isEmpty)
    }

    @MainActor
    @Test("Editor viewport camera does not replace scene cameras")
    func editorViewportCameraDoesNotReplaceSceneCameras() {
        let scene = Scene()
        let sceneCamera = scene.addCamera(name: "Scene Camera", position: Vector3(0, 1, 5))

        let controls = EditorViewportSceneSupport.addViewportControls(to: scene)

        #expect(scene.activeCamera === sceneCamera)
        #expect(sceneCamera.parent === scene.root)
        #expect(controls?.cameraNode !== sceneCamera)
        #expect(controls?.cameraNode.parent == nil)
    }

    @MainActor
    @Test("Editor viewport submits renderer overlay icons for non-mesh scene nodes")
    func editorViewportSubmitsRendererOverlayIconsForNonMeshSceneNodes() throws {
        let scene = Scene()
        let lightNode = scene.addLight(name: "Ambient Light", type: .ambient, position: Vector3(0, 0, 0))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.gizmos.syncGizmos()

        let icon = try #require(renderer.viewportOverlays?.icons.first)
        let lines = renderer.viewportOverlays?.lines3D ?? []

        #expect(icon.glyph == .lightbulb)
        #expect(icon.worldPosition == lightNode.worldPosition)
        #expect(icon.isHighlighted == false)
        #expect(lines.isEmpty)
        #expect(!scene.root.children.contains { $0.name == "Editor View Helpers" })
    }

    @MainActor
    @Test("Editor viewport overlay icons can pick light nodes without mesh components")
    func editorViewportOverlayIconsCanPickLightNodesWithoutMeshComponents() throws {
        let scene = Scene()
        let lightNode = scene.addLight(name: "Ambient Light", type: .ambient, position: Vector3(0, 0, 0))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        let projected = try #require(EditorViewportGizmoComponent.project(
            worldPosition: lightNode.worldPosition,
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))

        let pickedNode = controls.gizmos.pickNode(
            at: PointerClick(position: projected, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        )

        #expect(pickedNode === lightNode)
    }

    @MainActor
    @Test("Editor viewport submits line overlays for camera and light visual aids")
    func editorViewportSubmitsLineOverlaysForCameraAndLightVisualAids() throws {
        let scene = Scene()
        _ = scene.addCamera(name: "Scene Camera", position: Vector3(0, 1, 3))
        _ = scene.addLight(name: "Directional Light", type: .directional, position: Vector3(0, 2, 0))
        _ = scene.addLight(name: "Point Light", type: .point, range: 2, position: Vector3(1, 1, 0))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.gizmos.syncGizmos()

        let overlays = try #require(renderer.viewportOverlays)
        #expect(overlays.icons.count == 3)
        #expect(overlays.lines3D.count > 0)
        #expect(!scene.root.children.contains { $0.name == "Editor View Helpers" })
    }

    @MainActor
    @Test("Editor viewport submits translation gizmo axes for selected nodes")
    func editorViewportSubmitsTranslationGizmoAxesForSelectedNodes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.selection.select(node: cube, focusCamera: false)
        controls.gizmos.syncGizmos()

        let overlays = try #require(renderer.viewportOverlays)
        #expect(overlays.lines3D.isEmpty)
        #expect(overlays.projectedLines.count == 3)
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.x.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels > 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.y.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels > 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.z.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels > 0 })
        #expect(renderer.objectOutlines?.targetIDs == Set([RendererObjectID(node: cube)]))
        #expect(renderer.objectOutlines?.occlusionMode == .visibleThroughScene)
        #expect(renderer.objectOutlines?.edgeStyle?.isEnabled == true)
        #expect(!scene.root.children.contains { $0.name == "Selection Bounds" })
    }

    @MainActor
    @Test("Editor viewport gizmo skips unchanged overlay rebuilds")
    func editorViewportGizmoSkipsUnchangedOverlayRebuilds() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.selection.select(node: cube, focusCamera: false)
        controls.gizmos.syncGizmos()
        let firstOverlaySetCount = renderer.viewportOverlaySetCount
        let firstOutlineSetCount = renderer.objectOutlineSetCount

        controls.gizmos.syncGizmos()

        #expect(renderer.viewportOverlaySetCount == firstOverlaySetCount)
        #expect(renderer.objectOutlineSetCount == firstOutlineSetCount)

        cube.position = Vector3(1, 0, 0)
        controls.selection.refreshSelectionBounds(focusCamera: false)
        controls.gizmos.invalidateGizmos()
        controls.gizmos.syncGizmos()

        #expect(renderer.viewportOverlaySetCount == firstOverlaySetCount + 1)
        #expect(renderer.objectOutlineSetCount == firstOutlineSetCount + 1)

        let light = scene.addLight(name: "Point Light", type: .point, range: 2, position: Vector3(0, 2, 0))
        controls.gizmos.invalidateGizmos(sceneStructureChanged: true)
        controls.gizmos.syncGizmos()
        let afterLightAddCount = renderer.viewportOverlaySetCount

        controls.gizmos.syncGizmos()

        #expect(renderer.viewportOverlaySetCount == afterLightAddCount)

        light.getComponent(LightComponent.self)?.range = 4
        controls.gizmos.invalidateGizmos()
        controls.gizmos.syncGizmos()

        #expect(renderer.viewportOverlaySetCount == afterLightAddCount + 1)
    }

    @MainActor
    @Test("Editor viewport submits rotation gizmo rings for selected nodes")
    func editorViewportSubmitsRotationGizmoRingsForSelectedNodes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.gizmos.transformMode = .rotate
        controls.selection.select(node: cube, focusCamera: false)
        controls.gizmos.syncGizmos()

        let overlays = try #require(renderer.viewportOverlays)
        #expect(overlays.lines3D.isEmpty)
        #expect(overlays.projectedLines.count > 120)
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.x.color && $0.thicknessInPixels >= 3 && $0.arrowHeadLengthInPixels == 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.y.color && $0.thicknessInPixels >= 3 && $0.arrowHeadLengthInPixels == 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.z.color && $0.thicknessInPixels >= 3 && $0.arrowHeadLengthInPixels == 0 })
    }

    @MainActor
    @Test("Editor viewport submits scale gizmo handles for selected nodes")
    func editorViewportSubmitsScaleGizmoHandlesForSelectedNodes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.gizmos.transformMode = .scale
        controls.selection.select(node: cube, focusCamera: false)
        controls.gizmos.syncGizmos()

        let overlays = try #require(renderer.viewportOverlays)
        #expect(overlays.lines3D.isEmpty)
        #expect(overlays.projectedLines.count == 15)
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.x.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels == 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.y.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels == 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.z.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels == 0 })
    }

    @MainActor
    @Test("Editor translation gizmo picks and drags selected node along world axis")
    func editorTranslationGizmoPicksAndDragsSelectedNodeAlongWorldAxis() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.selection.select(node: cube, focusCamera: false)
        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + EditorTranslationAxis.x.direction * 0.6,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let end = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + EditorTranslationAxis.x.direction * 1.0,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))

        #expect(controls.gizmos.pickTranslationAxis(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ) == .x)
        #expect(controls.gizmos.beginTranslationDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateTranslationDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed),
            cameraNode: controls.cameraNode
        ))
        let change = try #require(controls.gizmos.endTranslationDrag())

        #expect(change.node === cube)
        #expect(change.before.position == .zero)
        #expect(change.after.position == cube.position)
        #expect(cube.position.x > 0.2)
        #expect(abs(cube.position.y) < 0.001)
        #expect(abs(cube.position.z) < 0.001)
    }

    @MainActor
    @Test("Editor translation gizmo can drag along selected node local axes")
    func editorTranslationGizmoCanDragAlongSelectedNodeLocalAxes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        cube.rotation = Vector3(0, Float.pi * 0.5, 0)
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.coordinateSpace = .local
        controls.selection.select(node: cube, focusCamera: false)

        let localX = cube.worldDirection(local: EditorTranslationAxis.x.direction)
        controls.gizmos.syncGizmos()
        let overlays = try #require(renderer.viewportOverlays)
        let xLine = try #require(overlays.projectedLines.first { $0.color == EditorTranslationAxis.x.color })
        #expect(Vector3.dot((xLine.end - xLine.start).normalized(), localX) > 0.999)

        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + localX * 0.6,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let end = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + localX * 1.0,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))

        #expect(controls.gizmos.pickTranslationAxis(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ) == .x)
        #expect(controls.gizmos.beginTranslationDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateTranslationDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed),
            cameraNode: controls.cameraNode
        ))
        let change = try #require(controls.gizmos.endTranslationDrag())

        let moved = change.after.position - change.before.position
        #expect(Vector3.dot(moved, localX) > 0.2)
        #expect(abs(Vector3.dot(moved, EditorTranslationAxis.x.direction)) < 0.05)
    }

    @MainActor
    @Test("Editor rotation gizmo can drag selected node around a rotation ring")
    func editorRotationGizmoCanDragSelectedNodeAroundRotationRing() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .rotate
        controls.selection.select(node: cube, focusCamera: false)

        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let center = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0, 0.74, 0.74),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let startVector = start - center
        let turn: Float = 0.3
        let end = center + Vector2(
            startVector.x * cos(turn) - startVector.y * sin(turn),
            startVector.x * sin(turn) + startVector.y * cos(turn)
        )

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed)
        ))
        let change = try #require(controls.gizmos.endRotationDrag())

        let rotationMagnitude = abs(cube.rotation.x) + abs(cube.rotation.y) + abs(cube.rotation.z)
        #expect(change.node === cube)
        #expect(change.before.rotation == .zero)
        #expect(change.after.rotation == cube.rotation)
        #expect(rotationMagnitude > 0.1)
    }

    @MainActor
    @Test("Editor rotation gizmo direction follows the viewing side of the ring")
    func editorRotationGizmoDirectionFollowsViewingSide() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .rotate
        controls.selection.select(node: cube, focusCamera: false)

        func dragZRingClockwise() throws -> Vector3 {
            cube.rotation = .zero
            let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
            let viewProjection = camera.projectionMatrix * camera.viewMatrix
            let center = try #require(EditorViewportGizmoComponent.project(
                worldPosition: cube.worldPosition,
                viewProjectionMatrix: viewProjection,
                viewportSize: viewportSize
            ))
            // World point on the Z ring (radius 1.05) at 45 degrees.
            let start = try #require(EditorViewportGizmoComponent.project(
                worldPosition: cube.worldPosition + Vector3(0.74, 0.74, 0),
                viewProjectionMatrix: viewProjection,
                viewportSize: viewportSize
            ))
            let startVector = start - center
            // Positive screen-space turn with y-down coordinates is visually clockwise.
            let turn: Float = 0.3
            let end = center + Vector2(
                startVector.x * cos(turn) - startVector.y * sin(turn),
                startVector.x * sin(turn) + startVector.y * cos(turn)
            )

            #expect(controls.gizmos.beginRotationDrag(
                at: PointerClick(position: start, viewportSize: viewportSize),
                cameraNode: controls.cameraNode
            ))
            #expect(controls.gizmos.updateRotationDrag(
                with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed)
            ))
            _ = controls.gizmos.endRotationDrag()
            return cube.rotation
        }

        // Front side: camera on +Z looking down -Z, the Z ring axis points at the
        // viewer, so a clockwise drag is a negative rotation by the right-hand rule.
        controls.cameraNode.position = Vector3(0, 0, 5)
        controls.cameraNode.rotation = .zero
        let frontRotation = try dragZRingClockwise()
        #expect(frontRotation.z < -0.1)
        #expect(abs(frontRotation.x) < 0.01)
        #expect(abs(frontRotation.y) < 0.01)

        // Back side: the same visual clockwise drag must rotate the opposite way.
        controls.cameraNode.position = Vector3(0, 0, -5)
        controls.cameraNode.rotation = Vector3(0, .pi, 0)
        let backRotation = try dragZRingClockwise()
        #expect(backRotation.z > 0.1)
        #expect(abs(backRotation.x) < 0.01)
        #expect(abs(backRotation.y) < 0.01)
    }

    @MainActor
    @Test("Editor scale gizmo can drag selected node along an axis")
    func editorScaleGizmoCanDragSelectedNodeAlongAxis() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .scale
        controls.selection.select(node: cube, focusCamera: false)

        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + EditorTranslationAxis.x.direction * 0.6,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let end = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + EditorTranslationAxis.x.direction * 1.0,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))

        #expect(controls.gizmos.beginScaleDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateScaleDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed),
            cameraNode: controls.cameraNode
        ))
        let change = try #require(controls.gizmos.endScaleDrag())

        #expect(change.node === cube)
        #expect(change.before.scale == Vector3(1, 1, 1))
        #expect(change.after.scale == cube.scale)
        #expect(cube.scale.x > 1.1)
        #expect(abs(cube.scale.y - 1) < 0.001)
        #expect(abs(cube.scale.z - 1) < 0.001)
    }

    @MainActor
    @Test("Editor app state tracks dirty state around active project saves")
    func editorAppStateTracksDirtyStateAroundActiveProjectSaves() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let savedAt = Date(timeIntervalSince1970: 1_800_000_200)
        let appState = try makeIsolatedAppState()
        appState.projectStore.now = { savedAt }
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Dirty State", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Dirty State", at: packageURL)

        appState.setActiveProject(project, packageURL: packageURL)
        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "Dirty State")

        appState.markProjectDirty()
        #expect(appState.isProjectDirty == true)
        #expect(appState.workspaceWindowTitle == "Dirty State *")

        let sceneData = Data("""
        {
          "version": 1,
          "nodes": []
        }
        """.utf8)
        try appState.saveActiveProject(mainSceneData: sceneData)

        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "Dirty State")
        #expect(appState.projectSession?.project.metadata.updatedAt == savedAt)
        #expect(try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.ascene")) == sceneData)
    }

    @MainActor
    @Test("Editor app state saves dirty project before closing it")
    func editorAppStateSavesDirtyProjectBeforeClosingIt() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let savedAt = Date(timeIntervalSince1970: 1_800_000_300)
        let appState = try makeIsolatedAppState()
        appState.projectStore.now = { savedAt }
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Close Dirty", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Close Dirty", at: packageURL)
        let sceneData = Data("""
        {
          "version": 1,
          "nodes": []
        }
        """.utf8)

        appState.setActiveProject(project, packageURL: packageURL)
        appState.workspaceCommandCenter.register({ _ in }, mainSceneDataProvider: {
            sceneData
        })
        appState.markProjectDirty()

        try appState.closeActiveProjectSavingIfNeeded()

        #expect(appState.projectSession == nil)
        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "AtomicEditor")

        let loadedProject = try appState.projectStore.loadProject(at: packageURL)
        #expect(loadedProject.metadata.updatedAt == savedAt)
    }

    @MainActor
    @Test("Editor app state Save As switches the active project package")
    func editorAppStateSaveAsSwitchesTheActiveProjectPackage() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let savedAt = Date(timeIntervalSince1970: 1_800_000_350)
        let appState = try makeIsolatedAppState()
        appState.projectStore.now = { savedAt }
        let sourceURL = try appState.projectStore.packageURL(forProjectNamed: "Original", in: tempDirectory.url)
        let destinationURL = try appState.projectStore.packageURL(forProjectNamed: "Copy", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Original", at: sourceURL)
        let sceneData = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Saved As Scene" }
          ]
        }
        """.utf8)

        appState.setActiveProject(project, packageURL: sourceURL)
        appState.workspaceCommandCenter.register({ _ in }, mainSceneDataProvider: {
            sceneData
        })
        appState.markProjectDirty()

        try appState.saveActiveProjectAs(to: destinationURL)

        #expect(appState.projectSession?.packageURL == destinationURL)
        #expect(appState.projectSession?.displayName == "Copy")
        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "Copy")
        #expect(appState.projectRestoreStore.load()?.url == destinationURL)
        #expect(try Data(contentsOf: destinationURL.appendingPathComponent("Scenes/Main.ascene")) == sceneData)
        #expect(try Data(contentsOf: sourceURL.appendingPathComponent("Scenes/Main.ascene")) != sceneData)
    }

    @MainActor
    @Test("Editor app state fails save without active scene data provider")
    func editorAppStateFailsSaveWithoutActiveSceneDataProvider() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let appState = try makeIsolatedAppState()
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Missing Provider", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Missing Provider", at: packageURL)

        appState.setActiveProject(project, packageURL: packageURL)
        appState.markProjectDirty()

        #expect(throws: AtomicEditorAppStateError.missingMainSceneDataProvider) {
            try appState.saveActiveProject()
        }
        #expect(appState.isProjectDirty)
    }

    @MainActor
    @Test("Editor app state records project restore marker while a project is active")
    func editorAppStateRecordsProjectRestoreMarkerWhileProjectIsActive() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let appState = try makeIsolatedAppState()
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Restore Active", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Restore Active", at: packageURL)
        let bookmarkData = Data([9, 8, 7])

        appState.setActiveProject(project, packageURL: packageURL, bookmarkData: bookmarkData)

        let restoreEntry = appState.projectRestoreStore.load()
        #expect(restoreEntry?.name == "Restore Active")
        #expect(restoreEntry?.url == packageURL)
        #expect(restoreEntry?.bookmarkData == bookmarkData)
    }

    @MainActor
    @Test("Editor app state clears project restore marker on explicit close")
    func editorAppStateClearsProjectRestoreMarkerOnExplicitClose() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let appState = try makeIsolatedAppState()
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "No Restore After Close", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "No Restore After Close", at: packageURL)

        appState.setActiveProject(project, packageURL: packageURL, bookmarkData: Data([1]))
        appState.closeActiveProject()

        #expect(appState.projectRestoreStore.load() == nil)
    }
}

@MainActor
private final class CapturingEditorRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    var viewportOverlaySetCount = 0
    var objectOutlineSetCount = 0
    var viewportOverlays: RendererViewportOverlaySettings? {
        didSet { viewportOverlaySetCount += 1 }
    }
    var objectOutlines: RendererObjectOutlineSettings? {
        didSet { objectOutlineSetCount += 1 }
    }

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func render(scene: Scene) {}
}

private struct TemporaryEditorDirectory {
    let url: URL

    init() throws {
        url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEditorTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
}

@MainActor
private func makeIsolatedAppState() throws -> AtomicEditorAppState {
    let defaults = try makeIsolatedDefaults()
    return AtomicEditorAppState(
        recentProjectStore: RecentProjectStore(userDefaults: defaults),
        projectRestoreStore: ProjectRestoreStore(userDefaults: defaults)
    )
}

private func makeIsolatedDefaults() throws -> UserDefaults {
    let suiteName = "AtomicEditorTests.\(UUID().uuidString)"
    let defaults = try #require(UserDefaults(suiteName: suiteName))
    defaults.removePersistentDomain(forName: suiteName)
    return defaults
}
