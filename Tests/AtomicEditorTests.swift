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
        #expect(overlays.projectedQuads.count == 3)
        #expect(overlays.projectedQuads.allSatisfy { $0.alpha > 0 && $0.alpha < 0.3 })
        #expect(overlays.projectedLines.count == 15)
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.x.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels > 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.y.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels > 0 })
        #expect(overlays.projectedLines.contains { $0.color == EditorTranslationAxis.z.color && $0.thicknessInPixels >= 4 && $0.arrowHeadLengthInPixels > 0 })
        #expect(overlays.projectedLines.filter { $0.arrowHeadLengthInPixels == 0 && $0.thicknessInPixels == 2 }.count == 12)
        #expect(renderer.objectOutlines?.targetIDs == Set([RendererObjectID(node: cube)]))
        #expect(renderer.objectOutlines?.occlusionMode == .visibleThroughScene)
        #expect(renderer.objectOutlines?.color == Vector3(1.0, 0.56, 0.16))
        #expect(renderer.objectOutlines?.thicknessInPixels == 3)
        #expect(renderer.objectOutlines?.edgeStyle?.isEnabled == true)
        #expect(renderer.objectOutlines?.edgeStyle?.color == Vector3(1.0, 0.78, 0.35))
        #expect(renderer.objectOutlines?.edgeStyle?.alpha == 0.55)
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
    @Test("Editor transform gizmo keeps screen size while camera zooms")
    func editorTransformGizmoKeepsScreenSizeWhileCameraZooms() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.updateViewportSize(viewportSize)
        controls.selection.select(node: cube, focusCamera: false)

        func xAxisScreenLength() throws -> Float {
            let overlays = try #require(renderer.viewportOverlays)
            let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
            let xAxisLine = try #require(overlays.projectedLines.first {
                $0.color == EditorTranslationAxis.x.color && $0.arrowHeadLengthInPixels > 0
            })
            let start = try #require(EditorViewportGizmoComponent.project(
                worldPosition: xAxisLine.start,
                viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
                viewportSize: viewportSize
            ))
            let end = try #require(EditorViewportGizmoComponent.project(
                worldPosition: xAxisLine.end,
                viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
                viewportSize: viewportSize
            ))
            return (end - start).length()
        }

        controls.gizmos.syncGizmos()
        let farLength = try xAxisScreenLength()
        let overlaySetCount = renderer.viewportOverlaySetCount

        controls.cameraNode.position = Vector3(2.05, 1.6, 2.55)
        controls.cameraNode.lookAt(target: Vector3(0, 0.8, 0))
        controls.gizmos.update(deltaTime: 0)

        let nearLength = try xAxisScreenLength()
        #expect(renderer.viewportOverlaySetCount == overlaySetCount + 1)
        #expect(farLength > 80)
        #expect(abs(farLength - nearLength) < 4)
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
        let farEnd = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + EditorTranslationAxis.x.direction * 1.6,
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
        let dragPresentation = try #require(controls.gizmos.activeDragOverlayPresentation)
        #expect(dragPresentation.text.contains("X"))
        #expect(dragPresentation.text.contains("Y"))
        #expect(dragPresentation.text.contains("Z"))
        #expect(dragPresentation.text.contains("+"))
        #expect(dragPresentation.entries.count == 3)
        #expect(dragPresentation.entries.first { $0.axisLabel == "X" }?.isMuted == false)
        #expect(dragPresentation.entries.first { $0.axisLabel == "Y" }?.isMuted == true)
        #expect(dragPresentation.entries.first { $0.axisLabel == "Z" }?.isMuted == true)
        #expect(dragPresentation.entries.first { $0.axisLabel == "Y" }?.value == "0.00")
        #expect(dragPresentation.entries.first { $0.axisLabel == "Z" }?.value == "0.00")
        let dragOverlays = try #require(renderer.viewportOverlays)
        #expect(dragOverlays.projectedLines.contains {
            $0.thicknessInPixels == 6 && $0.alpha == 0.9 && $0.arrowHeadLengthInPixels == 0
        })
        let guideLineCount = dragOverlays.projectedLines.filter {
            $0.thicknessInPixels == 6 && $0.alpha == 0.9 && $0.arrowHeadLengthInPixels == 0
        }.count
        #expect(controls.gizmos.updateTranslationDrag(
            with: PointerDrag(position: farEnd, viewportSize: viewportSize, delta: farEnd - start, phase: .changed),
            cameraNode: controls.cameraNode
        ))
        let farDragOverlays = try #require(renderer.viewportOverlays)
        let farGuideLineCount = farDragOverlays.projectedLines.filter {
            $0.thicknessInPixels == 6 && $0.alpha == 0.9 && $0.arrowHeadLengthInPixels == 0
        }.count
        #expect(farGuideLineCount > guideLineCount)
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
    @Test("Editor translation gizmo can drag selected node along an axis plane")
    func editorTranslationGizmoCanDragSelectedNodeAlongAxisPlane() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.selection.select(node: cube, focusCamera: false)

        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0.42, 0.42, 0),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let end = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0.76, 0.68, 0),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))

        #expect(controls.gizmos.pickTranslationAxes(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ) == EditorTransformAxisSet.x.union(.y))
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
        #expect(cube.position.x > 0.2)
        #expect(cube.position.y > 0.2)
        #expect(abs(cube.position.z) < 0.001)
    }

    @MainActor
    @Test("Editor translation gizmo center does not pick all axes")
    func editorTranslationGizmoCenterDoesNotPickAllAxes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.selection.select(node: cube, focusCamera: false)

        let center = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition,
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))

        #expect(controls.gizmos.pickTranslationAxes(
            at: PointerClick(position: center, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ) != EditorTransformAxisSet.all)
        #expect(cube.position == .zero)
    }

    @MainActor
    @Test("Editor transform gizmo hover highlights axis planes")
    func editorTransformGizmoHoverHighlightsAxisPlanes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.selection.select(node: cube, focusCamera: false)

        let hoverPosition = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0.42, 0.42, 0),
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))

        #expect(controls.gizmos.updateHover(
            at: PointerHover(position: hoverPosition, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        let overlays = try #require(renderer.viewportOverlays)
        #expect(overlays.projectedLines.filter { $0.color == Vector3(1, 1, 1) }.count == 6)
        #expect(overlays.projectedQuads.filter { $0.alpha > 0.3 }.count == 1)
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
        let dragPresentation = try #require(controls.gizmos.activeDragOverlayPresentation)
        #expect(dragPresentation.text.contains("°"))
        let dragOverlays = try #require(renderer.viewportOverlays)
        #expect(dragOverlays.projectedLines.contains {
            $0.thicknessInPixels == 6 && $0.alpha == 0.9
        })
        let change = try #require(controls.gizmos.endRotationDrag())

        let rotationMagnitude = abs(cube.rotation.x) + abs(cube.rotation.y) + abs(cube.rotation.z)
        #expect(change.node === cube)
        #expect(change.before.rotation == .zero)
        #expect(change.after.rotation == cube.rotation)
        #expect(rotationMagnitude > 0.1)
    }

    @MainActor
    @Test("Editor rotation gizmo Y ring follows counter-clockwise drag direction")
    func editorRotationGizmoYRingFollowsCounterClockwiseDragDirection() throws {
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
            worldPosition: cube.worldPosition + Vector3(0.74, 0, 0.74),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        #expect(controls.gizmos.pickRotationAxes(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ) == EditorTransformAxisSet.y)

        let startVector = start - center
        let counterClockwiseTurn: Float = -0.3
        let end = center + Vector2(
            startVector.x * cos(counterClockwiseTurn) - startVector.y * sin(counterClockwiseTurn),
            startVector.x * sin(counterClockwiseTurn) + startVector.y * cos(counterClockwiseTurn)
        )

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed)
        ))
        let dragPresentation = try #require(controls.gizmos.activeDragOverlayPresentation)
        #expect(dragPresentation.text.contains("Y"))
        let dragOverlays = try #require(renderer.viewportOverlays)
        let guideLine = try #require(dragOverlays.projectedLines.last {
            $0.color == EditorTranslationAxis.y.color && $0.thicknessInPixels == 6
        })
        let guideEnd = try #require(EditorViewportGizmoComponent.project(
            worldPosition: guideLine.end,
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let pointerAngleDelta = normalizedTestAngleDelta(
            atan2(end.y - center.y, end.x - center.x) - atan2(start.y - center.y, start.x - center.x)
        )
        let guideAngleDelta = normalizedTestAngleDelta(
            atan2(guideEnd.y - center.y, guideEnd.x - center.x) - atan2(start.y - center.y, start.x - center.x)
        )
        #expect(pointerAngleDelta * guideAngleDelta > 0)
        let change = try #require(controls.gizmos.endRotationDrag())

        #expect(change.node === cube)
        #expect(abs(cube.rotation.y) > 0.05)
    }

    @MainActor
    @Test("Editor rotation gizmo Y ring follows positive right-handed Y direction")
    func editorRotationGizmoYRingFollowsPositiveRightHandedYDirection() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .rotate
        controls.selection.select(node: cube, focusCamera: false)

        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        let ringRadius: Float = 1.05
        let startAngle: Float = 0.55
        let endAngle: Float = startAngle + 0.28
        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: rightHandedYRingPoint(center: cube.worldPosition, radius: ringRadius, angle: startAngle),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let end = try #require(EditorViewportGizmoComponent.project(
            worldPosition: rightHandedYRingPoint(center: cube.worldPosition, radius: ringRadius, angle: endAngle),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        #expect(controls.gizmos.pickRotationAxes(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ) == EditorTransformAxisSet.y)

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed)
        ))
        let change = try #require(controls.gizmos.endRotationDrag())

        #expect(change.node === cube)
        #expect(cube.rotation.y > 0.05)
    }

    @MainActor
    @Test("Editor rotation gizmo can drag selected node around multiple axes")
    func editorRotationGizmoCanDragSelectedNodeAroundMultipleAxes() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .rotate
        controls.selection.select(node: cube, focusCamera: false)

        let start = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0.38, 0.38, 0),
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))
        let end = start + Vector2(40, -30)

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: start, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: end, viewportSize: viewportSize, delta: end - start, phase: .changed)
        ))
        let dragPresentation = try #require(controls.gizmos.activeDragOverlayPresentation)
        #expect(dragPresentation.entries.count == 1)
        #expect(dragPresentation.text.contains("°"))
        let change = try #require(controls.gizmos.endRotationDrag())

        #expect(change.node === cube)
        #expect(abs(cube.rotation.x) > 0.05)
        #expect(abs(cube.rotation.y) > 0.05)
        #expect(abs(cube.rotation.z) < 0.01)
    }

    @MainActor
    @Test("Editor rotation gizmo center drag matches Y ring direction")
    func editorRotationGizmoCenterDragMatchesYRingDirection() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .rotate
        controls.selection.select(node: cube, focusCamera: false)

        let center = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition,
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))
        let dragDelta = Vector2(40, 0)

        var bestYRingStart: Vector2?
        var bestYRingTangentX: Float = .greatestFiniteMagnitude
        let ringRadius: Float = 1.05
        for segment in 0..<72 {
            let angle = Float(segment) / 72 * Float.pi * 2
            let ringPoint = cube.worldPosition + Vector3(cos(angle) * ringRadius, 0, sin(angle) * ringRadius)
            guard let screenPoint = EditorViewportGizmoComponent.project(
                worldPosition: ringPoint,
                viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
                viewportSize: viewportSize
            ) else {
                continue
            }

            let radial = screenPoint - center
            guard radial.length() > 8 else { continue }

            let tangent = Vector2(-radial.y, radial.x).normalized()
            guard controls.gizmos.pickRotationAxes(
                at: PointerClick(position: screenPoint, viewportSize: viewportSize),
                cameraNode: controls.cameraNode
            ) == EditorTransformAxisSet.y else {
                continue
            }

            if tangent.x < bestYRingTangentX {
                bestYRingTangentX = tangent.x
                bestYRingStart = screenPoint
            }
        }

        let yRingStart = try #require(bestYRingStart)

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: yRingStart, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: yRingStart + dragDelta, viewportSize: viewportSize, delta: dragDelta, phase: .changed)
        ))
        _ = try #require(controls.gizmos.endRotationDrag())
        let yRingRotation = cube.rotation.y
        #expect(abs(yRingRotation) > 0.05)

        cube.rotation = .zero

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: center, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: center + dragDelta, viewportSize: viewportSize, delta: dragDelta, phase: .changed)
        ))
        let change = try #require(controls.gizmos.endRotationDrag())

        #expect(change.node === cube)
        #expect(abs(cube.rotation.y) > 0.05)
        #expect(cube.rotation.y * yRingRotation > 0)
    }

    @MainActor
    @Test("Editor rotation gizmo center drag matches Z ring direction")
    func editorRotationGizmoCenterDragMatchesZRingDirection() throws {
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
        let ringRadius: Float = 1.05
        let zAxisEnd = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0, 0, ringRadius),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let zCenterRadial = zAxisEnd - center
        #expect(zCenterRadial.length() > 8)
        let zCenterTangent = Vector2(-zCenterRadial.y, zCenterRadial.x).normalized()
        let dragDelta = zCenterTangent * 40

        var bestZRingStart: Vector2?
        var bestZRingAlignment: Float = .greatestFiniteMagnitude
        for segment in 0..<72 {
            let angle = Float(segment) / 72 * Float.pi * 2
            let ringPoint = cube.worldPosition + Vector3(cos(angle) * ringRadius, sin(angle) * ringRadius, 0)
            guard let screenPoint = EditorViewportGizmoComponent.project(
                worldPosition: ringPoint,
                viewProjectionMatrix: viewProjection,
                viewportSize: viewportSize
            ) else {
                continue
            }

            let radial = screenPoint - center
            guard radial.length() > 8 else { continue }

            guard controls.gizmos.pickRotationAxes(
                at: PointerClick(position: screenPoint, viewportSize: viewportSize),
                cameraNode: controls.cameraNode
            ) == EditorTransformAxisSet.z else {
                continue
            }

            let tangent = Vector2(-radial.y, radial.x).normalized()
            let alignment = Vector2.dot(tangent, zCenterTangent)
            if alignment < bestZRingAlignment {
                bestZRingAlignment = alignment
                bestZRingStart = screenPoint
            }
        }

        let zRingStart = try #require(bestZRingStart)

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: zRingStart, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: zRingStart + dragDelta, viewportSize: viewportSize, delta: dragDelta, phase: .changed)
        ))
        _ = try #require(controls.gizmos.endRotationDrag())
        let zRingRotation = cube.rotation.z
        #expect(abs(zRingRotation) > 0.05)

        cube.rotation = .zero

        #expect(controls.gizmos.beginRotationDrag(
            at: PointerClick(position: center, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateRotationDrag(
            with: PointerDrag(position: center + dragDelta, viewportSize: viewportSize, delta: dragDelta, phase: .changed)
        ))
        let change = try #require(controls.gizmos.endRotationDrag())

        #expect(change.node === cube)
        #expect(abs(cube.rotation.z) > 0.05)
        #expect(cube.rotation.z * zRingRotation > 0)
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
            controls.gizmos.syncGizmos()
            let overlays = try #require(renderer.viewportOverlays)
            let zRingDirection = Vector3(1, 1, 0).normalized()
            let zRingLine = try #require(overlays.projectedLines.filter {
                $0.color == EditorTranslationAxis.z.color
            }.max { lhs, rhs in
                let lhsDirection = (((lhs.start + lhs.end) * 0.5) - cube.worldPosition).normalized()
                let rhsDirection = (((rhs.start + rhs.end) * 0.5) - cube.worldPosition).normalized()
                return Vector3.dot(lhsDirection, zRingDirection) < Vector3.dot(rhsDirection, zRingDirection)
            })
            let ringPoint = (zRingLine.start + zRingLine.end) * 0.5
            let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
            let viewProjection = camera.projectionMatrix * camera.viewMatrix
            let center = try #require(EditorViewportGizmoComponent.project(
                worldPosition: cube.worldPosition,
                viewProjectionMatrix: viewProjection,
                viewportSize: viewportSize
            ))
            let start = try #require(EditorViewportGizmoComponent.project(
                worldPosition: ringPoint,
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
        let dragPresentation = try #require(controls.gizmos.activeDragOverlayPresentation)
        #expect(dragPresentation.text.contains("X"))
        #expect(!dragPresentation.text.contains("+"))
        #expect(dragPresentation.entries.count == 1)
        #expect(dragPresentation.entries.first?.axisLabel == "X")
        #expect(dragPresentation.entries.first?.isMuted == false)
        let change = try #require(controls.gizmos.endScaleDrag())

        #expect(change.node === cube)
        #expect(change.before.scale == Vector3(1, 1, 1))
        #expect(change.after.scale == cube.scale)
        #expect(cube.scale.x > 1.1)
        #expect(abs(cube.scale.y - 1) < 0.001)
        #expect(abs(cube.scale.z - 1) < 0.001)
    }

    @MainActor
    @Test("Editor scale gizmo center drag reports uniform scale factor")
    func editorScaleGizmoCenterDragReportsUniformScaleFactor() throws {
        let scene = Scene()
        let cube = scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        controls.gizmos.transformMode = .scale
        controls.selection.select(node: cube, focusCamera: false)

        let center = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition,
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))
        let dragDelta = Vector2(48, -48)

        #expect(controls.gizmos.beginScaleDrag(
            at: PointerClick(position: center, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        ))
        #expect(controls.gizmos.updateScaleDrag(
            with: PointerDrag(position: center + dragDelta, viewportSize: viewportSize, delta: dragDelta, phase: .changed),
            cameraNode: controls.cameraNode
        ))
        let dragPresentation = try #require(controls.gizmos.activeDragOverlayPresentation)
        #expect(dragPresentation.text.contains("x"))
        #expect(dragPresentation.entries.count == 1)
        #expect(dragPresentation.entries.first?.axisLabel.isEmpty == true)
        let change = try #require(controls.gizmos.endScaleDrag())

        #expect(change.node === cube)
        #expect(cube.scale.x > 1)
        #expect(abs(cube.scale.x - cube.scale.y) < 0.001)
        #expect(abs(cube.scale.y - cube.scale.z) < 0.001)
    }

    @MainActor
    @Test("Editor scale gizmo can drag selected node along an axis plane")
    func editorScaleGizmoCanDragSelectedNodeAlongAxisPlane() throws {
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
            worldPosition: cube.worldPosition + Vector3(0.38, 0.38, 0),
            viewProjectionMatrix: viewProjection,
            viewportSize: viewportSize
        ))
        let end = try #require(EditorViewportGizmoComponent.project(
            worldPosition: cube.worldPosition + Vector3(0.78, 0.72, 0),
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
        #expect(cube.scale.x > 1.1)
        #expect(cube.scale.y > 1.1)
        #expect(abs(cube.scale.z - 1) < 0.001)
    }

}

private func normalizedTestAngleDelta(_ angle: Float) -> Float {
    var normalized = angle
    while normalized > Float.pi {
        normalized -= Float.pi * 2
    }
    while normalized < -Float.pi {
        normalized += Float.pi * 2
    }
    return normalized
}

private func rightHandedYRingPoint(center: Vector3, radius: Float, angle: Float) -> Vector3 {
    center + Vector3(cos(angle) * radius, 0, -sin(angle) * radius)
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
